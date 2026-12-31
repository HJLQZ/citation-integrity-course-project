"""Select and render traceable descriptive cases from a fixed test run.

The selector reads released gold labels only after all candidate generation and
model inference have finished. It is a deterministic descriptive sampler, not
an estimator of population frequencies and not an error-cause classifier.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Iterable

CONDITIONS = (
    "BM25@5", "BM25@10", "BM25@20",
    "BM25+MonoT5@5", "BM25+MonoT5@10", "BM25+MonoT5@20",
)
PRIMARY = "BM25+MonoT5@20"
RANKINGS = {"BM25": "bm25", "BM25+MonoT5": "bm25_monot5"}


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def unique(rows: Iterable[dict], desc: str, *, key_field: str = "id") -> dict[str, dict]:
    result = {}
    for row in rows:
        if key_field not in row:
            raise ValueError(f"Missing {key_field} in {desc} row")
        sample_id = str(row[key_field])
        if sample_id in result:
            raise ValueError(f"Duplicate {desc} ID {sample_id}")
        result[sample_id] = row
    return result


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe_number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number == number and abs(number) != float("inf") else None


def first_relevant_rank(ranking: list[dict], gold_ids: set[str]) -> int | None:
    for rank, sentence in enumerate(ranking, start=1):
        if str(sentence["sentence_id"]) in gold_ids:
            return rank
    return None


def case_features(label: dict, input_row: dict, retrieved: dict,
                  predictions: dict[str, dict]) -> dict:
    gold_ids = set(map(str, label.get("evidence_sentence_ids", [])))
    method_ranks = {}
    for method, field in RANKINGS.items():
        method_ranks[method] = first_relevant_rank(retrieved.get(field, []), gold_ids) if gold_ids else None
    primary = predictions[PRIMARY]
    features: set[str] = {f"fine_label:{label['fine_label']}"}
    features.add("primary_correct" if primary["status"] == "ok" and primary.get("predicted_label") == label["label"] else "primary_incorrect_or_failed")
    if len(gold_ids) == 0:
        features.add("gold_empty")
    elif len(gold_ids) == 1:
        features.add("gold_singleton")
    else:
        features.add("gold_multiple")
    if retrieved.get("status") == "no_bm25_hits" or not retrieved.get("bm25"):
        features.add("no_bm25_hits")
    if retrieved.get("status") not in ("ok", "no_bm25_hits"):
        features.add("retrieval_failure")
    if gold_ids:
        bm_rank = method_ranks["BM25"]
        mt_rank = method_ranks["BM25+MonoT5"]
        if bm_rank is None and mt_rank is None:
            features.add("gold_absent_from_both_candidate_lists")
        elif bm_rank is None:
            features.add("gold_absent_from_bm25_present_after_rerank")
        elif mt_rank is None:
            features.add("gold_present_bm25_absent_after_rerank")
        elif mt_rank < bm_rank:
            features.add("gold_rank_improved_after_rerank")
        elif mt_rank > bm_rank:
            features.add("gold_rank_declined_after_rerank")
        else:
            features.add("gold_best_rank_unchanged")
        bm20 = bool(bm_rank is not None and bm_rank <= 20)
        mt20 = bool(mt_rank is not None and mt_rank <= 20)
        if bm20 and mt20:
            features.add("both_top20_hit_gold")
        elif bm20:
            features.add("bm25_top20_only_hit_gold")
        elif mt20:
            features.add("reranked_top20_only_hit_gold")
        else:
            features.add("neither_top20_hit_gold")
    for left, right in (("BM25@20", PRIMARY), ("BM25@5", "BM25+MonoT5@5"),
                        ("BM25@10", "BM25+MonoT5@10")):
        a, b = predictions[left], predictions[right]
        if a.get("status") == "ok" and b.get("status") == "ok":
            if a.get("predicted_label") != b.get("predicted_label"):
                features.add("classification_flip_at_" + left.rsplit("@", 1)[1])
    all_success_labels = [row.get("predicted_label") for row in predictions.values() if row.get("status") == "ok"]
    features.add("all_six_conditions_successful" if len(all_success_labels) == 6 else "one_or_more_classification_failures")
    query = input_row["query"]
    if len(query.split()) <= 20:
        features.add("short_query_le_20_words")
    return {
        "features": features,
        "gold_ids": gold_ids,
        "retrieval": retrieved,
        "predictions": predictions,
        "method_ranks": method_ranks,
        "primary_correct": primary["status"] == "ok" and primary.get("predicted_label") == label["label"],
        "query_word_count": len(query.split()),
        "query_character_count": len(query),
    }


def desired_feature_weights(all_labels: Iterable[str]) -> dict[str, int]:
    weights = {"primary_correct": 5, "primary_incorrect_or_failed": 5,
               "gold_empty": 4, "gold_singleton": 4, "gold_multiple": 4,
               "no_bm25_hits": 5, "retrieval_failure": 5,
               "gold_absent_from_both_candidate_lists": 5,
               "gold_absent_from_bm25_present_after_rerank": 5,
               "gold_present_bm25_absent_after_rerank": 4,
               "gold_rank_improved_after_rerank": 4,
               "gold_rank_declined_after_rerank": 4,
               "both_top20_hit_gold": 2,
               "bm25_top20_only_hit_gold": 4,
               "reranked_top20_only_hit_gold": 4,
               "neither_top20_hit_gold": 4,
               "classification_flip_at_20": 5,
               "classification_flip_at_5": 3,
               "classification_flip_at_10": 3,
               "all_six_conditions_successful": 3,
               "one_or_more_classification_failures": 4,
               "short_query_le_20_words": 3}
    for fine_label in sorted(set(all_labels)):
        weights[f"fine_label:{fine_label}"] = 6
    return weights


def select_cases(labels: list[dict], inputs: list[dict], retrievals: list[dict],
                 class_rows: list[dict], *, min_cases: int = 12, max_cases: int = 24,
                 required_conditions: Iterable[str] = CONDITIONS) -> tuple[list[dict], dict]:
    """Greedily cover prespecified observed case types with stable ID tie breaks."""
    if min_cases < 1 or max_cases < min_cases:
        raise ValueError("Require 1 <= min_cases <= max_cases")
    labels_by_id = unique(labels, "label")
    inputs_by_id = unique(inputs, "input")
    retrieval_by_id = unique(retrievals, "retrieval")
    if set(labels_by_id) != set(inputs_by_id) or set(labels_by_id) != set(retrieval_by_id):
        raise ValueError("Label, input, and retrieval IDs must match exactly")
    for sample_id, row in labels_by_id.items():
        if row["reference_id"] != inputs_by_id[sample_id]["reference_id"] or row["reference_id"] != retrieval_by_id[sample_id]["reference_id"]:
            raise ValueError(f"Reference ID mismatch for {sample_id}")
        for key in ("label", "fine_label", "evidence_sentence_ids"):
            if key not in row:
                raise ValueError(f"Missing {key} in labels for {sample_id}")
    by_id_condition: dict[str, dict[str, dict]] = defaultdict(dict)
    allowed = set(required_conditions)
    for row in class_rows:
        condition = str(row["condition"])
        sample_id = str(row["id"])
        if condition not in allowed:
            continue
        if sample_id not in labels_by_id:
            raise ValueError(f"Unexpected classification ID {sample_id}")
        if condition in by_id_condition[sample_id]:
            raise ValueError(f"Duplicate classification record for {sample_id}/{condition}")
        if row.get("reference_id", labels_by_id[sample_id]["reference_id"]) != labels_by_id[sample_id]["reference_id"]:
            raise ValueError(f"Classification reference ID mismatch for {sample_id}/{condition}")
        by_id_condition[sample_id][condition] = row
    expected = set(labels_by_id)
    for condition in allowed:
        condition_ids = {sample_id for sample_id, values in by_id_condition.items() if condition in values}
        if condition_ids != expected:
            missing = len(expected - condition_ids)
            extra = len(condition_ids - expected)
            raise ValueError(f"Condition {condition} is incomplete, missing={missing}, extra={extra}")
    candidates = {}
    for sample_id, label in labels_by_id.items():
        candidates[sample_id] = case_features(label, inputs_by_id[sample_id], retrieval_by_id[sample_id], by_id_condition[sample_id])
    weights = desired_feature_weights(row["fine_label"] for row in labels_by_id.values())
    observed = set().union(*(entry["features"] for entry in candidates.values()))
    target = {feature for feature in weights if feature in observed}
    selected: list[str] = []
    covered: set[str] = set()
    uncovered_history = []
    while len(selected) < max_cases:
        uncovered = target - covered
        if not uncovered and len(selected) >= min_cases:
            break
        available = set(candidates) - set(selected)
        if not available:
            break
        def key(sample_id: str):
            new = candidates[sample_id]["features"] & uncovered
            score = sum(weights.get(feature, 1) for feature in new)
            # Secondary preference for unseen source articles and richly
            # traceable evidence. This does not use model confidence.
            unseen_reference = labels_by_id[sample_id]["reference_id"] not in {
                labels_by_id[old]["reference_id"] for old in selected
            }
            mapped_count = len(candidates[sample_id]["gold_ids"])
            status = candidates[sample_id]["retrieval"].get("status")
            return (score, int(unseen_reference), int(mapped_count > 0),
                    int(status == "ok"), sample_id)
        best = max(available, key=key)
        selected.append(best)
        newly_covered = candidates[best]["features"] & (target - covered)
        covered |= candidates[best]["features"]
        uncovered_history.append({"step": len(selected), "id": best,
                                  "new_features": sorted(newly_covered)})
    selected_rows = []
    for sample_id in selected:
        source = {**labels_by_id[sample_id], **inputs_by_id[sample_id]}
        selected_rows.append({"id": sample_id, "reference_id": labels_by_id[sample_id]["reference_id"],
                              "source": source, **candidates[sample_id]})
    selection = {
        "selection_method": "deterministic greedy coverage of observed fine labels, main-condition correctness, retrieval/rerank differences, evidence-count strata, and failures",
        "interpretation": "Purposeful descriptive case selection. Counts in the case set do not estimate test-set prevalence.",
        "min_cases": min_cases, "max_cases": max_cases,
        "selected_n": len(selected), "test_n": len(labels_by_id),
        "observed_target_features": sorted(target),
        "covered_target_features": sorted(covered & target),
        "uncovered_observed_features": sorted(target - covered),
        "selection_order": uncovered_history,
        "missing_evidence_instances_n": sum(not candidates[sample_id]["gold_ids"] for sample_id in selected),
        "failed_primary_predictions_n": sum(not candidates[sample_id]["primary_correct"] and candidates[sample_id]["predictions"][PRIMARY].get("status") != "ok" for sample_id in selected),
        "primary_correct_and_incorrect_n": {
            "correct": sum(candidates[sample_id]["primary_correct"] for sample_id in selected),
            "incorrect_or_failed": sum(not candidates[sample_id]["primary_correct"] for sample_id in selected),
        },
    }
    return selected_rows, selection


def _candidate_line(sentence: dict, gold_ids: set[str], method: str) -> dict:
    rank_key = "bm25_rank" if method == "BM25" else "monot5_rank"
    score_key = "bm25_score" if method == "BM25" else "monot5_score"
    paragraph_id = sentence.get("par_id")
    sentence_index = sentence.get("sentence_index")
    locator = (f"p{paragraph_id}:s{sentence_index}"
               if paragraph_id is not None and sentence_index is not None else None)
    return {"method": method, "rank": sentence.get(rank_key),
            "score": _safe_number(sentence.get(score_key)),
            "sentence_id": str(sentence["sentence_id"]),
            "is_gold": str(sentence["sentence_id"]) in gold_ids,
            "paragraph_id": paragraph_id, "sentence_index": sentence_index,
            "locator": locator,
            "text": str(sentence.get("text", ""))}


def make_case_rows(selected: list[dict], *, corpus: dict[str, dict] | None = None,
                   candidate_limit: int = 5,
                   text_limit: int = 340) -> tuple[list[dict], list[dict]]:
    flat: list[dict] = []
    candidate_rows: list[dict] = []
    for case_number, item in enumerate(selected, 1):
        label = item["source"]
        gold_ids: set[str] = item["gold_ids"]
        retrieval = item["retrieval"]
        query = str(label["query"])
        rankings = {
            method: [_candidate_line(sentence, gold_ids, method) for sentence in retrieval.get(field, [])]
            for method, field in RANKINGS.items()
        }
        fine_label = str(label["fine_label"])
        ref = str(label["reference_id"])
        corpus_sentences = {
            str(sentence["sentence_id"]): sentence
            for sentence in (corpus or {}).get(ref, {}).get("sentences", [])
        }
        gold_evidence_sentences = []
        for sentence_id in sorted(gold_ids):
            sentence = corpus_sentences.get(sentence_id, {})
            paragraph_id = sentence.get("par_id")
            sentence_index = sentence.get("sentence_index")
            gold_evidence_sentences.append({
                "sentence_id": sentence_id,
                "locator": (f"p{paragraph_id}:s{sentence_index}"
                            if paragraph_id is not None and sentence_index is not None else None),
                "text": str(sentence.get("text", "")),
                "found_in_corpus": bool(sentence),
            })
        flat_row = {
            "case_number": case_number,
            "id": item["id"],
            "reference_id": ref,
            "annotation_source": label.get("annotation_source"),
            "official_claim_id": label.get("official_claim_id"),
            "claim_match_status": label.get("claim_match_status"),
            "fine_label": fine_label,
            "three_way_label": label["label"],
            "primary_condition": PRIMARY,
            "primary_status": item["predictions"][PRIMARY].get("status"),
            "primary_prediction": item["predictions"][PRIMARY].get("predicted_label"),
            "primary_correct": item["primary_correct"],
            "query_words": item["query_word_count"],
            "query": query,
            "gold_sentence_ids": sorted(gold_ids),
            "gold_evidence_sentences": gold_evidence_sentences,
            "gold_evidence_text": list(label.get("raw_evidence_segments", [])),
            "gold_rank_bm25": item["method_ranks"]["BM25"],
            "gold_rank_bm25_monot5": item["method_ranks"]["BM25+MonoT5"],
            "bm25_status": retrieval.get("status"),
            "retrieval_bm25_top1": rankings["BM25"][0] if rankings["BM25"] else None,
            "reranked_top1": rankings["BM25+MonoT5"][0] if rankings["BM25+MonoT5"] else None,
            "condition_predictions": {
                condition: {
                    "status": item["predictions"][condition].get("status"),
                    "prediction": item["predictions"][condition].get("predicted_label"),
                    "correct": item["predictions"][condition].get("status") == "ok" and item["predictions"][condition].get("predicted_label") == label["label"],
                    "probabilities": item["predictions"][condition].get("label_probs"),
                    "probability_order": item["predictions"][condition].get("label_order", ["NOT_ACCURATE", "IRRELEVANT", "ACCURATE"]),
                    "sequence_length": item["predictions"][condition].get("sequence_length"),
                    "elapsed_seconds": item["predictions"][condition].get("elapsed_seconds"),
                    "cost": item["predictions"][condition].get("cost"),
                }
                for condition in CONDITIONS
            },
            "features": sorted(item["features"]),
            "selection_is_population_representative": False,
        }
        flat.append(flat_row)
        for method, candidates in rankings.items():
            for candidate in candidates[:candidate_limit]:
                candidate_rows.append({"case_number": case_number, "id": item["id"],
                                       "reference_id": ref, **candidate,
                                       "text_excerpt": candidate["text"][:text_limit]})
            for candidate in candidates:
                if (candidate["is_gold"] and isinstance(candidate["rank"], int)
                        and candidate["rank"] > candidate_limit):
                    candidate_rows.append({"case_number": case_number, "id": item["id"],
                                           "reference_id": ref, **candidate,
                                           "text_excerpt": candidate["text"][:text_limit]})
    return flat, candidate_rows


def to_csv_value(value: Any) -> Any:
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return value


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows({key: to_csv_value(value) for key, value in row.items()} for row in rows)


def md_escape(text: Any) -> str:
    return str(text or "").replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def build_markdown(flat: list[dict], candidate_rows: list[dict], selection: dict,
                   labels: dict[str, dict], inputs: dict[str, dict], corpus: dict[str, dict]) -> str:
    by_case: dict[int, list[dict]] = defaultdict(list)
    for row in candidate_rows:
        by_case[row["case_number"]].append(row)
    lines = [
        "# 测试集案例分析",
        "",
        f"案例从全部 {selection['test_n']} 个测试实例中按预设类别进行确定性、目的性选取，本次选出 {selection['selected_n']} 例。案例频数不代表总体比例。以下分类与检索结果描述观察到的关联，不能据此推断因果关系。",
        "",
        "## 选择覆盖",
        "",
        "| 项目 | 覆盖情况 |",
        "| --- | --- |",
        f"| 细标签 | {sum(feature.startswith('fine_label:') for feature in selection['covered_target_features'])} 个标签类别 |",
        f"| 主条件正确/错误 | {selection['primary_correct_and_incorrect_n']['correct']} / {selection['primary_correct_and_incorrect_n']['incorrect_or_failed']} |",
        f"| 空证据实例 | {selection['missing_evidence_instances_n']} |",
        "| 未覆盖但已观察到的类型 | " + (", ".join(md_escape(x) for x in selection["uncovered_observed_features"]) or "无") + " |",
        "",
        "证据句来自发布标注经本项目确定性 locator 映射后的句子集合。标注原始证据片段可能是跨句文本，因此逐句定位不保证覆盖整个原始片段。",
        "",
    ]
    for row in flat:
        case_number = row["case_number"]
        sample_id = row["id"]
        label = labels[sample_id]
        input_row = inputs[sample_id]
        ref = row["reference_id"]
        ref_corpus = corpus.get(ref, {})
        sent_by_id = {str(sentence["sentence_id"]): sentence for sentence in ref_corpus.get("sentences", [])}
        lines.extend([f"## 案例 {case_number}，{md_escape(sample_id)}", "",
                      f"被引论文 `{md_escape(ref)}`，官方 claim ID `{md_escape(row['official_claim_id'])}`，映射状态 `{md_escape(row['claim_match_status'])}`。",
                      "",
                      f"细粒度标签为 **{md_escape(row['fine_label'])}**，三分类标签为 **{md_escape(row['three_way_label'])}**。主条件 `{PRIMARY}` 预测 **{md_escape(row['primary_prediction'] or row['primary_status'])}**，结果为 **{'正确' if row['primary_correct'] else '错误或未完成'}**。",
                      "",
                      "引用论断",
                      "",
                      "> " + md_escape(input_row["query"]), "",
                      "金标准证据定位", ""])
        gold_ids = label.get("evidence_sentence_ids", [])
        if not gold_ids:
            lines.extend(["该实例没有可映射的发布金标准证据句，因此不计算它的 evidence Recall 或首条证据排名。", ""])
        else:
            for sentence_id in gold_ids:
                sentence = sent_by_id.get(str(sentence_id), {})
                locator = f"p{sentence.get('par_id', '?')}:s{sentence.get('sentence_index', '?')}"
                lines.extend([f"- `{md_escape(sentence_id)}`（{locator}）{md_escape(sentence.get('text', '[语料中未找到句子]'))}"])
            lines.append("")
        raw_segments = label.get("raw_evidence_segments", [])
        if raw_segments:
            lines.extend(["原始证据标注片段", "", *[f"> {md_escape(segment.get('text', ''))}" for segment in raw_segments], ""])
        bm_rank, mt_rank = row["gold_rank_bm25"], row["gold_rank_bm25_monot5"]
        rank_text = ("无 gold 证据" if not gold_ids else
                     f"首条 gold 在 BM25 的排名 {bm_rank if bm_rank is not None else '未进入候选'}，重排后的排名 {mt_rank if mt_rank is not None else '未进入候选'}。")
        lines.extend(["检索观察", "", rank_text, "", "| 条件 | 状态 | 预测 | 是否正确 | 概率向量顺序为 NOT_ACCURATE、IRRELEVANT、ACCURATE | token 数 | 用时秒 |",
                      "| --- | --- | --- | --- | --- | ---: | ---: |"])
        for condition in CONDITIONS:
            prediction = row["condition_predictions"][condition]
            probs = prediction.get("probabilities")
            probs_text = ", ".join(f"{float(x):.4f}" for x in probs) if probs else "—"
            token_count = prediction.get("sequence_length")
            elapsed = prediction.get("elapsed_seconds")
            elapsed_text = f"{float(elapsed):.4f}" if elapsed is not None else "—"
            lines.append(f"| `{condition}` | {md_escape(prediction['status'])} | {md_escape(prediction['prediction'] or '—')} | {'是' if prediction['correct'] else '否'} | {probs_text} | {token_count if token_count is not None else '—'} | {elapsed_text} |")
        lines.extend(["", "候选句踪迹。只列各排序前五句，以及排名在五名之后的所有已命中金标准句。", "",
                      "| 排序 | 排名 | 得分 | 金标准 | 句子 ID | 句子摘录 |", "| --- | ---: | ---: | --- | --- | --- |"])
        for candidate in by_case.get(case_number, []):
            score = "—" if candidate["score"] is None else f"{candidate['score']:.5f}"
            lines.append(f"| {candidate['method']} | {candidate['rank']} | {score} | {'是' if candidate['is_gold'] else '否'} | `{md_escape(candidate['sentence_id'])}` | {md_escape(candidate['text_excerpt'])} |")
        lines.extend(["", "描述性说明", "", f"本例选择标记为 {', '.join(f'`{md_escape(feature)}`' for feature in row['features'])}。它仅说明该样本在当前标注、检索排名和固定分类条件下出现了这些现象，不证明重排、证据命中或其他变量导致预测变化。", ""])
    lines.extend(["## 解释边界", "",
                  "细粒度标签由发布的专家标注映射而来。证据 Recall 的分母是可映射到被引论文句子语料的 gold 句子集合，不是整篇文章所有相关内容。固定分类模型的六种输入配置共享同一组权重，配置差异应解释为输入敏感性比较。所选样例用于展示可追溯实例，不能替代完整 606 例总体统计，也不能独立说明系统安全、可靠或已具备自动审稿能力。", ""])
    return "\n".join(lines)


def run(labels_path: Path, inputs_path: Path, corpus_path: Path, retrieval_path: Path,
        classification_paths: list[Path], output_dir: Path, *, min_cases: int = 12,
        max_cases: int = 24, required_conditions: Iterable[str] = CONDITIONS) -> dict:
    labels = read_jsonl(labels_path)
    inputs = read_jsonl(inputs_path)
    corpus_rows = read_jsonl(corpus_path)
    retrievals = read_jsonl(retrieval_path)
    class_rows = [row for path in classification_paths for row in read_jsonl(path)]
    if not class_rows:
        raise ValueError("No classification predictions were provided")
    corpus = unique(corpus_rows, "corpus reference", key_field="reference_id")
    selected, selection = select_cases(labels, inputs, retrievals, class_rows,
                                       min_cases=min_cases, max_cases=max_cases,
                                       required_conditions=required_conditions)
    flat, candidate_rows = make_case_rows(selected, corpus=corpus)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "case_selection.json", selection)
    write_json(output_dir / "case_examples.json", flat)
    write_csv(output_dir / "case_examples.csv", flat)
    write_csv(output_dir / "case_ranking_traces.csv", candidate_rows)
    label_map, input_map = unique(labels, "label"), unique(inputs, "input")
    markdown = build_markdown(flat, candidate_rows, selection, label_map, input_map, corpus)
    (output_dir / "case_analysis.md").write_text(markdown, encoding="utf-8")
    files = [labels_path, inputs_path, corpus_path, retrieval_path, *classification_paths, Path(__file__)]
    manifest = {"selector_script_sha256": sha256(Path(__file__)),
                "inputs": [{"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)} for path in files],
                "selection_n": len(flat), "conditions": list(required_conditions)}
    write_json(output_dir / "case_analysis_manifest.json", manifest)
    return {"selection": selection, "output_dir": str(output_dir), "case_ids": [row["id"] for row in flat]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--retrieval", type=Path, required=True)
    parser.add_argument("--classification", type=Path, action="append", required=True,
                        help="JSONL prediction shard; repeat to concatenate shards")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--min-cases", type=int, default=12)
    parser.add_argument("--max-cases", type=int, default=24)
    parser.add_argument("--condition", action="append", dest="conditions",
                        help="Require these conditions. Defaults to the six prespecified test conditions.")
    args = parser.parse_args()
    result = run(args.labels, args.inputs, args.corpus, args.retrieval, args.classification,
                 args.output_dir, min_cases=args.min_cases, max_cases=args.max_cases,
                 required_conditions=args.conditions or CONDITIONS)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
