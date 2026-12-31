"""Independent, label-isolated evaluation for Citation-Integrity reproduction.

This module never runs a retriever or classifier. It recomputes aggregate scores
from preserved predictions and independently supplied labels. Failed or missing
classification outputs remain in the full-set denominator.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
from typing import Any, Iterable

LABELS = ("ACCURATE", "NOT_ACCURATE", "IRRELEVANT")
FAILURE = "__FAILURE__"
RETRIEVAL_METHODS = {"BM25": "bm25", "BM25+MonoT5": "bm25_monot5"}
KS = (1, 5, 10, 20, 60)
FORBIDDEN_INPUT_KEYS = {
    "label", "labels", "gold", "gold_label", "gold_labels", "gold_evidence",
    "evidence", "evidence_segments", "prediction", "predictions", "GT", "Predict",
    "historical_prediction", "evidence_sentence_ids",
}


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value
                             for key, value in row.items()})


def normalize_label(value: Any) -> str:
    aliases = {"NEI": "IRRELEVANT", "NOT_ENOUGH_INFO": "IRRELEVANT", "NOT ENOUGH INFO": "IRRELEVANT"}
    result = aliases.get(value, value)
    if result not in LABELS:
        raise ValueError(f"Unknown three-way label {value!r}")
    return result


def unique_rows(rows: Iterable[dict], description: str) -> dict[str, dict]:
    result: dict[str, dict] = {}
    for row in rows:
        sample_id = str(row["id"])
        if sample_id in result:
            raise ValueError(f"Duplicate ID {sample_id!r} in {description}")
        result[sample_id] = row
    return result


def load_labels(rows: Iterable[dict]) -> dict[str, dict]:
    result = unique_rows(rows, "labels")
    if not result:
        raise ValueError("No evaluation labels")
    for sample_id, row in result.items():
        if not row.get("reference_id"):
            raise ValueError(f"Missing reference_id for {sample_id}")
        row["label"] = normalize_label(row["label"])
        evidence_ids = row.get("evidence_sentence_ids", [])
        if not isinstance(evidence_ids, list):
            raise ValueError(f"Evidence sentence IDs must be a list for {sample_id}")
        if len(evidence_ids) != len(set(evidence_ids)):
            raise ValueError(f"Duplicate gold sentence IDs for {sample_id}")
    return result


def assert_no_gold_inputs(value: Any, location: str = "model inputs") -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            if key in FORBIDDEN_INPUT_KEYS or str(key).lower().startswith("gold_"):
                raise ValueError(f"Prohibited answer field {key!r} in {location}")
            assert_no_gold_inputs(child, f"{location}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            assert_no_gold_inputs(child, f"{location}[{index}]")


def validate_model_inputs(inputs: list[dict], labels: dict[str, dict]) -> None:
    assert_no_gold_inputs(inputs)
    by_id = unique_rows(inputs, "model inputs")
    if set(by_id) != set(labels):
        raise ValueError("Model-input IDs differ from evaluation-label IDs")
    for sample_id, row in by_id.items():
        if row["reference_id"] != labels[sample_id]["reference_id"]:
            raise ValueError(f"Reference mismatch in model inputs for {sample_id}")


def safe_div(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else 0.0


def metrics_from_confusion(matrix: list[list[int]]) -> dict:
    """Three gold rows, three semantic prediction columns and a failure column.

    Micro-F1 includes the failure output as a fourth class with zero gold
    support. It therefore equals full-set accuracy in this single-label task.
    Macro-F1 averages the three semantic classes and never adds a fourth
    zero-support class. Classwise precision and recall use the saved matrix.
    """
    if len(matrix) != 3 or any(len(row) != 4 for row in matrix):
        raise ValueError("Expected a 3 by 4 confusion matrix")
    total = sum(sum(row) for row in matrix)
    correct = sum(matrix[index][index] for index in range(3))
    failures = sum(row[3] for row in matrix)
    per_class = {}
    for index, label in enumerate(LABELS):
        true_positive = matrix[index][index]
        false_positive = sum(matrix[other][index] for other in range(3) if other != index)
        false_negative = sum(matrix[index]) - true_positive
        precision = safe_div(true_positive, true_positive + false_positive)
        recall = safe_div(true_positive, true_positive + false_negative)
        f1 = safe_div(2 * true_positive, 2 * true_positive + false_positive + false_negative)
        per_class[label] = {"precision": precision, "recall": recall, "f1": f1,
                            "support": sum(matrix[index]), "predicted_count": sum(row[index] for row in matrix)}
    return {
        "n": total, "correct": correct, "accuracy": safe_div(correct, total),
        "micro_f1": safe_div(correct, total),
        "macro_f1": sum(item["f1"] for item in per_class.values()) / 3,
        "covered_n": total - failures, "coverage": safe_div(total - failures, total),
        "failure_n": failures, "failure_rate": safe_div(failures, total),
        "covered_accuracy": safe_div(correct, total - failures) if total != failures else None,
        "per_class": per_class,
        "confusion_matrix": matrix,
        "confusion_gold_rows": list(LABELS),
        "confusion_prediction_columns": [*LABELS, FAILURE],
    }


def evaluate_classification(labels: dict[str, dict], rows: list[dict], condition: str) -> tuple[dict, list[dict]]:
    predictions = unique_rows(rows, f"classification condition {condition}")
    extra = set(predictions) - set(labels)
    if extra:
        raise ValueError(f"Unexpected prediction IDs for {condition}: {sorted(extra)[:5]}")
    matrix = [[0] * 4 for _ in range(3)]
    records = []
    statuses: Counter = Counter()
    timings = []
    for sample_id, gold in labels.items():
        prediction = predictions.get(sample_id)
        if prediction is None:
            prediction = {"id": sample_id, "reference_id": gold["reference_id"],
                          "status": "missing_prediction", "predicted_label": None}
        if prediction.get("reference_id", gold["reference_id"]) != gold["reference_id"]:
            raise ValueError(f"Reference mismatch in prediction {sample_id}")
        status = str(prediction.get("status", "ok"))
        raw_label = prediction.get("predicted_label")
        if status == "ok":
            predicted_label = normalize_label(raw_label)
        else:
            if raw_label is not None:
                raise ValueError(f"Failed prediction must have null predicted_label for {sample_id}")
            predicted_label = FAILURE
        truth = gold["label"]
        column = LABELS.index(predicted_label) if predicted_label in LABELS else 3
        matrix[LABELS.index(truth)][column] += 1
        correct = predicted_label == truth
        statuses[status] += 1
        elapsed = prediction.get("elapsed_seconds")
        if elapsed is not None and isinstance(elapsed, (int, float)) and math.isfinite(elapsed):
            timings.append(float(elapsed))
        records.append({
            "id": sample_id, "reference_id": gold["reference_id"], "condition": condition,
            "gold_label": truth, "fine_label": gold.get("fine_label"),
            "predicted_label": predicted_label if predicted_label != FAILURE else None,
            "status": status, "correct": int(correct),
            "gold_evidence_count": len(gold.get("evidence_sentence_ids", [])),
            "evidence_mapping_status": gold.get("evidence_mapping_status"),
            "elapsed_seconds": elapsed,
            "selected_sentence_ids": prediction.get("selected_sentence_ids", []),
            "sequence_length": prediction.get("sequence_length"),
        })
    result = metrics_from_confusion(matrix)
    result["condition"] = condition
    result["status_counts"] = dict(statuses)
    result["provided_prediction_n"] = len(predictions)
    result["missing_prediction_n"] = len(labels) - len(predictions)
    result["timing"] = {
        "measured_sample_n": len(timings),
        "sum_sample_elapsed_seconds": sum(timings),
        "mean_sample_elapsed_seconds": statistics.mean(timings) if timings else None,
        "median_sample_elapsed_seconds": statistics.median(timings) if timings else None,
    }
    return result, records


def majority_baseline(labels: dict[str, dict], training_rows: list[dict] | None) -> tuple[str, list[dict], dict]:
    if training_rows is None:
        majority = "ACCURATE"
        condition = "ALWAYS_ACCURATE"
        training_distribution = None
    else:
        training = load_labels(training_rows)
        overlap = set(row["reference_id"] for row in training.values()) & set(row["reference_id"] for row in labels.values())
        if overlap:
            raise ValueError(f"Training and evaluation reference articles overlap: {sorted(overlap)}")
        counts = Counter(row["label"] for row in training.values())
        majority = max(LABELS, key=lambda label: counts[label])
        condition = "MAJORITY_TRAIN"
        training_distribution = {label: counts[label] for label in LABELS}
    return condition, [{"id": sample_id, "reference_id": gold["reference_id"],
                        "condition": condition, "status": "ok", "predicted_label": majority}
                       for sample_id, gold in labels.items()], {
                           "predicted_label": majority, "training_class_counts": training_distribution,
                           "selection_uses_test_labels": False,
                       }


def evaluate_retrieval(labels: dict[str, dict], rows: list[dict], corpus_rows: list[dict] | None = None) -> tuple[dict, list[dict]]:
    predictions = unique_rows(rows, "retrieval predictions")
    extra = set(predictions) - set(labels)
    if extra:
        raise ValueError(f"Unexpected retrieval IDs: {sorted(extra)[:5]}")
    corpus = None
    if corpus_rows is not None:
        assert_no_gold_inputs(corpus_rows, "corpus")
        corpus = {}
        for row in corpus_rows:
            reference = str(row["reference_id"])
            if reference in corpus:
                raise ValueError(f"Duplicate corpus reference {reference}")
            corpus[reference] = {str(sentence["sentence_id"]) for sentence in row["sentences"]}
    by_method: dict[str, list[dict]] = {method: [] for method in RETRIEVAL_METHODS}
    records = []
    gold_statuses: Counter = Counter()
    no_raw_gold_n = 0
    completely_unmapped_n = 0
    for sample_id, gold in labels.items():
        gold_ids = set(map(str, gold.get("evidence_sentence_ids", [])))
        reference = str(gold["reference_id"])
        if corpus is not None:
            if reference not in corpus:
                raise ValueError(f"Missing corpus reference {reference}")
            if not gold_ids <= corpus[reference]:
                raise ValueError(f"Gold sentence ID outside bound reference for {sample_id}")
        gold_statuses[str(gold.get("evidence_mapping_status", "unspecified"))] += 1
        raw_evidence_count = int(gold.get("raw_evidence_count", len(gold_ids)))
        if raw_evidence_count == 0:
            no_raw_gold_n += 1
        elif not gold_ids:
            completely_unmapped_n += 1
        prediction = predictions.get(sample_id, {"status": "missing_prediction"})
        if prediction.get("reference_id", reference) != reference:
            raise ValueError(f"Reference mismatch in retrieval {sample_id}")
        for method, key in RETRIEVAL_METHODS.items():
            ranking = prediction.get(key, [])
            sentence_ids = [str(sentence["sentence_id"]) for sentence in ranking]
            if len(sentence_ids) != len(set(sentence_ids)):
                raise ValueError(f"Duplicate retrieved sentence for {sample_id} / {method}")
            if corpus is not None and not set(sentence_ids) <= corpus[reference]:
                raise ValueError(f"Retrieved sentence outside bound reference for {sample_id}")
            relevant_ranks = [index for index, sentence_id in enumerate(sentence_ids, 1) if sentence_id in gold_ids]
            first_rank = relevant_ranks[0] if relevant_ranks else None
            record = {
                "id": sample_id, "reference_id": reference, "method": method,
                "gold_label": gold["label"], "fine_label": gold.get("fine_label"),
                "status": prediction.get("status", "ok"), "ranking_returned": int(bool(ranking)),
                "gold_evidence_count": len(gold_ids), "raw_evidence_count": raw_evidence_count,
                "evidence_mapping_status": gold.get("evidence_mapping_status"),
                "retrieved_n": len(ranking), "first_gold_rank": first_rank,
                "reciprocal_rank_at_20": (1 / first_rank if first_rank and first_rank <= 20 else 0.0) if gold_ids else None,
                "reciprocal_rank_at_candidate_depth": (1 / first_rank if first_rank else 0.0) if gold_ids else None,
            }
            for k in KS:
                hits = sum(rank <= k for rank in relevant_ranks)
                record[f"gold_hits_at_{k}"] = hits if gold_ids else None
                record[f"recall_at_{k}"] = hits / len(gold_ids) if gold_ids else None
                record[f"hit_at_{k}"] = int(hits > 0) if gold_ids else None
            by_method[method].append(record)
            records.append(record)
    summary = {
        "n": len(labels), "provided_prediction_n": len(predictions),
        "missing_prediction_n": len(labels) - len(predictions),
        "reference_article_n": len({row["reference_id"] for row in labels.values()}),
        "gold_evidence_mapping_status_counts": dict(gold_statuses),
        "no_raw_gold_evidence_n": no_raw_gold_n,
        "raw_evidence_but_no_mapped_sentence_n": completely_unmapped_n,
        "methods": {},
    }
    for method, method_records in by_method.items():
        eligible = [row for row in method_records if row["gold_evidence_count"] > 0]
        denominator = sum(row["gold_evidence_count"] for row in eligible)
        method_result = {
            "evaluable_query_n": len(eligible), "gold_sentence_denominator": denominator,
            "excluded_no_mapped_gold_query_n": len(labels) - len(eligible),
            "ranking_returned_n": sum(row["ranking_returned"] for row in method_records),
            "ranking_returned_coverage": safe_div(sum(row["ranking_returned"] for row in method_records), len(labels)),
            "mrr_at_20": statistics.mean(row["reciprocal_rank_at_20"] for row in eligible) if eligible else None,
            "mrr_at_candidate_depth": statistics.mean(row["reciprocal_rank_at_candidate_depth"] for row in eligible) if eligible else None,
        }
        for k in KS:
            method_result[f"macro_recall_at_{k}"] = statistics.mean(row[f"recall_at_{k}"] for row in eligible) if eligible else None
            method_result[f"micro_recall_at_{k}"] = safe_div(sum(row[f"gold_hits_at_{k}"] for row in eligible), denominator) if denominator else None
            method_result[f"hit_at_{k}"] = statistics.mean(row[f"hit_at_{k}"] for row in eligible) if eligible else None
        summary["methods"][method] = method_result
    return summary, records


def _matrix_for_records(records: Iterable[dict]) -> list[list[int]]:
    matrix = [[0] * 4 for _ in range(3)]
    for row in records:
        predicted = row.get("predicted_label")
        column = LABELS.index(predicted) if predicted in LABELS else 3
        matrix[LABELS.index(row["gold_label"])][column] += 1
    return matrix


def exact_mcnemar(records_a: list[dict], records_b: list[dict]) -> dict:
    a = unique_rows(records_a, "McNemar method A")
    b = unique_rows(records_b, "McNemar method B")
    if set(a) != set(b):
        raise ValueError("Paired methods have different IDs")
    a_only = sum(bool(a[sample_id]["correct"]) and not bool(b[sample_id]["correct"]) for sample_id in a)
    b_only = sum(not bool(a[sample_id]["correct"]) and bool(b[sample_id]["correct"]) for sample_id in a)
    discordant = a_only + b_only
    p_value = min(1.0, 2 * math.ldexp(sum(math.comb(discordant, k) for k in range(min(a_only, b_only) + 1)), -discordant)) if discordant else 1.0
    return {"a_correct_b_wrong": a_only, "a_wrong_b_correct": b_only,
            "discordant_n": discordant, "exact_two_sided_p": p_value,
            "unit": "citation instance", "multiplicity_adjusted": False,
            "interpretation": "Exploratory instance-level test. Reference-article dependence is handled separately by cluster bootstrap."}


def cluster_bootstrap(records_a: list[dict], records_b: list[dict], *, replicates: int = 2000, seed: int = 20261231) -> dict:
    import numpy as np
    if replicates < 1:
        raise ValueError("Bootstrap replicates must be positive")
    a = unique_rows(records_a, "bootstrap method A")
    b = unique_rows(records_b, "bootstrap method B")
    if set(a) != set(b):
        raise ValueError("Paired methods have different IDs")
    clusters = sorted({str(row["reference_id"]) for row in a.values()})
    if not clusters:
        raise ValueError("No clusters")
    cluster_index = {cluster: index for index, cluster in enumerate(clusters)}
    matrices = np.zeros((2, len(clusters), 3, 4), dtype=np.int64)
    for method, rows in enumerate((a, b)):
        for sample_id, row in rows.items():
            if str(row["reference_id"]) != str(a[sample_id]["reference_id"]) or row["gold_label"] != a[sample_id]["gold_label"]:
                raise ValueError(f"Pairing mismatch for {sample_id}")
            predicted = row.get("predicted_label")
            column = LABELS.index(predicted) if predicted in LABELS else 3
            matrices[method, cluster_index[str(row["reference_id"])]][LABELS.index(row["gold_label"]), column] += 1
    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, len(clusters), size=(replicates, len(clusters)))
    draws = matrices[:, sampled, :, :].sum(axis=2)
    diagonal = np.stack([draws[:, :, index, index] for index in range(3)], axis=-1)
    true_counts = draws.sum(axis=-1)
    predicted_counts = draws[:, :, :, :3].sum(axis=-2)
    f1_denominator = true_counts + predicted_counts
    f1 = np.divide(2 * diagonal, f1_denominator, out=np.zeros_like(diagonal, dtype=float), where=f1_denominator != 0)
    macro = f1.mean(axis=-1)
    micro = diagonal.sum(axis=-1) / draws.sum(axis=(-1, -2))
    actual_a = metrics_from_confusion(_matrix_for_records(records_a))
    actual_b = metrics_from_confusion(_matrix_for_records(records_b))
    result = {"seed": seed, "replicates": replicates, "cluster_n": len(clusters),
              "sampling_unit": "reference article", "difference_direction": "B minus A",
              "interval": "paired percentile bootstrap, 95%", "metric_differences": {}}
    for name, values in (("micro_f1", micro[1] - micro[0]), ("macro_f1", macro[1] - macro[0])):
        low, high = np.quantile(values, [0.025, 0.975])
        result["metric_differences"][name] = {"estimate": actual_b[name] - actual_a[name],
                                                "ci_low": float(low), "ci_high": float(high)}
    return result


def default_comparisons(conditions: Iterable[str]) -> list[tuple[str, str]]:
    available = set(conditions)
    pairs = []
    if {"BM25@20", "BM25+MonoT5@20"} <= available:
        pairs.append(("BM25@20", "BM25+MonoT5@20"))
    for method in RETRIEVAL_METHODS:
        for low, high in ((5, 10), (10, 20), (5, 20)):
            pair = (f"{method}@{low}", f"{method}@{high}")
            if set(pair) <= available:
                pairs.append(pair)
    return pairs


def retrieval_condition_diagnostics(class_records: list[dict], retrieval_records: list[dict]) -> dict:
    lookup = {(row["id"], row["method"]): row for row in retrieval_records}
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in class_records:
        try:
            method, k_text = row["condition"].rsplit("@", 1)
            k = int(k_text)
        except (ValueError, KeyError):
            continue
        retrieval = lookup.get((row["id"], method))
        if retrieval is None or k not in KS:
            continue
        if retrieval["gold_evidence_count"] == 0:
            stratum = "no_mapped_gold_evidence"
        elif retrieval[f"hit_at_{k}"]:
            stratum = "at_least_one_gold_sentence_retrieved"
        else:
            stratum = "no_gold_sentence_retrieved"
        groups[f"{row['condition']}::{stratum}"].append(row)
    result = {}
    for key, rows in groups.items():
        condition, stratum = key.split("::", 1)
        result.setdefault(condition, {})[stratum] = {
            "n": len(rows), "correct": sum(row["correct"] for row in rows),
            "accuracy": statistics.mean(row["correct"] for row in rows),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--train-labels", type=Path)
    parser.add_argument("--classification", type=Path, action="append", default=[])
    parser.add_argument("--prediction", action="append", default=[], help="CONDITION=PATH for a file without condition fields")
    parser.add_argument("--retrieval", type=Path)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261231)
    parser.add_argument("--no-baseline", action="store_true")
    args = parser.parse_args()
    labels = load_labels(read_jsonl(args.labels))
    if args.inputs:
        validate_model_inputs(read_jsonl(args.inputs), labels)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    grouped: dict[str, list[dict]] = defaultdict(list)
    source_files = [args.labels]
    for path in args.classification:
        source_files.append(path)
        for row in read_jsonl(path):
            if not row.get("condition"):
                raise ValueError(f"Missing condition in {path}")
            grouped[str(row["condition"])].append(row)
    for assignment in args.prediction:
        condition, path_text = assignment.split("=", 1)
        path = Path(path_text)
        source_files.append(path)
        for row in read_jsonl(path):
            if row.get("condition", condition) != condition:
                raise ValueError(f"Contradictory condition in {path}")
            grouped[condition].append({**row, "condition": condition})
    baseline_meta = None
    if not args.no_baseline:
        training = read_jsonl(args.train_labels) if args.train_labels else None
        condition, rows, baseline_meta = majority_baseline(labels, training)
        if condition in grouped:
            raise ValueError(f"Baseline condition already present: {condition}")
        grouped[condition] = rows
    class_summary = {}
    class_records_by_condition = {}
    class_records = []
    for condition, rows in grouped.items():
        metrics, records = evaluate_classification(labels, rows, condition)
        class_summary[condition] = metrics
        class_records_by_condition[condition] = records
        class_records.extend(records)
    retrieval_summary = None
    retrieval_records = []
    if args.retrieval:
        source_files.append(args.retrieval)
        corpus = read_jsonl(args.corpus) if args.corpus else None
        retrieval_summary, retrieval_records = evaluate_retrieval(labels, read_jsonl(args.retrieval), corpus)
    comparisons = []
    for condition_a, condition_b in default_comparisons(grouped):
        bootstrap = cluster_bootstrap(class_records_by_condition[condition_a], class_records_by_condition[condition_b],
                                      replicates=args.bootstrap, seed=args.seed)
        comparisons.append({"condition_a": condition_a, "condition_b": condition_b,
                            "cluster_bootstrap": bootstrap,
                            "mcnemar": exact_mcnemar(class_records_by_condition[condition_a], class_records_by_condition[condition_b])})
    summary = {
        "evaluation_protocol_version": "1.0",
        "n": len(labels), "reference_article_n": len({row["reference_id"] for row in labels.values()}),
        "label_order": list(LABELS), "class_distribution": dict(Counter(row["label"] for row in labels.values())),
        "baseline": baseline_meta, "classification": class_summary, "retrieval": retrieval_summary,
        "paired_comparisons": comparisons,
        "retrieval_hit_conditioned_classification": retrieval_condition_diagnostics(class_records, retrieval_records),
        "interpretation_notes": [
            "All expected IDs remain in classification denominators. Missing and failed outputs count as incorrect.",
            "Micro-F1 includes the failure output as a zero-gold-support fourth class. Macro-F1 averages the three semantic classes.",
            "Retrieval scores exclude queries without any mapped gold sentence and disclose those counts. Empty gold is not a retrieval failure label.",
            "Cluster bootstrap resamples reference articles. It does not measure training-seed variation.",
            "Fixed-checkpoint gold-evidence diagnostics describe a changed input condition and are not a guaranteed performance upper bound.",
        ],
    }
    write_json(args.output_dir / "evaluation_summary.json", summary)
    class_table = [{key: metrics[key] for key in ("condition", "n", "correct", "accuracy", "micro_f1", "macro_f1", "covered_n", "coverage", "failure_n", "failure_rate", "covered_accuracy", "missing_prediction_n")}
                   for metrics in class_summary.values()]
    write_csv(args.output_dir / "classification_metrics.csv", class_table)
    write_csv(args.output_dir / "classification_per_class.csv", [
        {"condition": condition, "label": label, **values}
        for condition, metrics in class_summary.items() for label, values in metrics["per_class"].items()])
    write_csv(args.output_dir / "classification_per_sample.csv", class_records)
    write_csv(args.output_dir / "retrieval_per_sample.csv", retrieval_records)
    if retrieval_summary:
        write_csv(args.output_dir / "retrieval_metrics.csv", [{"method": method, **values}
                  for method, values in retrieval_summary["methods"].items()])
    comparison_rows = []
    for comparison in comparisons:
        for metric, values in comparison["cluster_bootstrap"]["metric_differences"].items():
            comparison_rows.append({"condition_a": comparison["condition_a"], "condition_b": comparison["condition_b"],
                                    "difference_direction": "B minus A", "metric": metric, **values,
                                    **{key: comparison["mcnemar"][key] for key in ("a_correct_b_wrong", "a_wrong_b_correct", "exact_two_sided_p")}})
    write_csv(args.output_dir / "paired_comparisons.csv", comparison_rows)
    for optional in (args.train_labels, args.inputs, args.corpus):
        if optional:
            source_files.append(optional)
    write_json(args.output_dir / "evaluation_manifest.json", {
        "script_sha256": file_hash(Path(__file__)), "bootstrap_replicates": args.bootstrap, "seed": args.seed,
        "input_files": [{"path": str(path), "bytes": path.stat().st_size, "sha256": file_hash(path)} for path in dict.fromkeys(source_files)],
    })
    print(json.dumps({"n": summary["n"], "classification": class_table,
                      "retrieval": retrieval_summary, "output_dir": str(args.output_dir)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
