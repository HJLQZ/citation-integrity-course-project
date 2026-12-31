"""Validate retrieval artifacts without reading labels or evidence annotations."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import statistics
import sys

import retrieve


def audit(inputs_path: Path, corpus_path: Path, output_path: Path,
          manifest_path: Path, require_ok: bool = True) -> dict:
    all_inputs = retrieve.read_jsonl(inputs_path)
    corpus = retrieve.validate_inputs(all_inputs, retrieve.read_jsonl(corpus_path))
    rows = retrieve.read_jsonl(output_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    config = manifest["configuration"]
    limit = config.get("limit")
    inputs = all_inputs if limit is None else all_inputs[:limit]
    expected = {str(row["id"]): row for row in inputs}
    errors = []

    def check(condition: bool, message: str) -> None:
        if not condition:
            errors.append(message)

    check(config["inputs_sha256"] == retrieve.sha256(inputs_path), "Input byte hash mismatch")
    check(config["corpus_sha256"] == retrieve.sha256(corpus_path), "Corpus byte hash mismatch")
    check(config["input_count"] == len(inputs), "Manifest input count mismatch")
    check(config["full_input_count"] == len(all_inputs), "Manifest full input count mismatch")
    check(manifest.get("completed_count") == len(rows), "Manifest completed count mismatch")
    check(manifest["run_signature"] == retrieve.canonical_hash(config), "Manifest signature mismatch")
    ids = [str(row["id"]) for row in rows]
    check(len(ids) == len(set(ids)), "Duplicate output IDs")
    check(set(ids) == set(expected), "Output IDs do not equal requested input IDs")
    counts = Counter()
    stage_counts = {"bm25": Counter(), "monot5": Counter()}
    candidate_counts = []
    timings = {"bm25_search_seconds": [], "monot5_seconds": []}
    candidate_limit = config["candidate_count"]
    base_fields = ("sentence_id", "text", "par_id", "sentence_index")
    for row in rows:
        sample_id = str(row["id"])
        prefix = f"{sample_id}: "
        if sample_id not in expected:
            continue
        source = expected[sample_id]
        reference = str(source["reference_id"])
        check(str(row["reference_id"]) == reference, prefix + "Reference mismatch")
        check(row["query"] == source["query"], prefix + "Query mismatch")
        check(row["run_signature"] == manifest["run_signature"], prefix + "Run signature mismatch")
        counts[row.get("status", "missing")] += 1
        stage_counts["bm25"][row.get("bm25_status", "missing")] += 1
        stage_counts["monot5"][row.get("monot5_status", "missing")] += 1
        bm25, reranked = row["bm25"], row["bm25_monot5"]
        empty_retrieval = row.get("status") == "no_bm25_hits"
        if empty_retrieval:
            check(not bm25 and not reranked, prefix + "No-hit status has nonempty candidates")
            check(row.get("bm25_status") == "no_bm25_hits", prefix + "No-hit BM25 status mismatch")
            expected_monot5 = "not_run" if config["bm25_only"] else "no_candidates"
            check(row.get("monot5_status") == expected_monot5, prefix + "No-hit MonoT5 status mismatch")
        if require_ok:
            check(row.get("status") in {"ok", "no_bm25_hits"}, prefix + "Retrieval execution failed")
            check(row.get("bm25_status") in {"ok", "no_bm25_hits"}, prefix + "BM25 execution failed")
            if not config["bm25_only"] and not empty_retrieval:
                check(row.get("monot5_status") == "ok", prefix + "MonoT5 status is not ok")
        candidate_counts.append(len(bm25))
        check(len(bm25) <= candidate_limit, prefix + "Too many candidates")
        sentence_lookup = {str(sentence["sentence_id"]): (i, sentence)
                           for i, sentence in enumerate(corpus[reference])}
        seen = set()
        previous = None
        for rank, candidate in enumerate(bm25, 1):
            sentence_id = str(candidate["sentence_id"])
            check(sentence_id not in seen, prefix + "Duplicate BM25 candidate")
            seen.add(sentence_id)
            check(sentence_id in sentence_lookup, prefix + "Candidate missing from corpus")
            if sentence_id in sentence_lookup:
                flat_index, original = sentence_lookup[sentence_id]
                for field in base_fields:
                    if field in original:
                        check(candidate.get(field) == original[field], prefix + f"Corpus {field} mismatch")
                check(candidate["lucene_doc_id"] == f"sent_{flat_index}", prefix + "Local Lucene ID mismatch")
            check(candidate["bm25_rank"] == rank, prefix + "BM25 rank mismatch")
            score = candidate["bm25_score"]
            check(isinstance(score, (int, float)) and math.isfinite(score), prefix + "Nonfinite BM25 score")
            if previous is not None:
                check(previous["bm25_score"] >= score, prefix + "BM25 scores are not descending")
                if previous["bm25_score"] == score:
                    check(previous["lucene_doc_id"] <= candidate["lucene_doc_id"], prefix + "BM25 score-tie order differs")
            previous = candidate
        if config["bm25_only"]:
            check(not reranked, prefix + "Unexpected MonoT5 output in BM25-only run")
        elif row.get("monot5_status") == "ok":
            check(len(reranked) == len(bm25), prefix + "MonoT5 candidate count mismatch")
            check({str(x["sentence_id"]) for x in reranked} == seen, prefix + "MonoT5 candidate set mismatch")
            bm25_lookup = {str(x["sentence_id"]): x for x in bm25}
            previous = None
            for rank, candidate in enumerate(reranked, 1):
                sentence_id = str(candidate["sentence_id"])
                original = bm25_lookup.get(sentence_id)
                if original is not None:
                    for field, value in original.items():
                        check(candidate.get(field) == value, prefix + f"MonoT5 changed {field}")
                check(candidate["monot5_rank"] == rank, prefix + "MonoT5 rank mismatch")
                score = candidate["monot5_score"]
                check(isinstance(score, (int, float)) and math.isfinite(score), prefix + "Nonfinite MonoT5 score")
                if previous is not None:
                    check(previous["monot5_score"] >= score, prefix + "MonoT5 scores are not descending")
                    if previous["monot5_score"] == score:
                        check(previous["bm25_rank"] < candidate["bm25_rank"], prefix + "MonoT5 stable score-tie order differs")
                previous = candidate
        for name, values in timings.items():
            value = row.get("timing", {}).get(name)
            if value is not None:
                check(isinstance(value, (int, float)) and math.isfinite(value) and value >= 0,
                      prefix + f"Invalid timing {name}")
                if isinstance(value, (int, float)) and math.isfinite(value):
                    values.append(value)
    return {
        "audit_passed": not errors,
        "error_count": len(errors),
        "errors": errors,
        "output_sha256": retrieve.sha256(output_path),
        "inputs_sha256": retrieve.sha256(inputs_path),
        "corpus_sha256": retrieve.sha256(corpus_path),
        "run_signature": manifest["run_signature"],
        "expected_count": len(inputs),
        "output_count": len(rows),
        "status_counts": dict(counts),
        "execution_error_count": sum(value for key, value in counts.items()
                                     if key not in {"ok", "no_bm25_hits"}),
        "empty_retrieval_count": counts["no_bm25_hits"],
        "stage_status_counts": {key: dict(value) for key, value in stage_counts.items()},
        "candidate_counts": {"min": min(candidate_counts, default=0),
                             "max": max(candidate_counts, default=0),
                             "sum": sum(candidate_counts),
                             "mean": statistics.mean(candidate_counts) if candidate_counts else 0},
        "timing_seconds": {name: {"count": len(values), "sum": sum(values),
                                   "mean": statistics.mean(values) if values else None,
                                   "median": statistics.median(values) if values else None}
                           for name, values in timings.items()},
        "scope": "Structural artifact validation using model-facing inputs and corpus only. No labels are read.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--allow-failures", action="store_true")
    args = parser.parse_args()
    manifest = args.manifest or args.output.with_suffix(".manifest.json")
    report = audit(args.inputs, args.corpus, args.output, manifest, not args.allow_failures)
    retrieve.write_json(args.report, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["audit_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
