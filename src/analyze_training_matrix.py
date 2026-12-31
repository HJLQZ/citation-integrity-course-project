"""Audit and compare frozen versus trained classifiers for six retrieval conditions."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

from evaluate import (cluster_bootstrap, evaluate_classification, exact_mcnemar,
                      load_labels, read_jsonl)


CONDITIONS = (
    "BM25@5", "BM25@10", "BM25@20",
    "BM25+MonoT5@5", "BM25+MonoT5@10", "BM25+MonoT5@20",
)
SLUGS = {
    "BM25@5": "bm25_k5",
    "BM25@10": "bm25_k10",
    "BM25@20": "bm25_k20",
    "BM25+MonoT5@5": "bm25_monot5_k5",
    "BM25+MonoT5@10": "bm25_monot5_k10",
    "BM25+MonoT5@20": "bm25_monot5_k20",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def parse_assignments(items: list[str], name: str) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for item in items:
        key, separator, value = item.partition("=")
        if not separator or key not in CONDITIONS or not value or key in result:
            raise ValueError(f"Invalid, incomplete or duplicate {name} assignment: {item!r}")
        result[key] = Path(value)
    if set(result) != set(CONDITIONS):
        missing = sorted(set(CONDITIONS) - set(result))
        raise ValueError(f"Provide exactly one {name} file for every condition. Missing {missing}")
    return result


def condition_rows(rows: list[dict[str, Any]], condition: str) -> list[dict[str, Any]]:
    return [row for row in rows if row.get("condition") == condition]


def validate_complete_rows(labels: dict[str, dict], rows: list[dict[str, Any]], name: str) -> None:
    ids = [str(row["id"]) for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate IDs in {name}")
    if set(ids) != set(labels):
        missing = sorted(set(labels) - set(ids))
        extra = sorted(set(ids) - set(labels))
        raise ValueError(f"Incomplete or unexpected IDs in {name}. Missing {missing[:5]}, extra {extra[:5]}")


def validate_training_manifests(manifest_paths: dict[str, Path]) -> dict[str, dict[str, Any]]:
    manifests = {}
    for condition, path in manifest_paths.items():
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest.get("condition") != condition:
            raise ValueError(f"Training manifest condition mismatch for {condition}")
        if not manifest.get("finished_utc"):
            raise ValueError(f"Training is not complete for {condition}")
        if manifest.get("selection_uses_test") is not False:
            raise ValueError(f"Test influenced checkpoint selection for {condition}")
        if manifest.get("test_files_loaded_by_fit_process") is not False:
            raise ValueError(f"Training process loaded Test files for {condition}")
        if not manifest.get("best_checkpoint_sha256"):
            raise ValueError(f"Frozen checkpoint hash is missing for {condition}")
        manifests[condition] = manifest
    return manifests


def compare_pair(labels: dict[str, dict], rows_a: list[dict[str, Any]],
                 rows_b: list[dict[str, Any]], condition_a: str, condition_b: str,
                 name: str, *, bootstrap_replicates: int, seed: int) -> dict[str, Any]:
    metrics_a, records_a = evaluate_classification(labels, rows_a, condition_a)
    metrics_b, records_b = evaluate_classification(labels, rows_b, condition_b)
    return {
        "comparison": name,
        "method_a": condition_a,
        "method_b": condition_b,
        "difference_direction": "method B minus method A",
        "method_a_metrics": metrics_a,
        "method_b_metrics": metrics_b,
        "paired_bootstrap": cluster_bootstrap(
            records_a, records_b, replicates=bootstrap_replicates, seed=seed),
        "mcnemar": exact_mcnemar(records_a, records_b),
    }


def run(labels_path: Path, baseline_path: Path, fine_paths: dict[str, Path],
        training_manifest_paths: dict[str, Path], output_dir: Path,
        bootstrap_replicates: int, seed: int) -> dict[str, Any]:
    labels = load_labels(read_jsonl(labels_path))
    baseline_all = read_jsonl(baseline_path)
    manifests = validate_training_manifests(training_manifest_paths)
    baseline = {}
    fine = {}
    for condition in CONDITIONS:
        baseline[condition] = condition_rows(baseline_all, condition)
        fine[condition] = condition_rows(read_jsonl(fine_paths[condition]), condition)
        validate_complete_rows(labels, baseline[condition], f"baseline {condition}")
        validate_complete_rows(labels, fine[condition], f"trained {condition}")

    comparisons = []
    for condition in CONDITIONS:
        comparisons.append(compare_pair(
            labels, baseline[condition], fine[condition], condition, condition,
            f"frozen vs trained {condition}",
            bootstrap_replicates=bootstrap_replicates, seed=seed))
    for k in (5, 10, 20):
        bm25 = f"BM25@{k}"
        reranked = f"BM25+MonoT5@{k}"
        comparisons.append(compare_pair(
            labels, fine[bm25], fine[reranked], bm25, reranked,
            f"trained BM25 vs trained BM25+MonoT5 at @{k}",
            bootstrap_replicates=bootstrap_replicates, seed=seed))

    result = {
        "test_n": len(labels),
        "reference_article_n": len({row["reference_id"] for row in labels.values()}),
        "bootstrap_replicates": bootstrap_replicates,
        "seed": seed,
        "comparison_n": len(comparisons),
        "comparisons": comparisons,
        "training_conditions": {
            condition: {
                "best_epoch": manifests[condition].get("best_epoch"),
                "best_dev_macro_f1": manifests[condition].get("best_dev_macro_f1"),
                "best_dev_micro_f1": manifests[condition].get("best_dev_micro_f1"),
                "checkpoint_sha256": manifests[condition]["best_checkpoint_sha256"],
            }
            for condition in CONDITIONS
        },
        "limitations": [
            "Each trained condition uses one registered random seed.",
            "The article-cluster bootstrap estimates uncertainty from the fixed Test corpus, not from repeated training seeds.",
            "The trained checkpoints are Dev-selected adapters for the released citation-level protocol.",
            "The frozen-checkpoint comparison measures the effect of supervised Train fine-tuning under matched retrieval inputs.",
        ],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "training_matrix_comparisons.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    csv_rows = []
    for item in comparisons:
        a = item["method_a_metrics"]
        b = item["method_b_metrics"]
        macro = item["paired_bootstrap"]["metric_differences"]["macro_f1"]
        micro = item["paired_bootstrap"]["metric_differences"]["micro_f1"]
        csv_rows.append({
            "comparison": item["comparison"],
            "method_a": item["method_a"],
            "method_b": item["method_b"],
            "method_a_accuracy": a["accuracy"],
            "method_b_accuracy": b["accuracy"],
            "method_a_macro_f1": a["macro_f1"],
            "method_b_macro_f1": b["macro_f1"],
            "macro_f1_delta_b_minus_a": macro["estimate"],
            "macro_f1_ci_low": macro["ci_low"],
            "macro_f1_ci_high": macro["ci_high"],
            "method_a_coverage": a["coverage"],
            "method_b_coverage": b["coverage"],
            "method_a_failure_n": a["failure_n"],
            "method_b_failure_n": b["failure_n"],
            "micro_f1_delta_b_minus_a": micro["estimate"],
            "micro_f1_ci_low": micro["ci_low"],
            "micro_f1_ci_high": micro["ci_high"],
            "mcnemar_exact_p": item["mcnemar"]["exact_two_sided_p"],
            "method_a_correct_method_b_wrong": item["mcnemar"]["a_correct_b_wrong"],
            "method_a_wrong_method_b_correct": item["mcnemar"]["a_wrong_b_correct"],
        })
    with (output_dir / "training_matrix_comparisons.csv").open(
            "w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)

    input_paths = [labels_path, baseline_path, *fine_paths.values(), *training_manifest_paths.values()]
    manifest = {
        "seed": seed,
        "bootstrap_replicates": bootstrap_replicates,
        "test_n": len(labels),
        "input_files": [
            {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)}
            for path in input_paths
        ],
    }
    (output_dir / "training_matrix_comparison_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--fine", action="append", required=True, metavar="CONDITION=PATH")
    parser.add_argument("--training-manifest", action="append", required=True,
                        metavar="CONDITION=PATH")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261231)
    args = parser.parse_args()
    fine_paths = parse_assignments(args.fine, "fine-tuned prediction")
    manifest_paths = parse_assignments(args.training_manifest, "training manifest")
    result = run(args.labels, args.baseline, fine_paths, manifest_paths,
                 args.output_dir, args.bootstrap, args.seed)
    compact = [
        {"comparison": row["comparison"],
         "method_a_macro_f1": row["method_a_metrics"]["macro_f1"],
         "method_b_macro_f1": row["method_b_metrics"]["macro_f1"],
         "macro_f1_delta_b_minus_a": row["paired_bootstrap"]["metric_differences"]["macro_f1"]}
        for row in result["comparisons"]
    ]
    print(json.dumps(compact, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
