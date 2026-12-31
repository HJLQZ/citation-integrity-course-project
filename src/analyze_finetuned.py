"""Compare frozen-checkpoint and Dev-selected trained classifiers on Test."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

from evaluate import (cluster_bootstrap, evaluate_classification, exact_mcnemar,
                      load_labels, read_jsonl)


CONDITIONS = {5: "BM25+MonoT5@5", 10: "BM25+MonoT5@10", 20: "BM25+MonoT5@20"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def selected(rows: list[dict[str, Any]], condition: str) -> list[dict[str, Any]]:
    return [row for row in rows if row.get("condition") == condition]


def paired_summary(labels: dict[str, dict], baseline_rows: list[dict],
                   fine_rows: list[dict], condition: str, *,
                   bootstrap_replicates: int, seed: int) -> dict[str, Any]:
    base_metrics, base_records = evaluate_classification(labels, baseline_rows, condition)
    fine_metrics, fine_records = evaluate_classification(labels, fine_rows, condition)
    return {
        "condition": condition,
        "baseline": base_metrics,
        "fine_tuned": fine_metrics,
        "paired_bootstrap": cluster_bootstrap(
            base_records, fine_records, replicates=bootstrap_replicates, seed=seed),
        "mcnemar": exact_mcnemar(base_records, fine_records),
    }


def run(labels_path: Path, baseline_path: Path, fine_assignments: list[str],
        output_dir: Path, bootstrap_replicates: int, seed: int) -> dict[str, Any]:
    labels = load_labels(read_jsonl(labels_path))
    baseline_all = read_jsonl(baseline_path)
    fine_paths: dict[int, Path] = {}
    for assignment in fine_assignments:
        k_text, path_text = assignment.split("=", 1)
        k = int(k_text)
        if k not in CONDITIONS or k in fine_paths:
            raise ValueError(f"Invalid or duplicate fine-tuned k: {k_text}")
        fine_paths[k] = Path(path_text)
    if set(fine_paths) != set(CONDITIONS):
        raise ValueError("Provide exactly one fine-tuned prediction file for each of k=5, 10, 20")

    comparisons = []
    for k, condition in CONDITIONS.items():
        base_rows = selected(baseline_all, condition)
        fine_all = read_jsonl(fine_paths[k])
        fine_rows = selected(fine_all, condition)
        if not base_rows:
            raise ValueError(f"Baseline predictions missing condition {condition}")
        if not fine_rows:
            raise ValueError(f"Fine-tuned predictions missing condition {condition}")
        comparisons.append(paired_summary(
            labels, base_rows, fine_rows, condition,
            bootstrap_replicates=bootstrap_replicates, seed=seed))

    for low, high in ((5, 10), (10, 20), (5, 20)):
        condition_low, condition_high = CONDITIONS[low], CONDITIONS[high]
        rows_low = selected(read_jsonl(fine_paths[low]), condition_low)
        rows_high = selected(read_jsonl(fine_paths[high]), condition_high)
        comparisons.append(paired_summary(
            labels, rows_low, rows_high, f"fine-tuned {condition_low} vs {condition_high}",
            bootstrap_replicates=bootstrap_replicates, seed=seed))

    result = {
        "test_n": len(labels),
        "reference_article_n": len({row["reference_id"] for row in labels.values()}),
        "bootstrap_replicates": bootstrap_replicates,
        "seed": seed,
        "difference_direction": "fine-tuned minus comparator",
        "comparison_n": len(comparisons),
        "comparisons": comparisons,
        "limitations": [
            "Each training condition uses one registered seed.",
            "The article-cluster bootstrap represents Test-corpus resampling uncertainty, not seed variation.",
            "The fine-tuned checkpoints are Dev-selected adapters for the released citation-level protocol.",
        ],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "finetuned_comparisons.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    rows = []
    for item in comparisons:
        row = {"comparison": item["condition"]}
        for label, metrics in (("baseline", item["baseline"]), ("fine_tuned", item["fine_tuned"])):
            for key in ("accuracy", "micro_f1", "macro_f1", "coverage", "failure_n"):
                row[f"{label}_{key}"] = metrics[key]
        row.update({
            "macro_f1_difference": item["paired_bootstrap"]["metric_differences"]["macro_f1"]["estimate"],
            "macro_f1_ci_low": item["paired_bootstrap"]["metric_differences"]["macro_f1"]["ci_low"],
            "macro_f1_ci_high": item["paired_bootstrap"]["metric_differences"]["macro_f1"]["ci_high"],
            "micro_f1_difference": item["paired_bootstrap"]["metric_differences"]["micro_f1"]["estimate"],
            "micro_f1_ci_low": item["paired_bootstrap"]["metric_differences"]["micro_f1"]["ci_low"],
            "micro_f1_ci_high": item["paired_bootstrap"]["metric_differences"]["micro_f1"]["ci_high"],
            "mcnemar_exact_p": item["mcnemar"]["exact_two_sided_p"],
            "baseline_correct_finetuned_wrong": item["mcnemar"]["a_correct_b_wrong"],
            "baseline_wrong_finetuned_correct": item["mcnemar"]["a_wrong_b_correct"],
        })
        rows.append(row)
    with (output_dir / "finetuned_comparisons.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    manifest = {"seed": seed, "bootstrap_replicates": bootstrap_replicates,
                "input_files": [{"path": str(path), "bytes": path.stat().st_size,
                                 "sha256": sha256(path)}
                                for path in [labels_path, baseline_path, *fine_paths.values()]]}
    (output_dir / "finetuned_comparison_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True,
                        help="Predictions from the author-linked frozen checkpoint")
    parser.add_argument("--fine", action="append", required=True, metavar="K=PATH",
                        help="Fine-tuned Test predictions for k=5, 10 and 20")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261231)
    args = parser.parse_args()
    result = run(args.labels, args.baseline, args.fine, args.output_dir,
                 args.bootstrap, args.seed)
    compact = [{"condition": item["condition"],
                "baseline_macro_f1": item["baseline"]["macro_f1"],
                "fine_tuned_macro_f1": item["fine_tuned"]["macro_f1"],
                "macro_f1_difference": item["paired_bootstrap"]["metric_differences"]["macro_f1"]}
               for item in result["comparisons"]]
    print(json.dumps(compact, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
