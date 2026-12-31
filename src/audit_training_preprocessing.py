"""Audit Train/Dev retrieval and length failures without loading Test files."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any

from classify import load_corpus, load_inputs, load_retrieval, read_jsonl
from evaluate import load_labels
from model_adapter import load_tokenizer
from train_finetune import CONDITION_TO_METHOD, file_sha256, prepare_split


ROOT = Path(__file__).resolve().parents[1]


def audit_split(split: str, condition: str, max_length: int, tokenizer,
                corpus: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    inputs_path = ROOT / f"data/inputs/{split}.jsonl"
    labels_path = ROOT / f"data/labels/{split}.jsonl"
    retrieval_path = ROOT / f"results/retrieval_{split}.jsonl"
    inputs = load_inputs(inputs_path)
    labels = load_labels(read_jsonl(labels_path))
    retrieval = load_retrieval(retrieval_path)
    prepared, failures = prepare_split(inputs, labels, retrieval, tokenizer,
                                       condition, max_length, corpus)
    failure_counts = Counter(row["status"] for row in failures)
    report = {
        "split": split,
        "input_n": len(inputs),
        "fit_eligible_n": len(prepared),
        "failure_n": len(failures),
        "failure_status_counts": dict(failure_counts),
        "label_counts_all_inputs": dict(Counter(row["label"] for row in labels.values())),
        "inputs_sha256": file_sha256(inputs_path),
        "labels_sha256": file_sha256(labels_path),
        "retrieval_sha256": file_sha256(retrieval_path),
        "failures": failures,
    }
    return report, prepared


def run(condition: str, max_length: int) -> dict[str, Any]:
    if condition not in CONDITION_TO_METHOD:
        raise ValueError(f"Unsupported condition {condition!r}")
    corpus_path = ROOT / "data/corpus.jsonl"
    corpus = load_corpus(corpus_path)
    tokenizer = load_tokenizer(ROOT / "models/longformer-tokenizer")
    splits = {}
    for split in ("train", "dev"):
        report, _ = audit_split(split, condition, max_length, tokenizer, corpus)
        splits[split] = report
    return {
        "condition": condition,
        "max_length": max_length,
        "overflow_policy": "No truncation. Train failures are excluded from optimization. Dev failures remain in the full denominator.",
        "test_inputs_loaded": False,
        "corpus_sha256": file_sha256(corpus_path),
        "splits": splits,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", choices=tuple(CONDITION_TO_METHOD), required=True)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    result = run(args.condition, args.max_length)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    compact = {
        split: {key: value for key, value in report.items()
                if key in ("input_n", "fit_eligible_n", "failure_n", "failure_status_counts")}
        for split, report in result["splits"].items()
    }
    print(json.dumps({"condition": args.condition, "splits": compact},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
