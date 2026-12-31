"""Train one retrieval-conditioned MultiVerS citation classifier.

The fit process reads only Train and Dev.  It has no Test path or Test-data
loader.  One citation is one supervised example.  The frozen retrieval output
supplies rank-ordered sentence text, while the independent label file supplies
the three-way class target.  Rationale loss remains disabled, as in the paper.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any, Mapping, Sequence

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

from classify import load_corpus, load_inputs, load_retrieval, read_jsonl
from evaluate import evaluate_classification, load_labels
from model_adapter import (LABELS as MODEL_LABELS, CitationIntegrityModel, InputTooLongError,
                           collate_inputs, load_tokenizer, tokenize_input)


ROOT = Path(__file__).resolve().parents[1]
CONDITION_TO_METHOD = {
    "BM25+MonoT5@5": ("bm25_monot5", 5),
    "BM25+MonoT5@10": ("bm25_monot5", 10),
    "BM25+MonoT5@20": ("bm25_monot5", 20),
    "BM25@5": ("bm25", 5),
    "BM25@10": ("bm25", 10),
    "BM25@20": ("bm25", 20),
}
LABEL_INDEX = {label: index for index, label in enumerate(MODEL_LABELS)}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def configure_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def choose_sentences(row: Mapping[str, Any], retrieval: Mapping[str, Any],
                     condition: str, k: int) -> tuple[list[dict[str, Any]], str | None]:
    if str(retrieval.get("id")) != str(row["id"]):
        raise ValueError(f"Retrieval ID mismatch for {row['id']}")
    if retrieval.get("reference_id") != row["reference_id"]:
        raise ValueError(f"Retrieval reference mismatch for {row['id']}")
    if retrieval.get("query") is not None and retrieval["query"] != row["query"]:
        raise ValueError(f"Retrieval query mismatch for {row['id']}")
    method, expected_k = CONDITION_TO_METHOD[condition]
    if k != expected_k:
        raise ValueError(f"Requested k={k} does not match {condition}")
    ranking = retrieval.get(method) or []
    if not ranking:
        stage = "bm25_status" if method == "bm25" else "monot5_status"
        return [], str(retrieval.get(stage) or retrieval.get("status") or "empty_ranking")
    selected = list(ranking[:k])
    if any(not isinstance(item.get("text"), str) or not item["text"].strip() for item in selected):
        raise ValueError(f"Empty candidate sentence for {row['id']}")
    sentence_ids = [item.get("sentence_id") for item in selected]
    if any(not sentence_id for sentence_id in sentence_ids) or len(sentence_ids) != len(set(sentence_ids)):
        raise ValueError(f"Invalid or duplicate sentence IDs for {row['id']}")
    return selected, None


def prepare_split(inputs: Sequence[Mapping[str, str]], labels: Mapping[str, Mapping[str, Any]],
                  retrieval: Mapping[str, Mapping[str, Any]], tokenizer,
                  condition: str, max_length: int,
                  corpus: Mapping[str, Mapping[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if {str(row["id"]) for row in inputs} != set(labels):
        raise ValueError("Input and label IDs differ")
    if {str(row["id"]) for row in inputs} != set(retrieval):
        raise ValueError("Input and retrieval IDs differ")
    k = CONDITION_TO_METHOD[condition][1]
    prepared: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for row in inputs:
        sample_id = str(row["id"])
        label = labels[sample_id]["label"]
        if label not in LABEL_INDEX:
            raise ValueError(f"Unknown label {label!r} for {sample_id}")
        candidates, status = choose_sentences(row, retrieval[sample_id], condition, k)
        if status is not None:
            failures.append({"id": sample_id, "reference_id": row["reference_id"],
                             "status": "upstream_retrieval_failure", "upstream_status": status,
                             "predicted_label": None, "condition": condition})
            continue
        for candidate in candidates:
            sentence_id = candidate["sentence_id"]
            if sentence_id not in corpus:
                raise ValueError(f"Candidate sentence {sentence_id!r} is absent from the corpus")
            source = corpus[sentence_id]
            if source["reference_id"] != row["reference_id"]:
                raise ValueError(f"Candidate sentence {sentence_id!r} belongs to another reference")
            if source["text"] != candidate["text"]:
                raise ValueError(f"Candidate text differs from source sentence {sentence_id!r}")
        sentences = [item["text"] for item in candidates]
        try:
            encoded = tokenize_input(tokenizer, row["query"], sentences,
                                     title=None, max_length=max_length)
        except InputTooLongError as error:
            failures.append({
                "id": sample_id, "reference_id": row["reference_id"],
                "status": "preprocessing_error", "error_type": type(error).__name__,
                "error": str(error), "sequence_length": error.sequence_length,
                "max_length": error.max_length, "predicted_label": None,
                "condition": condition,
            })
            continue
        prepared.append({"id": sample_id, "reference_id": row["reference_id"],
                         "label": label, "label_index": LABEL_INDEX[label],
                         "selected_sentence_ids": [item["sentence_id"] for item in candidates],
                         "selected_sentence_ranks": list(range(1, len(candidates) + 1)),
                         "tokenized": encoded["tokenized"],
                         "sequence_length": encoded["sequence_length"]})
    return prepared, failures


class IndexedDataset(torch.utils.data.Dataset):
    def __init__(self, rows: Sequence[Mapping[str, Any]], indices: Sequence[int] | None = None):
        self.rows = rows
        self.indices = list(range(len(rows))) if indices is None else list(indices)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> Mapping[str, Any]:
        return self.rows[self.indices[index]]


def collate_training(batch: Sequence[Mapping[str, Any]], pad_token_id: int) -> dict[str, Any]:
    tokens = collate_inputs(batch, pad_token_id=pad_token_id, device="cpu")
    tokens["labels"] = torch.tensor([int(row["label_index"]) for row in batch], dtype=torch.long)
    return {"tokens": tokens, "rows": list(batch)}


def batch_predict(model: CitationIntegrityModel, rows: Sequence[Mapping[str, Any]],
                  device: str, pad_token_id: int, batch_size: int,
                  condition: str, failures: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    model.eval()
    predictions = [dict(row) for row in failures]
    with torch.inference_mode():
        for offset in range(0, len(rows), batch_size):
            chunk = rows[offset:offset + batch_size]
            tokens = collate_inputs(chunk, pad_token_id=pad_token_id, device=device)
            outputs = model.predict_batch(tokens)
            for row, output in zip(chunk, outputs):
                predictions.append({"id": row["id"], "reference_id": row["reference_id"],
                                    "condition": condition, "status": "ok",
                                    "predicted_label": output["predicted_label"],
                                    "label_probs": output["label_probs"],
                                    "label_logits": output["label_logits"],
                                    "selected_sentence_ids": row["selected_sentence_ids"],
                                    "sequence_length": row["sequence_length"]})
    return predictions


def checkpoint_is_better(candidate: Mapping[str, Any], best: Mapping[str, Any]) -> bool:
    if candidate["dev_macro_f1"] > best["macro_f1"]:
        return True
    return (candidate["dev_macro_f1"] == best["macro_f1"] and
            candidate["dev_micro_f1"] > best["micro_f1"])


def save_checkpoint(model: CitationIntegrityModel, path: Path, *, epoch: int,
                    condition: str, seed: int, metrics: Mapping[str, Any],
                    source_checkpoint_sha256: str) -> None:
    payload = {
        "state_dict": {key: tensor.detach().to(device="cpu").contiguous()
                       for key, tensor in model.state_dict().items()},
        "epoch": int(epoch), "global_step": None,
        "hyper_parameters": {"hparams": {"label_threshold": None,
                                           "condition": condition, "seed": seed}},
        "training_metadata": {"best_dev_metrics": dict(metrics),
                              "source_checkpoint_sha256": source_checkpoint_sha256,
                              "label_order": list(MODEL_LABELS),
                              "selection_metric": "dev_macro_f1"},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    started_utc = utc_now()
    started = time.perf_counter()
    configure_seed(args.seed)
    if args.condition not in CONDITION_TO_METHOD:
        raise ValueError(f"Unsupported condition {args.condition!r}")
    device = args.device
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if args.train_limit is not None and args.train_limit < 1:
        raise ValueError("--train-limit must be positive")
    if args.dev_limit is not None and args.dev_limit < 1:
        raise ValueError("--dev-limit must be positive")
    if args.batch_size != 1:
        raise ValueError("This adapter pins batch_size=1 to match train_target.py")

    train_inputs = load_inputs(args.train_inputs)
    dev_inputs = load_inputs(args.dev_inputs)
    train_labels = load_labels(read_jsonl(args.train_labels))
    dev_labels = load_labels(read_jsonl(args.dev_labels))
    train_retrieval = load_retrieval(args.train_retrieval)
    dev_retrieval = load_retrieval(args.dev_retrieval)
    corpus = load_corpus(args.corpus)
    tokenizer = load_tokenizer(args.tokenizer)
    train_rows, train_failures = prepare_split(
        train_inputs, train_labels, train_retrieval, tokenizer,
        args.condition, args.max_length, corpus)
    dev_rows, dev_failures = prepare_split(
        dev_inputs, dev_labels, dev_retrieval, tokenizer,
        args.condition, args.max_length, corpus)
    if args.train_limit is not None:
        keep = {str(row["id"]) for row in train_inputs[:args.train_limit]}
        train_rows = [row for row in train_rows if row["id"] in keep]
        train_failures = [row for row in train_failures if row["id"] in keep]
        train_labels = {key: value for key, value in train_labels.items() if key in keep}
    if args.dev_limit is not None:
        keep = {str(row["id"]) for row in dev_inputs[:args.dev_limit]}
        dev_rows = [row for row in dev_rows if row["id"] in keep]
        dev_failures = [row for row in dev_failures if row["id"] in keep]
        dev_labels = {key: value for key, value in dev_labels.items() if key in keep}
    if not train_rows or not dev_labels:
        raise ValueError("Training and Dev must each contain eligible records")
    train_references = {row["reference_id"] for row in train_inputs}
    dev_references = {row["reference_id"] for row in dev_inputs}
    if train_references & dev_references:
        raise ValueError("Train and Dev reference article sets overlap")

    class_counts = Counter(row["label"] for row in train_rows)
    if not args.train_limit and set(class_counts) != set(MODEL_LABELS):
        raise ValueError(f"Train candidates lack a class: {dict(class_counts)}")
    if args.class_reweight:
        maximum = max(class_counts.values())
        class_weights = torch.tensor([maximum / class_counts[label] if class_counts[label] else 0.0
                                      for label in MODEL_LABELS],
                                     dtype=torch.float32, device=device)
    else:
        class_weights = torch.ones(len(MODEL_LABELS), dtype=torch.float32, device=device)

    source_checkpoint_sha256 = file_sha256(args.checkpoint)
    model = CitationIntegrityModel.from_checkpoint(args.checkpoint, args.tokenizer,
                                                    device="cpu", mmap=True)
    old_vocab_size = model.encoder.embeddings.word_embeddings.num_embeddings
    if len(tokenizer) < old_vocab_size or len(tokenizer) - old_vocab_size != 3:
        raise ValueError(f"HealthVer tokenizer extension expected exactly 3 citation tokens, "
                         f"got embeddings={old_vocab_size}, tokenizer={len(tokenizer)}")
    model.encoder.resize_token_embeddings(len(tokenizer))
    with torch.no_grad():
        embedding = model.encoder.embeddings.word_embeddings.weight
        embedding[-3:].copy_(torch.randn(3, embedding.shape[1], dtype=embedding.dtype))
    model.to(device)
    model.requires_grad_(True)
    model.train()
    if args.gradient_checkpointing:
        model.encoder.gradient_checkpointing_enable()

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": 1, "started_utc": started_utc, "condition": args.condition,
        "seed": args.seed, "device": device,
        "gpu_name": torch.cuda.get_device_name(device) if device.startswith("cuda") else None,
        "torch": torch.__version__, "transformers": __import__("transformers").__version__,
        "source_checkpoint": str(args.checkpoint), "source_checkpoint_bytes": args.checkpoint.stat().st_size,
        "source_checkpoint_sha256": source_checkpoint_sha256,
        "source_checkpoint_s3_url": "https://scifact.s3.us-west-2.amazonaws.com/longchecker/latest/checkpoints/healthver.ckpt",
        "source_checkpoint_s3_version_id": "lOWkz_Rh2xibSlvImgQSiD77J10dxf6z",
        "source_checkpoint_s3_etag": "93221aa93ace33a33773db10122345fb-627",
        "tokenizer_size": len(tokenizer), "initial_embedding_size": old_vocab_size,
        "citation_token_embeddings_randomized": 3,
        "train_inputs_sha256": file_sha256(args.train_inputs),
        "corpus_sha256": file_sha256(args.corpus),
        "train_labels_sha256": file_sha256(args.train_labels),
        "dev_inputs_sha256": file_sha256(args.dev_inputs),
        "dev_labels_sha256": file_sha256(args.dev_labels),
        "train_retrieval_sha256": file_sha256(args.train_retrieval),
        "dev_retrieval_sha256": file_sha256(args.dev_retrieval),
        "train_input_n": len(train_inputs), "train_fit_n": len(train_rows),
        "train_input_failure_n": len(train_failures),
        "train_retrieval_failure_n": sum(row["status"] == "upstream_retrieval_failure"
                                          for row in train_failures),
        "train_preprocessing_failure_n": sum(row["status"] == "preprocessing_error"
                                              for row in train_failures),
        "train_failure_status_counts": dict(Counter(row["status"] for row in train_failures)),
        "train_class_counts_fit": dict(class_counts),
        "dev_input_n": len(dev_inputs), "dev_evaluable_n": len(dev_rows),
        "dev_input_failure_n": len(dev_failures),
        "dev_retrieval_failure_n": sum(row["status"] == "upstream_retrieval_failure"
                                        for row in dev_failures),
        "dev_preprocessing_failure_n": sum(row["status"] == "preprocessing_error"
                                            for row in dev_failures),
        "dev_failure_status_counts": dict(Counter(row["status"] for row in dev_failures)),
        "train_reference_n": len(train_references), "dev_reference_n": len(dev_references),
        "epochs": args.epochs, "batch_size": args.batch_size,
        "gradient_accumulation_steps": args.accumulate_grad_batches,
        "effective_batch_size": args.batch_size * args.accumulate_grad_batches,
        "learning_rate": args.learning_rate, "warmup_fraction": args.warmup_fraction,
        "class_reweight": args.class_reweight, "class_weights_model_order": class_weights.detach().cpu().tolist(),
        "rationale_loss_weight": 0.0, "validation_metric": "dev_macro_f1",
        "tie_break": "higher dev micro-F1, then earlier epoch",
        "selection_uses_test": False,
        "test_files_loaded_by_fit_process": False,
        "train_limit": args.train_limit, "dev_limit": args.dev_limit,
        "max_length": args.max_length, "title": None,
        "train_failures": train_failures,
        "dev_failures": dev_failures,
    }
    write_json(output_dir / "training_manifest.json", manifest)

    generator = torch.Generator()
    generator.manual_seed(args.seed)
    train_loader = DataLoader(
        IndexedDataset(train_rows), batch_size=args.batch_size, shuffle=True,
        generator=generator, num_workers=0,
        collate_fn=lambda batch: collate_training(batch, tokenizer.pad_token_id))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.0)
    steps_per_epoch = math.ceil(len(train_rows) / args.accumulate_grad_batches)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = int(total_steps * args.warmup_fraction)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=device.startswith("cuda") and args.fp16)
    best = {"macro_f1": -1.0, "micro_f1": -1.0, "epoch": None}
    epoch_history: list[dict[str, Any]] = []
    optimizer_steps = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        epoch_loss_sum = 0.0
        n_seen = 0
        epoch_started = time.perf_counter()
        for batch_number, batch in enumerate(train_loader, 1):
            tokens = {key: value.to(device) for key, value in batch["tokens"].items()
                      if key != "labels"}
            target = batch["tokens"]["labels"].to(device)
            use_amp = device.startswith("cuda") and args.fp16
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                outputs = model(tokens)
                loss_values = F.cross_entropy(outputs["label_logits"].float(), target,
                                              weight=class_weights, reduction="none")
                loss = loss_values.mean()
            scaled_loss = loss / args.accumulate_grad_batches
            scaler.scale(scaled_loss).backward()
            epoch_loss_sum += float(loss.detach().cpu())
            n_seen += len(target)
            final_batch = batch_number == len(train_loader)
            if batch_number % args.accumulate_grad_batches == 0 or final_batch:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                optimizer_steps += 1
        dev_predictions = batch_predict(model, dev_rows, device, tokenizer.pad_token_id,
                                        args.eval_batch_size, args.condition, dev_failures)
        dev_metrics, _ = evaluate_classification(dev_labels, dev_predictions, args.condition)
        record = {"epoch": epoch, "train_loss_mean_per_example": epoch_loss_sum / max(1, n_seen),
                  "train_sample_n": n_seen, "optimizer_steps_total": optimizer_steps,
                  "learning_rate_next": scheduler.get_last_lr()[0],
                  "dev_macro_f1": dev_metrics["macro_f1"], "dev_micro_f1": dev_metrics["micro_f1"],
                  "dev_accuracy": dev_metrics["accuracy"], "dev_coverage": dev_metrics["coverage"],
                  "dev_per_class": dev_metrics["per_class"],
                  "elapsed_seconds": time.perf_counter() - epoch_started}
        epoch_history.append(record)
        with (output_dir / "epoch_metrics.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        better = checkpoint_is_better(record, best)
        if better:
            best = {"macro_f1": record["dev_macro_f1"], "micro_f1": record["dev_micro_f1"],
                    "epoch": epoch}
            save_checkpoint(model, output_dir / "best_model.ckpt", epoch=epoch,
                            condition=args.condition, seed=args.seed, metrics=dev_metrics,
                            source_checkpoint_sha256=source_checkpoint_sha256)
            write_json(output_dir / "dev_best_metrics.json", dev_metrics)
            with (output_dir / "dev_best_predictions.jsonl").open("w", encoding="utf-8") as stream:
                for prediction in sorted(dev_predictions, key=lambda row: row["id"]):
                    stream.write(json.dumps(prediction, ensure_ascii=False, allow_nan=False) + "\n")
        print(json.dumps(record, ensure_ascii=False, allow_nan=False), flush=True)

    manifest.update({"finished_utc": utc_now(), "elapsed_seconds": time.perf_counter() - started,
                     "best_epoch": best["epoch"], "best_dev_macro_f1": best["macro_f1"],
                     "best_dev_micro_f1": best["micro_f1"], "optimizer_steps": optimizer_steps,
                     "best_checkpoint_path": str((output_dir / "best_model.ckpt").resolve()),
                     "best_checkpoint_sha256": file_sha256(output_dir / "best_model.ckpt"),
                     "best_checkpoint_bytes": (output_dir / "best_model.ckpt").stat().st_size,
                     "epoch_history": epoch_history})
    write_json(output_dir / "training_manifest.json", manifest)
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-inputs", type=Path, default=ROOT / "data/inputs/train.jsonl")
    parser.add_argument("--train-labels", type=Path, default=ROOT / "data/labels/train.jsonl")
    parser.add_argument("--dev-inputs", type=Path, default=ROOT / "data/inputs/dev.jsonl")
    parser.add_argument("--dev-labels", type=Path, default=ROOT / "data/labels/dev.jsonl")
    parser.add_argument("--train-retrieval", type=Path, required=True)
    parser.add_argument("--dev-retrieval", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, default=ROOT / "data/corpus.jsonl")
    parser.add_argument("--tokenizer", type=Path, default=ROOT / "models/longformer-tokenizer")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--condition", choices=tuple(CONDITION_TO_METHOD), required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=20261231)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--eval-batch-size", type=int, default=2)
    parser.add_argument("--accumulate-grad-batches", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--warmup-fraction", type=float, default=0.1)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--class-reweight", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--train-limit", type=int, default=None,
                        help="Engineering smoke test only. Never used for the final run.")
    parser.add_argument("--dev-limit", type=int, default=None,
                        help="Engineering smoke test only. Never used for the final run.")
    return parser.parse_args()


def main() -> None:
    manifest = run_training(parse_args())
    print(json.dumps({"best_epoch": manifest["best_epoch"],
                      "best_dev_macro_f1": manifest["best_dev_macro_f1"],
                      "best_checkpoint": manifest["best_checkpoint_path"]},
                     ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
