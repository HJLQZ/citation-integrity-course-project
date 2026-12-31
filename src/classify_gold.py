"""Run the separately reported human-evidence diagnostic without class-label input."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any

import torch

from classify import (atomic_json, canonical_hash, checkpoint_fingerprint, configure_determinism,
                      infer_batch, load_corpus, load_inputs, process_memory, read_jsonl,
                      recover_existing, runtime_metadata, sha256_file, source_hashes, utc_now)
from model_adapter import (LABELS, ROOT, CitationIntegrityModel, InputTooLongError,
                           load_tokenizer, tokenize_input)


CONDITION = "GOLD_EVIDENCE_DIAGNOSTIC"


def load_evidence_ids(path: Path) -> dict[str, list[str]]:
    """Project annotations onto identity and sentence IDs, ignoring all class fields."""
    result = {}
    for raw in read_jsonl(path):
        identifier, evidence = raw["id"], raw["evidence_sentence_ids"]
        if not isinstance(identifier, str) or not identifier or identifier in result:
            raise ValueError("Annotation IDs must be unique nonempty strings")
        if not isinstance(evidence, list) or not all(isinstance(item, str) and item for item in evidence):
            raise ValueError(f"Invalid evidence_sentence_ids for {identifier}")
        if len(evidence) != len(set(evidence)):
            raise ValueError(f"Repeated evidence sentence IDs for {identifier}")
        result[identifier] = list(evidence)
    return result


def signatures(args, runtime, evidence):
    tokenizer_files = {path.name: sha256_file(path) for path in sorted(args.tokenizer.iterdir())
                       if path.is_file() and path.suffix in {".json", ".txt", ".model"}
                       and path.name != "source_metadata.json"}
    settings = {"schema_version": 1, "condition": CONDITION, "diagnostic_only": True,
                "evidence_order": "published_corpus_sentence_order", "title": "",
                "precision": "float32", "amp": False, "tf32": False,
                "seed": args.seed, "deterministic_algorithms": True, "max_length": args.max_length,
                "overflow_policy": "record_failure_without_truncation", "batch_size": args.batch_size,
                "class_label_input": False, "label_order": list(LABELS)}
    assets = {name: {"sha256": sha256_file(path), "bytes": path.stat().st_size}
              for name, path in (("inputs", args.inputs), ("corpus", args.corpus))}
    assets["checkpoint"] = checkpoint_fingerprint(args.checkpoint)
    assets["evidence_id_projection"] = {"sha256": canonical_hash(evidence), "count": len(evidence)}
    sources = {**source_hashes(), str(Path(__file__).relative_to(ROOT)).replace("\\", "/"): sha256_file(Path(__file__))}
    components = {"settings": settings, "assets": assets, "tokenizer_files": tokenizer_files,
                  "source_hashes": sources,
                  "software": {key: runtime[key] for key in ("python", "torch", "transformers", "cuda_runtime")}}
    experiment = canonical_hash(components)
    shard = {"index": args.shard_index, "count": args.shard_count}
    return {**components, "shard": shard}, experiment, canonical_hash({"experiment_signature": experiment, "shard": shard})


def prepare_gold_job(row, evidence_ids, corpus, sentence_order, tokenizer, run_signature,
                     experiment_signature, max_length):
    result = {"id": row["id"], "reference_id": row["reference_id"], "condition": CONDITION,
              "run_signature": run_signature, "experiment_signature": experiment_signature,
              "diagnostic_only": True, "evidence_source": "human_annotated",
              "gold_evidence_available": bool(evidence_ids), "class_label_input": False,
              "status": "pending", "predicted_label": None, "predicted_label_index": None,
              "label_probs": None, "label_logits": None, "label_order": list(LABELS),
              "query_sha256": hashlib.sha256(row["query"].encode("utf-8")).hexdigest(),
              "selected_sentence_ids": [], "requested_k": None, "selected_evidence_count": 0,
              "sequence_length": None, "truncated": False, "overflow": False, "title": "",
              "precision": "float32", "amp": False, "elapsed_seconds": 0.0, "preprocessing_seconds": 0.0,
              "inference_batch_seconds": None, "inference_amortized_seconds": None,
              "inference_retry_overhead_seconds": 0.0, "inference_batch_size": None, "batch_retry_depth": 0,
              "cost": {"gpu_peak_allocated_bytes": None, "gpu_peak_reserved_bytes": None, **process_memory()}}
    started = time.perf_counter()
    try:
        if not evidence_ids:
            result["status"] = "empty_gold_evidence"
            return {"result": result, "tokens": None}
        selected = sorted(evidence_ids, key=sentence_order.__getitem__)
        result.update(selected_sentence_ids=selected, selected_evidence_count=len(selected))
        sentences = []
        for identifier in selected:
            sentence = corpus[identifier]
            if sentence["reference_id"] != row["reference_id"]:
                raise ValueError("Human evidence belongs to a different cited reference")
            sentences.append(sentence["text"])
        tokens = tokenize_input(tokenizer, row["query"], sentences, title="", max_length=max_length)
        result["sequence_length"] = tokens["sequence_length"]
        return {"result": result, "tokens": tokens}
    except InputTooLongError as error:
        result.update(status="input_too_long", overflow=True, sequence_length=error.sequence_length,
                      error=str(error), error_type=type(error).__name__)
        return {"result": result, "tokens": None}
    except Exception as error:
        result.update(status="preprocessing_error", error=str(error)[:1000], error_type=type(error).__name__)
        return {"result": result, "tokens": None}
    finally:
        result["preprocessing_seconds"] = time.perf_counter() - started
        result["elapsed_seconds"] = result["preprocessing_seconds"]


def run_gold_diagnostic(args, *, model_factory=None, tokenizer_factory=None):
    if args.batch_size < 1 or args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count:
        raise ValueError("Invalid batch size or shard index/count")
    if not 1 <= args.max_length <= 4096:
        raise ValueError("max_length must be within 1..4096")
    configure_determinism(args.seed)
    runtime = runtime_metadata(args.device)
    all_inputs = load_inputs(args.inputs)
    evidence = load_evidence_ids(args.evidence)
    if set(evidence) != {row["id"] for row in all_inputs}:
        raise ValueError("Evidence-ID annotations must cover exactly the input IDs")
    corpus = load_corpus(args.corpus)
    sentence_order = {identifier: index for index, identifier in enumerate(corpus)}
    inputs = [row for index, row in enumerate(all_inputs) if index % args.shard_count == args.shard_index]
    components, experiment_signature, run_signature = signatures(args, runtime, evidence)
    expected = {(row["id"], CONDITION) for row in inputs}
    nonempty = sum(bool(evidence[row["id"]]) for row in all_inputs)
    shard_nonempty = sum(bool(evidence[row["id"]]) for row in inputs)
    metadata_path = args.output.with_name(args.output.name + ".meta.json")
    metadata = {"schema_version": 1, "created_utc": utc_now(), "status": "running", "condition": CONDITION,
                "diagnostic_only": True, "run_signature": run_signature, "experiment_signature": experiment_signature,
                "signature_components": components, "expected_prediction_count": len(expected),
                "denominators": {"all_inputs": len(all_inputs), "nonempty_human_evidence": nonempty,
                                 "empty_human_evidence": len(all_inputs) - nonempty},
                "shard_denominators": {"all_inputs": len(inputs), "nonempty_human_evidence": shard_nonempty,
                                       "empty_human_evidence": len(inputs) - shard_nonempty},
                "reporting_rule": "Report separately from the six retrieval conditions. Provide all-input and nonempty-human-evidence denominators. This diagnostic is not an upper bound.",
                "elapsed_seconds_definition": "Preprocessing plus amortized terminal forward and failed-batch retry time. Excludes hashing, model loading, successful collation and retrieval.",
                "runs": []}
    if args.output.exists():
        if not args.resume:
            raise FileExistsError("Output exists. Use a new path or resume identical settings.")
        if not metadata_path.exists():
            raise ValueError("Cannot resume without binding metadata")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("run_signature") != run_signature:
            raise ValueError("Cannot resume after evidence, code, assets, settings, shard, or software changed")
    existing, recovered = recover_existing(args.output, expected, run_signature)
    completed = {(row["id"], row["condition"]) for row in existing}
    counts = Counter(row["status"] for row in existing)
    run = {"started_utc": utc_now(), "runtime": runtime, "previous_prediction_count": len(existing),
           "recovered_partial_bytes": recovered}
    metadata["runs"].append(run)
    metadata.update(status="running", completed_prediction_count=len(completed), status_counts=dict(counts))
    atomic_json(metadata_path, metadata)
    if completed == expected:
        run.update(finished_utc=utc_now(), new_prediction_count=0)
        metadata.update(status="completed", completed_utc=utc_now())
        atomic_json(metadata_path, metadata)
        return metadata
    try:
        started = time.perf_counter()
        tokenizer = (tokenizer_factory or load_tokenizer)(args.tokenizer)
        model = (model_factory or CitationIntegrityModel.from_checkpoint)(args.checkpoint, args.tokenizer, device=args.device)
        run["tokenizer_validation"] = model.validate_tokenizer(tokenizer)
        if any(parameter.is_floating_point() and parameter.dtype != torch.float32 for parameter in model.parameters()):
            raise ValueError("Human-evidence diagnostic requires float32 model parameters")
        run.update(model_load_seconds=time.perf_counter() - started, model_load_report=model.load_report)
    except Exception as error:
        run.update(fatal_error=str(error)[:1000], fatal_error_type=type(error).__name__)
        metadata.update(status="model_load_failed", updated_utc=utc_now())
        atomic_json(metadata_path, metadata)
        raise
    new_count = 0

    def write_rows(stream, rows):
        nonlocal new_count
        for result in rows:
            stream.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
            counts[result["status"]] += 1
            completed.add((result["id"], result["condition"]))
            new_count += 1
        stream.flush()
        os.fsync(stream.fileno())
        metadata.update(completed_prediction_count=len(completed), status_counts=dict(counts), updated_utc=utc_now())
        atomic_json(metadata_path, metadata)
        if len(completed) % 60 == 0 or completed == expected:
            print(f"Human-evidence diagnostic {len(completed)}/{len(expected)}, statuses {dict(counts)}", flush=True)

    try:
        batch = []
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("a", encoding="utf-8", newline="\n") as stream:
            for row in inputs:
                if (row["id"], CONDITION) in completed:
                    continue
                job = prepare_gold_job(row, evidence[row["id"]], corpus, sentence_order, tokenizer,
                                       run_signature, experiment_signature, args.max_length)
                if job["tokens"] is None:
                    write_rows(stream, [job["result"]])
                    continue
                batch.append(job)
                if len(batch) >= args.batch_size:
                    write_rows(stream, infer_batch(model, batch, tokenizer, args.device))
                    batch = []
            if batch:
                write_rows(stream, infer_batch(model, batch, tokenizer, args.device))
        if completed != expected:
            raise RuntimeError("Diagnostic coverage differs from expected IDs")
        run.update(finished_utc=utc_now(), new_prediction_count=new_count)
        metadata.update(status="completed", completed_utc=utc_now(), status_counts=dict(counts))
        atomic_json(metadata_path, metadata)
        return metadata
    except BaseException as error:
        run.update(interrupted_utc=utc_now(), new_prediction_count=new_count,
                   interruption_type=type(error).__name__, interruption=str(error)[:1000])
        metadata.update(status="interrupted", updated_utc=utc_now())
        atomic_json(metadata_path, metadata)
        raise


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=20261231)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args(argv)


def main():
    metadata = run_gold_diagnostic(parse_args())
    print(json.dumps({key: metadata[key] for key in ("status", "condition", "denominators", "status_counts")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
