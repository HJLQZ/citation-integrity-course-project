"""Run six prespecified Citation-Integrity classification conditions without gold input.

Every source ID and condition receives a result, including preprocessing and
inference failures.  JSONL output can be resumed only when all experiment assets,
settings, software versions and inference code retain the same signature.
"""
from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import socket
import sys
import time
from typing import Any

import torch
import transformers

from model_adapter import (LABELS, ROOT, UPSTREAM, CitationIntegrityModel,
                           InputTooLongError, collate_inputs, load_tokenizer, tokenize_input)

try:
    import psutil
except ImportError:
    psutil = None


CONDITIONS = ("BM25@5", "BM25@10", "BM25@20", "BM25+MonoT5@5", "BM25+MonoT5@10", "BM25+MonoT5@20")
SCHEMA_VERSION = 1


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def canonical_hash(value: Any) -> str:
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def checkpoint_fingerprint(path: Path, *, wait_seconds: float = 3600) -> dict[str, Any]:
    """Hash a checkpoint once, sharing a size/mtime-validated cache across shards."""
    path = path.resolve()
    stat = path.stat()
    cache = path.with_name(path.name + ".sha256.json")
    lock = path.with_name(path.name + ".sha256.lock")
    cache_key = {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}

    def cached():
        try:
            value = json.loads(cache.read_text(encoding="utf-8"))
            if (value.get("bytes") == cache_key["bytes"] and value.get("mtime_ns") == cache_key["mtime_ns"]
                    and re.fullmatch(r"[0-9a-f]{64}", value.get("sha256", ""))):
                return {"bytes": value["bytes"], "sha256": value["sha256"]}
        except (FileNotFoundError, ValueError, OSError):
            pass
        return None

    deadline = time.monotonic() + wait_seconds
    while True:
        value = cached()
        if value is not None:
            return value
        try:
            descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            if time.monotonic() > deadline:
                raise TimeoutError(f"Timed out waiting for checkpoint hash lock {lock}")
            time.sleep(0.25)
            continue
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                json.dump({"pid": os.getpid(), "host": socket.gethostname(), "created_utc": utc_now()}, stream)
            value = cached()
            if value is None:
                print(f"Hashing checkpoint once: {path.name}", flush=True)
                digest = sha256_file(path)
                after = path.stat()
                if after.st_size != stat.st_size or after.st_mtime_ns != stat.st_mtime_ns:
                    raise RuntimeError("Checkpoint changed while its hash was being computed")
                atomic_json(cache, {**cache_key, "sha256": digest, "created_utc": utc_now()})
                value = {"bytes": stat.st_size, "sha256": digest}
            return value
        finally:
            lock.unlink(missing_ok=True)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    result = []
    with path.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if line.strip():
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError(f"Expected an object in {path.name}, line {line_number}")
                result.append(value)
    return result


def load_inputs(path: Path) -> list[dict[str, str]]:
    """Whitelist the three model input fields.  Other audit fields are ignored."""
    rows = []
    seen = set()
    for raw in read_jsonl(path):
        row = {name: raw[name] for name in ("id", "reference_id", "query")}
        if not all(isinstance(value, str) and value for value in row.values()):
            raise ValueError("Input id, reference_id and query must be nonempty strings")
        if row["id"] in seen:
            raise ValueError(f"Duplicate input ID {row['id']}")
        seen.add(row["id"])
        rows.append(row)
    return rows


def load_corpus(path: Path) -> dict[str, dict[str, Any]]:
    sentences = {}
    references = set()
    for reference in read_jsonl(path):
        reference_id = reference["reference_id"]
        if reference_id in references:
            raise ValueError(f"Duplicate corpus reference {reference_id}")
        references.add(reference_id)
        for sentence in reference["sentences"]:
            sentence_id = sentence["sentence_id"]
            if sentence_id in sentences:
                raise ValueError(f"Duplicate corpus sentence ID {sentence_id}")
            if not isinstance(sentence["text"], str):
                raise ValueError(f"Invalid sentence text {sentence_id}")
            sentences[sentence_id] = {"reference_id": reference_id, "text": sentence["text"],
                                      "par_id": sentence.get("par_id"),
                                      "sentence_index": sentence.get("sentence_index")}
    return sentences


def load_retrieval(path: Path) -> dict[str, dict[str, Any]]:
    rows = {}
    for row in read_jsonl(path):
        if row["id"] in rows:
            raise ValueError(f"Duplicate retrieval ID {row['id']}")
        rows[row["id"]] = row
    return rows


def runtime_metadata(device: str) -> dict[str, Any]:
    cuda = torch.device(device).type == "cuda"
    return {"python": platform.python_version(), "platform": platform.platform(),
            "torch": torch.__version__, "transformers": transformers.__version__,
            "cuda_runtime": torch.version.cuda, "device": device,
            "gpu_name": torch.cuda.get_device_name(device) if cuda and torch.cuda.is_available() else None,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "pid": os.getpid(), "hostname": socket.gethostname()}


def configure_determinism(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def process_memory() -> dict[str, Any]:
    current = None
    peak = None
    if psutil is not None:
        info = psutil.Process().memory_info()
        current = int(info.rss)
        peak = int(info.peak_wset) if hasattr(info, "peak_wset") else None
    if peak is None:
        try:
            import resource
            peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            if sys.platform != "darwin":
                peak *= 1024
        except (ImportError, AttributeError):
            pass
    return {"process_rss_bytes": current, "process_peak_rss_bytes": peak}


def gpu_memory(device: str) -> dict[str, Any]:
    if torch.device(device).type != "cuda":
        return {"gpu_peak_allocated_bytes": None, "gpu_peak_reserved_bytes": None}
    return {"gpu_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
            "gpu_peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device))}


def source_hashes() -> dict[str, str]:
    paths = [Path(__file__).resolve(), Path(__file__).with_name("model_adapter.py"),
             UPSTREAM / "allennlp_feedforward.py"]
    return {str(path.relative_to(ROOT)).replace("\\", "/"): sha256_file(path) for path in paths}


def build_signatures(args, runtime: Mapping[str, Any]) -> tuple[dict[str, Any], str, str]:
    tokenizer_files = {path.name: sha256_file(path) for path in sorted(args.tokenizer.iterdir())
                       if path.is_file() and path.suffix in {".json", ".txt", ".model"}
                       and path.name != "source_metadata.json"}
    settings = {"schema_version": SCHEMA_VERSION, "seed": args.seed, "precision": "float32",
                "amp": False, "title": "", "max_length": args.max_length,
                "overflow_policy": "record_failure_without_truncation", "conditions": list(args.conditions),
                "batch_size": args.batch_size, "deterministic_algorithms": True,
                "tf32": False, "label_order": list(LABELS)}
    assets = {name: {"sha256": sha256_file(path), "bytes": path.stat().st_size}
              for name, path in [("inputs", args.inputs), ("corpus", args.corpus), ("retrieval", args.retrieval)]}
    assets["checkpoint"] = checkpoint_fingerprint(args.checkpoint)
    components = {"settings": settings, "assets": assets, "tokenizer_files": tokenizer_files,
                  "source_hashes": source_hashes(),
                  "software": {key: runtime[key] for key in ("python", "torch", "transformers", "cuda_runtime")}}
    experiment = canonical_hash(components)
    shard = {"index": args.shard_index, "count": args.shard_count}
    run = canonical_hash({"experiment_signature": experiment, "shard": shard})
    return {**components, "shard": shard}, experiment, run


def recover_existing(path: Path, expected: set[tuple[str, str]], run_signature: str) -> tuple[list[dict], int]:
    """Recover only an interrupted final JSON line.  Other corruption is rejected."""
    if not path.exists():
        return [], 0
    rows = []
    seen = set()
    offset = 0
    recovered_bytes = 0
    raw = path.read_bytes()
    lines = raw.splitlines(keepends=True)
    for index, line in enumerate(lines):
        try:
            row = json.loads(line)
        except (ValueError, UnicodeDecodeError):
            if index != len(lines) - 1 or line.endswith((b"\n", b"\r")):
                raise ValueError(f"Malformed existing output before final interrupted line at byte {offset}")
            recovered_bytes = len(raw) - offset
            with path.open("r+b") as stream:
                stream.truncate(offset)
            break
        key = (row.get("id"), row.get("condition"))
        if key not in expected or key in seen:
            raise ValueError(f"Unexpected or duplicate existing result key {key}")
        if row.get("run_signature") != run_signature:
            raise ValueError("Existing result row has a different experiment signature")
        seen.add(key)
        rows.append(row)
        offset += len(line)
    if lines and recovered_bytes == 0 and not raw.endswith(b"\n"):
        with path.open("ab") as stream:
            stream.write(b"\n")
    return rows, recovered_bytes


def base_result(row: Mapping[str, str], condition: str, run_signature: str,
                experiment_signature: str) -> dict[str, Any]:
    return {"id": row["id"], "reference_id": row["reference_id"], "condition": condition,
            "run_signature": run_signature, "experiment_signature": experiment_signature,
            "status": "pending", "predicted_label": None, "predicted_label_index": None,
            "label_probs": None, "label_logits": None, "label_order": list(LABELS),
            "query_sha256": hashlib.sha256(row["query"].encode("utf-8")).hexdigest(),
            "selected_sentence_ids": [], "requested_k": int(condition.rsplit("@", 1)[1]),
            "selected_evidence_count": 0, "sequence_length": None,
            "truncated": False, "overflow": False, "title": "", "precision": "float32", "amp": False,
            "elapsed_seconds": 0.0, "preprocessing_seconds": 0.0,
            "inference_batch_seconds": None, "inference_amortized_seconds": None,
            "inference_retry_overhead_seconds": 0.0,
            "inference_batch_size": None, "batch_retry_depth": 0,
            "cost": {"gpu_peak_allocated_bytes": None, "gpu_peak_reserved_bytes": None,
                     **process_memory()}}


def prepare_job(row: Mapping[str, str], condition: str, retrieval: Mapping[str, Any] | None,
                corpus: Mapping[str, Any], tokenizer, run_signature: str,
                experiment_signature: str, max_length: int) -> dict[str, Any]:
    result = base_result(row, condition, run_signature, experiment_signature)
    started = time.perf_counter()
    try:
        if retrieval is None:
            result["status"] = "missing_retrieval"
            return {"result": result, "tokens": None}
        if retrieval.get("reference_id") != row["reference_id"]:
            raise ValueError("Retrieval reference_id differs from model input")
        if "query" in retrieval and retrieval["query"] != row["query"]:
            raise ValueError("Retrieval query differs from model input")
        method = "bm25_monot5" if condition.startswith("BM25+") else "bm25"
        ranked = retrieval.get(method, [])
        if not ranked:
            stage_status = retrieval.get("monot5_status" if method == "bm25_monot5" else "bm25_status")
            result["status"] = "upstream_retrieval_failure"
            result["upstream_status"] = stage_status or retrieval.get("status", "empty_ranking")
            result["error"] = str(retrieval.get("error", "No evidence candidates were available"))[:1000]
            return {"result": result, "tokens": None}
        selected = ranked[:result["requested_k"]]
        sentence_ids = [entry["sentence_id"] for entry in selected]
        if len(sentence_ids) != len(set(sentence_ids)):
            raise ValueError("Repeated sentence IDs in selected evidence")
        sentences = []
        for candidate in selected:
            sentence = corpus[candidate["sentence_id"]]
            if sentence["reference_id"] != row["reference_id"]:
                raise ValueError("Retrieved evidence belongs to a different cited reference")
            if "text" in candidate and candidate["text"] != sentence["text"]:
                raise ValueError("Retrieval text differs from the bound corpus sentence")
            sentences.append(sentence["text"])
        result["selected_sentence_ids"] = sentence_ids
        result["selected_evidence_count"] = len(sentences)
        result["upstream_status"] = retrieval.get("status")
        encoded = tokenize_input(tokenizer, row["query"], sentences, title="", max_length=max_length)
        result["sequence_length"] = encoded["sequence_length"]
        return {"result": result, "tokens": encoded}
    except InputTooLongError as error:
        result.update(status="input_too_long", overflow=True, sequence_length=error.sequence_length,
                      error=str(error), error_type=type(error).__name__)
        return {"result": result, "tokens": None}
    except Exception as error:
        result.update(status="preprocessing_error", error=str(error)[:1000], error_type=type(error).__name__)
        return {"result": result, "tokens": None}
    finally:
        elapsed = time.perf_counter() - started
        result["preprocessing_seconds"] = elapsed
        result["elapsed_seconds"] = elapsed


def infer_batch(model, jobs: list[dict[str, Any]], tokenizer, device: str,
                *, retry_depth: int = 0) -> list[dict[str, Any]]:
    cuda = torch.device(device).type == "cuda"
    started = time.perf_counter()
    try:
        tensors = collate_inputs([job["tokens"] for job in jobs], pad_token_id=tokenizer.pad_token_id, device=device)
        if cuda:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        predictions = model.predict_batch(tensors)
        if cuda:
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - started
        if len(predictions) != len(jobs):
            raise ValueError("Model returned a different number of predictions than batch inputs")
        checked_predictions = []
        for prediction in predictions:
            if not isinstance(prediction, Mapping) or prediction.get("predicted_label") not in LABELS:
                raise ValueError("Model returned an unknown label")
            index = prediction.get("predicted_label_index")
            if type(index) is not int or not 0 <= index < len(LABELS) or LABELS[index] != prediction["predicted_label"]:
                raise ValueError("Model returned an inconsistent label index")
            probabilities = prediction.get("label_probs")
            logits = prediction.get("label_logits")
            if (not isinstance(probabilities, (list, tuple)) or len(probabilities) != len(LABELS)
                    or not all(type(value) in (float, int) and math.isfinite(value) and 0 <= value <= 1
                               for value in probabilities)
                    or not math.isclose(sum(probabilities), 1.0, rel_tol=1e-5, abs_tol=1e-5)):
                raise ValueError("Model returned invalid class probabilities")
            if (not isinstance(logits, (list, tuple)) or len(logits) != len(LABELS)
                    or not all(type(value) in (float, int) and math.isfinite(value) for value in logits)):
                raise ValueError("Model returned invalid class logits")
            checked_predictions.append({key: prediction[key] for key in
                                        ("predicted_label", "predicted_label_index", "label_probs", "label_logits")})
        cost = {**gpu_memory(device), **process_memory()}
        output = []
        for job, prediction in zip(jobs, checked_predictions):
            result = job["result"]
            result.update(prediction)
            result.update(status="ok", inference_batch_seconds=elapsed,
                          inference_amortized_seconds=elapsed / len(jobs),
                          inference_batch_size=len(jobs), batch_retry_depth=retry_depth, cost=cost,
                          elapsed_seconds=result["preprocessing_seconds"] + elapsed / len(jobs))
            output.append(result)
        return output
    except Exception as error:
        elapsed = time.perf_counter() - started
        if len(jobs) > 1:
            failed_cost = {**gpu_memory(device), **process_memory()}
            if cuda:
                torch.cuda.empty_cache()
            middle = len(jobs) // 2
            recovered = (infer_batch(model, jobs[:middle], tokenizer, device, retry_depth=retry_depth + 1)
                         + infer_batch(model, jobs[middle:], tokenizer, device, retry_depth=retry_depth + 1))
            for result in recovered:
                result["inference_retry_overhead_seconds"] += elapsed / len(jobs)
                result["elapsed_seconds"] += elapsed / len(jobs)
                for field in ("gpu_peak_allocated_bytes", "gpu_peak_reserved_bytes", "process_peak_rss_bytes"):
                    peaks = [value for value in (result["cost"].get(field), failed_cost.get(field)) if value is not None]
                    result["cost"][field] = max(peaks) if peaks else None
            return recovered
        result = jobs[0]["result"]
        result.update(status="inference_error", predicted_label=None, predicted_label_index=None,
                      label_probs=None, label_logits=None, error=str(error)[:1000],
                      error_type=type(error).__name__, inference_batch_seconds=elapsed,
                      inference_amortized_seconds=elapsed, inference_batch_size=1,
                      batch_retry_depth=retry_depth, cost={**gpu_memory(device), **process_memory()},
                      elapsed_seconds=result["preprocessing_seconds"] + elapsed)
        return [result]


def run_classification(args, *, model_factory=None, tokenizer_factory=None) -> dict[str, Any]:
    if args.batch_size < 1 or args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count:
        raise ValueError("Invalid batch size or shard index/count")
    if args.max_length < 1 or args.max_length > 4096:
        raise ValueError("max_length must be within 1..4096")
    if not args.conditions or any(condition not in CONDITIONS for condition in args.conditions):
        raise ValueError("Unknown classification condition")
    if len(set(args.conditions)) != len(args.conditions):
        raise ValueError("Classification conditions must be unique")
    configure_determinism(args.seed)
    runtime = runtime_metadata(args.device)
    components, experiment_signature, run_signature = build_signatures(args, runtime)
    all_inputs = load_inputs(args.inputs)
    inputs = [row for index, row in enumerate(all_inputs) if index % args.shard_count == args.shard_index]
    corpus = load_corpus(args.corpus)
    retrieval = load_retrieval(args.retrieval)
    expected = {(row["id"], condition) for row in inputs for condition in args.conditions}
    metadata_path = args.output.with_name(args.output.name + ".meta.json")
    metadata = {"schema_version": SCHEMA_VERSION, "created_utc": utc_now(), "status": "running",
                "run_signature": run_signature, "experiment_signature": experiment_signature,
                "signature_components": components, "total_input_count": len(all_inputs),
                "shard_input_count": len(inputs), "expected_prediction_count": len(expected),
                "elapsed_seconds_definition": "Per-case preprocessing plus terminal batch-forward wall time divided by effective batch size, plus amortized failed-batch retry time. Excludes asset hashing, model loading, successful collation and retrieval.",
                "gpu_memory_definition": "Maximum PyTorch allocator peak over terminal and failed ancestor batches, including resident model weights. Reserved memory can include reusable cache from earlier batches.",
                "runs": []}
    if args.output.exists():
        if not args.resume:
            raise FileExistsError("Output exists. Use a new output path or resume with identical settings.")
        if not metadata_path.exists():
            raise ValueError("Cannot resume output without its binding metadata")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("run_signature") != run_signature:
            raise ValueError("Cannot resume after code, assets, settings, shard, or software versions changed")
    existing, recovered_bytes = recover_existing(args.output, expected, run_signature)
    completed = {(row["id"], row["condition"]) for row in existing}
    counts = Counter(row["status"] for row in existing)
    run = {"started_utc": utc_now(), "runtime": runtime, "recovered_partial_bytes": recovered_bytes,
           "previous_prediction_count": len(existing)}
    metadata.setdefault("runs", []).append(run)
    metadata.update(status="running", completed_prediction_count=len(completed), status_counts=dict(counts))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(metadata_path, metadata)
    if len(completed) == len(expected):
        metadata.update(status="completed", completed_utc=utc_now())
        run["finished_utc"] = utc_now()
        run["new_prediction_count"] = 0
        atomic_json(metadata_path, metadata)
        return metadata
    model_factory = model_factory or CitationIntegrityModel.from_checkpoint
    tokenizer_factory = tokenizer_factory or load_tokenizer
    load_started = time.perf_counter()
    try:
        tokenizer = tokenizer_factory(args.tokenizer)
        model = model_factory(args.checkpoint, args.tokenizer, device=args.device)
        tokenizer_report = model.validate_tokenizer(tokenizer)
        wrong_dtypes = sorted({str(parameter.dtype) for parameter in model.parameters()
                               if parameter.is_floating_point() and parameter.dtype != torch.float32})
        if wrong_dtypes:
            raise ValueError(f"Main experiment requires float32 model parameters, found {wrong_dtypes}")
        run["model_load_seconds"] = time.perf_counter() - load_started
        run["model_load_report"] = model.load_report
        run["tokenizer_validation"] = tokenizer_report
    except Exception as error:
        run.update(fatal_error=str(error)[:1000], fatal_error_type=type(error).__name__)
        metadata.update(status="model_load_failed", updated_utc=utc_now())
        atomic_json(metadata_path, metadata)
        raise
    atomic_json(metadata_path, metadata)
    new_count = 0
    batch = []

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
        if len(completed) % 60 == 0 or len(completed) == len(expected):
            print(f"Classification {len(completed)}/{len(expected)} predictions, statuses {dict(counts)}", flush=True)

    try:
        with args.output.open("a", encoding="utf-8", newline="\n") as stream:
            for row in inputs:
                for condition in args.conditions:
                    if (row["id"], condition) in completed:
                        continue
                    job = prepare_job(row, condition, retrieval.get(row["id"]), corpus, tokenizer,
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
            raise RuntimeError("Prediction coverage does not match expected ID/condition pairs")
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
    parser = argparse.ArgumentParser(description="Classify official citation inputs under six fixed retrieval conditions")
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--retrieval", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=20261231)
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS))
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args(argv)


def main() -> None:
    metadata = run_classification(parse_args())
    print(json.dumps({key: metadata[key] for key in ["status", "run_signature", "completed_prediction_count", "status_counts"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
