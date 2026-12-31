"""Extract a strict, framework-independent inference checkpoint from the release.

The original file is read without modification. Restricted ``weights_only``
loading is attempted first. Two historical Lightning globals can be represented
by inert references that refuse calls or instantiation. Their unused metadata
is removed or explicitly normalized before saving, so the inference file can be
loaded with weights_only=True without Lightning or compatibility references.
"""
from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import time
from typing import Any

import torch


OFFICIAL_SOURCE = "https://drive.google.com/file/d/1fnNiY_ECuOgDt561S6pmc8hzI4rnjn5Y/view"
TRAINING_KEYS = frozenset({"optimizer_states", "lr_schedulers", "callbacks", "loops",
                           "native_amp_scaling_state", "amp_scaling_state"})


class _ModelCheckpointReference:
    def __new__(cls, *args, **kwargs):
        raise RuntimeError("Historical ModelCheckpoint reference cannot be instantiated")


_ModelCheckpointReference.__name__ = "ModelCheckpoint"
_ModelCheckpointReference.__qualname__ = "ModelCheckpoint"
_ModelCheckpointReference.__module__ = "pytorch_lightning.callbacks.model_checkpoint"


def _gpu_default_reference(*args, **kwargs):
    raise RuntimeError("Historical GPU argument reference cannot be called")


_gpu_default_reference.__name__ = "_gpus_arg_default"
_gpu_default_reference.__qualname__ = "_gpus_arg_default"
_gpu_default_reference.__module__ = "pytorch_lightning.utilities.argparse"


COMPATIBILITY_GLOBALS = (_ModelCheckpointReference, _gpu_default_reference)


def global_name(value: Any) -> str:
    return f"{value.__module__}.{value.__name__}"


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


def load_released_checkpoint(path: Path, *, allow_trusted_pickle: bool = False):
    attempts = []
    safe_sets = [(argparse.Namespace,), (argparse.Namespace, *COMPATIBILITY_GLOBALS)]
    for allowed in safe_sets:
        attempt = {"weights_only": True, "mmap": True,
                   "safe_globals": [global_name(value) for value in allowed]}
        try:
            with torch.serialization.safe_globals(list(allowed)):
                value = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
            attempt["status"] = "ok"
            attempts.append(attempt)
            return value, {"weights_only": True, "trusted_pickle_fallback": False, "attempts": attempts}
        except Exception as error:
            attempt.update(status="failed", error_type=type(error).__name__, error=str(error))
            attempts.append(attempt)
    if not allow_trusted_pickle:
        raise RuntimeError("Restricted checkpoint loading failed. No unrestricted pickle fallback was authorized. "
                           + attempts[-1]["error"])
    attempt = {"weights_only": False, "mmap": True, "safe_globals": [],
               "trust_boundary": "Only the explicitly trusted author-linked official checkpoint is authorized."}
    value = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    attempt["status"] = "ok"
    attempts.append(attempt)
    return value, {"weights_only": False, "trusted_pickle_fallback": True, "attempts": attempts}


def normalize_metadata(value: Any, path: str, transformations: list[dict[str, str]]) -> Any:
    if value is _ModelCheckpointReference or value is _gpu_default_reference:
        name = global_name(value)
        transformations.append({"path": path, "operation": "inactive_python_global_to_name", "global": name})
        return {"__inactive_training_python_global__": name}
    if isinstance(value, argparse.Namespace):
        transformations.append({"path": path, "operation": "argparse_namespace_to_dict"})
        return {key: normalize_metadata(item, f"{path}.{key}", transformations)
                for key, item in vars(value).items()}
    if isinstance(value, Mapping):
        result = {}
        for key, item in value.items():
            if not isinstance(key, (str, int, float, bool, type(None))):
                raise TypeError(f"Unsupported metadata mapping key at {path}: {type(key).__name__}")
            result[key] = normalize_metadata(item, f"{path}.{key}", transformations)
        return result
    if isinstance(value, tuple):
        return tuple(normalize_metadata(item, f"{path}[{index}]", transformations)
                     for index, item in enumerate(value))
    if isinstance(value, list):
        return [normalize_metadata(item, f"{path}[{index}]", transformations)
                for index, item in enumerate(value)]
    if value is None or isinstance(value, (str, int, float, bool, torch.Tensor)):
        return value
    raise TypeError(f"Unsupported metadata value at {path}: {type(value).__name__}")


def make_inference_checkpoint(checkpoint: Mapping[str, Any]):
    if not isinstance(checkpoint, Mapping) or not isinstance(checkpoint.get("state_dict"), Mapping):
        raise ValueError("Expected a checkpoint mapping containing state_dict")
    if not checkpoint["state_dict"] or not all(isinstance(value, torch.Tensor)
                                              for value in checkpoint["state_dict"].values()):
        raise ValueError("state_dict must be a nonempty mapping of tensors")
    transformations = []
    thin = {key: (value if key == "state_dict" else normalize_metadata(value, str(key), transformations))
            for key, value in checkpoint.items() if key not in TRAINING_KEYS}
    return thin, transformations


def metadata_equal(left: Any, right: Any) -> bool:
    if isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor):
        return left.dtype == right.dtype and left.shape == right.shape and torch.equal(left, right)
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return list(left) == list(right) and all(metadata_equal(left[key], right[key]) for key in left)
    if type(left) is not type(right):
        return False
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(metadata_equal(a, b) for a, b in zip(left, right))
    return left == right


def verify_checkpoint(source: Mapping[str, Any], expected: Mapping[str, Any], saved: Mapping[str, Any]):
    original = source["state_dict"]
    restored = saved.get("state_dict", {})
    missing = sorted(set(original) - set(restored))
    unexpected = sorted(set(restored) - set(original))
    records = []
    for key, tensor in original.items():
        other = restored.get(key)
        equal = (isinstance(other, torch.Tensor) and tensor.dtype == other.dtype
                 and tensor.shape == other.shape and torch.equal(tensor, other))
        records.append({"name": key, "shape": list(tensor.shape), "dtype": str(tensor.dtype),
                        "numel": tensor.numel(), "bytes": tensor.numel() * tensor.element_size(),
                        "torch_equal": bool(equal)})
    metadata_ok = metadata_equal({key: value for key, value in expected.items() if key != "state_dict"},
                                 {key: value for key, value in saved.items() if key != "state_dict"})
    result = {"missing_keys": missing, "unexpected_keys": unexpected, "tensor_count": len(records),
              "all_tensors_torch_equal": not missing and not unexpected and all(row["torch_equal"] for row in records),
              "total_numel": sum(row["numel"] for row in records),
              "total_tensor_bytes": sum(row["bytes"] for row in records),
              "dtype_counts": dict(Counter(row["dtype"] for row in records)),
              "normalized_metadata_equal": metadata_ok, "tensors": records}
    result["status"] = "verified" if result["all_tensors_torch_equal"] and metadata_ok else "failed"
    return result


def extract_checkpoint(input_path: Path, output_path: Path, report_path: Path, *,
                       overwrite: bool = False, allow_trusted_pickle: bool = False):
    input_path, output_path, report_path = input_path.resolve(), output_path.resolve(), report_path.resolve()
    if input_path == output_path or report_path in (input_path, output_path):
        raise ValueError("Input, output, and report paths must be distinct")
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"Inference checkpoint already exists: {output_path}")
    before = input_path.stat()
    started = time.perf_counter()
    print("Hashing original checkpoint", flush=True)
    original_hash = sha256_file(input_path)
    print("Restricted loading of original checkpoint", flush=True)
    source, loading = load_released_checkpoint(input_path, allow_trusted_pickle=allow_trusted_pickle)
    thin, transformations = make_inference_checkpoint(source)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(output_path.name + f".tmp.{os.getpid()}")
    try:
        print("Saving inference checkpoint without training state", flush=True)
        with temporary.open("wb") as stream:
            torch.save(thin, stream)
            stream.flush()
            os.fsync(stream.fileno())
        print("Reloading thin checkpoint with weights_only=True and comparing every tensor", flush=True)
        restored = torch.load(temporary, map_location="cpu", mmap=True, weights_only=True)
        verification = verify_checkpoint(source, thin, restored)
        if verification["status"] != "verified":
            raise ValueError("Extracted checkpoint failed exact tensor or metadata verification")
        after = input_path.stat()
        if (after.st_size, after.st_mtime_ns) != (before.st_size, before.st_mtime_ns):
            raise RuntimeError("Original checkpoint changed during extraction")
        # Release the Windows mmap before atomically renaming the saved file.
        del restored
        import gc
        gc.collect()
        print("Hashing verified inference checkpoint", flush=True)
        output_hash = sha256_file(temporary)
        output_bytes = temporary.stat().st_size
        temporary.replace(output_path)
        report = {"status": "verified", "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  "official_source": OFFICIAL_SOURCE,
                  "original": {"path": str(input_path), "bytes": before.st_size, "sha256": original_hash,
                               "modified": False, "top_level_keys": list(source)},
                  "inference": {"path": str(output_path), "bytes": output_bytes, "sha256": output_hash,
                                "top_level_keys": list(thin), "weights_only_reload": True,
                                "lightning_required": False},
                  "removed_top_level_keys": [key for key in source if key not in thin],
                  "metadata_transformations": transformations, "loading": loading,
                  "verification": verification,
                  "saved_fraction_of_original": output_bytes / before.st_size,
                  "elapsed_seconds": time.perf_counter() - started,
                  "software": {"python": platform.python_version(), "torch": torch.__version__}}
        atomic_json(report_path, report)
        return report
    finally:
        if temporary.exists():
            temporary.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--allow-trusted-pickle", action="store_true",
                        help="Explicitly permit unrestricted pickle only for the trusted official release")
    args = parser.parse_args()
    report = extract_checkpoint(args.input, args.output, args.report, overwrite=args.overwrite,
                                allow_trusted_pickle=args.allow_trusted_pickle)
    print(json.dumps({"status": report["status"], "original": report["original"],
                      "inference": report["inference"], "tensor_count": report["verification"]["tensor_count"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
