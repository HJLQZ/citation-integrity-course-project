"""Author-aligned Lucene BM25 sentence retrieval and MonoT5 reranking.

The model-facing input and reference corpus must contain no gold labels or
annotated evidence. Retrieval output is sufficient for all prespecified k.
Anserini's SimpleSearcher is the class used by Pyserini's LuceneSearcher.
"""
from __future__ import annotations

import argparse
import base64
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import time
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = "castorini/monot5-base-med-msmarco"
MODEL_REVISION = "7a4324f2785ab5f1dea00e7a39d6f81f3e2d273f"
PROMPT = "Query: {query} Document: {document} Relevant:"
FORBIDDEN_KEYS = {
    "label", "labels", "gold", "gold_label", "gold_labels", "gold_evidence",
    "evidence", "evidence_segments", "prediction", "predictions", "GT", "Predict",
    "historical_prediction", "evidence_sentence_ids",
}

JAVA_BRIDGE = r'''import io.anserini.search.SimpleSearcher;
import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.util.Base64;

public class CitationLuceneBridge {
  private static String dec(String x) {
    return new String(Base64.getDecoder().decode(x), StandardCharsets.UTF_8);
  }
  private static String enc(String x) {
    return Base64.getEncoder().encodeToString(x.getBytes(StandardCharsets.UTF_8));
  }
  public static void main(String[] args) throws Exception {
    int k = Integer.parseInt(args[1]);
    float k1 = Float.parseFloat(args[2]);
    float b = Float.parseFloat(args[3]);
    try (SimpleSearcher searcher = new SimpleSearcher(args[0]);
         BufferedReader reader = new BufferedReader(new InputStreamReader(System.in, StandardCharsets.UTF_8))) {
      searcher.set_bm25(k1, b);
      String line;
      while ((line = reader.readLine()) != null) {
        String[] parts = line.split("\\t", -1);
        if (parts.length != 2) throw new IllegalArgumentException("Expected two base64 columns");
        String id = parts[0];
        long started = System.nanoTime();
        try {
          SimpleSearcher.Result[] hits = searcher.search(dec(parts[1]), k);
          for (SimpleSearcher.Result hit : hits) {
            System.out.println("CI_RESULT\t" + id + "\t" + enc(hit.docid) + "\t" + Float.toString(hit.score));
          }
          System.out.println("CI_DONE\t" + id + "\t" + (System.nanoTime() - started));
        } catch (Exception error) {
          System.out.println("CI_ERROR\t" + id + "\t" + enc(error.toString()));
        }
      }
    }
  }
}
'''


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":")).encode("utf-8")).hexdigest()


def ensure_no_gold(value: Any, location: str = "input") -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            if key in FORBIDDEN_KEYS or key.lower().startswith("gold_"):
                raise ValueError(f"Gold/prediction field {key!r} is prohibited in {location}")
            ensure_no_gold(child, f"{location}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            ensure_no_gold(child, f"{location}[{index}]")


def validate_inputs(inputs: list[dict], corpus_rows: list[dict]) -> dict[str, list[dict]]:
    ensure_no_gold(inputs)
    ensure_no_gold(corpus_rows, "corpus")
    ids = [str(row["id"]) for row in inputs]
    if len(ids) != len(set(ids)):
        raise ValueError("Input IDs are not unique")
    corpus = {}
    for row in corpus_rows:
        reference = str(row["reference_id"])
        if reference in corpus:
            raise ValueError(f"Duplicate reference {reference}")
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", reference):
            raise ValueError(f"Unsafe reference ID {reference!r}")
        sentences = row["sentences"]
        if not sentences:
            raise ValueError(f"No sentences for reference {reference}")
        sentence_ids = [str(x["sentence_id"]) for x in sentences]
        if len(sentence_ids) != len(set(sentence_ids)):
            raise ValueError(f"Duplicate sentence IDs in {reference}")
        if any(not isinstance(x["text"], str) for x in sentences):
            raise ValueError(f"Non-text sentence in {reference}")
        corpus[reference] = sentences
    for row in inputs:
        if str(row["reference_id"]) not in corpus:
            raise ValueError(f"Missing corpus for {row['id']}")
        if not isinstance(row["query"], str) or not row["query"].strip():
            raise ValueError(f"Empty query for {row['id']}")
    return corpus


def b64encode(text: str) -> str:
    return base64.b64encode(text.encode("utf-8")).decode("ascii")


def b64decode(text: str) -> str:
    return base64.b64decode(text).decode("utf-8")


class LuceneBM25:
    """Use the same Java indexer/searcher classes called by official Pyserini."""

    def __init__(self, jar: Path, work_dir: Path, java: str = "java", javac: str = "javac",
                 k1: float = 0.9, b: float = 0.4):
        self.jar = jar.resolve()
        if not self.jar.is_file():
            raise FileNotFoundError(self.jar)
        self.jar_hash = sha256(self.jar)
        self.work_dir = work_dir.resolve()
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.java, self.javac, self.k1, self.b = java, javac, k1, b
        self.java_version = subprocess.run([java, "-version"], capture_output=True,
                                          text=True, check=True).stderr.strip()
        self.classes_dir = self.work_dir / "java_classes"
        self._compile_bridge()
        self.index_seconds = 0.0

    def _compile_bridge(self) -> None:
        source_dir = self.work_dir / "java_source"
        source_dir.mkdir(exist_ok=True)
        self.classes_dir.mkdir(exist_ok=True)
        source = source_dir / "CitationLuceneBridge.java"
        class_file = self.classes_dir / "CitationLuceneBridge.class"
        marker = self.classes_dir / "compile_manifest.json"
        signature = canonical_hash({"source": JAVA_BRIDGE, "jar_sha256": self.jar_hash})
        if marker.exists() and class_file.exists() and json.loads(marker.read_text())["signature"] == signature:
            return
        source.write_text(JAVA_BRIDGE, encoding="utf-8")
        command = [self.javac, "-encoding", "UTF-8", "--release", "11", "-cp", str(self.jar),
                   "-d", str(self.classes_dir), str(source)]
        result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8")
        if result.returncode:
            raise RuntimeError(f"javac failed\n{result.stdout}\n{result.stderr}")
        write_json(marker, {"signature": signature, "command": command})

    def index(self, reference_id: str, sentences: list[dict]) -> Path:
        signature = canonical_hash({"sentences": sentences, "jar": self.jar_hash,
                                    "indexer": "JsonCollection/DefaultLuceneDocumentGenerator",
                                    "storePositions": True, "storeDocvectors": True, "storeRaw": True})
        index_dir = self.work_dir / "indexes" / f"{reference_id}-{signature[:16]}"
        marker = index_dir / "course_index_manifest.json"
        if marker.is_file():
            if json.loads(marker.read_text(encoding="utf-8"))["signature"] != signature:
                raise RuntimeError("Index manifest mismatch")
            return index_dir
        source_dir = self.work_dir / "lucene_documents" / f"{reference_id}-{signature[:16]}"
        source_dir.mkdir(parents=True, exist_ok=True)
        docs = source_dir / "documents.json"
        # Official notebook uses sent_0, sent_1, ... . Preserve these strings,
        # since Anserini breaks exactly tied scores by lexicographic doc ID.
        with docs.open("w", encoding="utf-8") as stream:
            for i, sentence in enumerate(sentences):
                stream.write(json.dumps({"id": f"sent_{i}", "contents": sentence["text"]},
                                        ensure_ascii=False) + "\n")
        # A failed build is retained for diagnosis. A fresh path avoids changing
        # any pre-existing incomplete index or user file.
        if index_dir.exists():
            index_dir = index_dir.with_name(index_dir.name + f"-retry-{time.time_ns()}")
            marker = index_dir / "course_index_manifest.json"
        index_dir.parent.mkdir(parents=True, exist_ok=True)
        command = [self.java, "-Xmx2g", "-cp", str(self.jar), "io.anserini.index.IndexCollection",
                   "-collection", "JsonCollection", "-input", str(source_dir), "-index", str(index_dir),
                   "-generator", "DefaultLuceneDocumentGenerator", "-threads", "1",
                   "-storePositions", "-storeDocvectors", "-storeRaw"]
        started = time.perf_counter()
        result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8")
        elapsed = time.perf_counter() - started
        self.index_seconds += elapsed
        log = self.work_dir / "index_logs" / f"{reference_id}.log"
        log.parent.mkdir(exist_ok=True)
        log.write_text(result.stdout + "\n" + result.stderr, encoding="utf-8")
        if result.returncode:
            raise RuntimeError(f"Anserini indexing failed for {reference_id}. See {log}")
        write_json(marker, {"signature": signature, "command": command,
                            "seconds": elapsed, "sentence_count": len(sentences)})
        return index_dir

    def search(self, index_dir: Path, rows: list[dict], sentences: list[dict], k: int) -> dict[str, dict]:
        command = [self.java, "-Xmx2g", "-cp", str(self.jar) + os.pathsep + str(self.classes_dir),
                   "CitationLuceneBridge", str(index_dir), str(k), str(self.k1), str(self.b)]
        payload = "".join(b64encode(str(row["id"])) + "\t" + b64encode(row["query"]) + "\n" for row in rows)
        result = subprocess.run(command, input=payload, capture_output=True, text=True, encoding="utf-8")
        if result.returncode:
            raise RuntimeError(f"Anserini search failed\n{result.stderr}\n{result.stdout}")
        outputs = {str(row["id"]): {"candidates": [], "status": "missing_java_response"} for row in rows}
        for line in result.stdout.splitlines():
            fields = line.split("\t")
            if fields[0] not in {"CI_RESULT", "CI_DONE", "CI_ERROR"}:
                continue
            sample_id = b64decode(fields[1])
            if sample_id not in outputs:
                raise RuntimeError(f"Unexpected Java response ID {sample_id}")
            current = outputs[sample_id]
            if fields[0] == "CI_RESULT":
                local_id = b64decode(fields[2])
                flat_index = int(local_id.removeprefix("sent_"))
                sentence = sentences[flat_index]
                current["candidates"].append({**sentence, "lucene_doc_id": local_id,
                    "bm25_rank": len(current["candidates"]) + 1, "bm25_score": float(fields[3])})
            elif fields[0] == "CI_DONE":
                current["bm25_search_seconds"] = int(fields[2]) / 1e9
                current["status"] = "ok" if current["candidates"] else "no_bm25_hits"
            else:
                current["status"] = "retrieval_error"
                current["error"] = b64decode(fields[2])
        return outputs


class MonoT5Reranker:
    """Match pygaggle's slow tokenizer, prompt and two-token log-softmax."""

    def __init__(self, model_path: str, device: str = "auto", batch_size: int = 8,
                 revision: str | None = None, max_length: int = 512):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        self.torch = torch
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        self.batch_size, self.max_length = batch_size, max_length
        options = {"revision": revision} if revision and not Path(model_path).exists() else {}
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False, **options)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_path, **options).to(self.device).eval()
        vocabulary = self.tokenizer.get_vocab()
        self.false_id, self.true_id = vocabulary["▁false"], vocabulary["▁true"]
        if self.false_id == self.true_id:
            raise RuntimeError("MonoT5 label-token IDs are identical")
        self.decoder_start_id = self.model.config.decoder_start_token_id
        self.model_dtype = str(next(self.model.parameters()).dtype)

    def score(self, query: str, candidates: list[dict]) -> tuple[list[dict], float]:
        torch = self.torch
        scored = [dict(x) for x in candidates]
        self.synchronize()
        started = time.perf_counter()
        with torch.inference_mode():
            for offset in range(0, len(scored), self.batch_size):
                chunk = scored[offset:offset + self.batch_size]
                strings = [PROMPT.format(query=query, document=x["text"]) for x in chunk]
                inputs = self.tokenizer.batch_encode_plus(strings, return_attention_mask=True,
                    padding="longest", truncation=True, return_tensors="pt", max_length=self.max_length)
                inputs = {key: tensor.to(self.device) for key, tensor in inputs.items()}
                decoder_ids = torch.full((len(chunk), 1), self.decoder_start_id,
                                         dtype=torch.long, device=self.device)
                # With one generated step, this is algebraically the same
                # encoder+prepare_inputs_for_generation path as greedy_decode.
                logits = self.model(**inputs, decoder_input_ids=decoder_ids, use_cache=True).logits[:, -1, :]
                scores = torch.log_softmax(logits[:, [self.false_id, self.true_id]], dim=1)[:, 1]
                for candidate, score in zip(chunk, scores.detach().cpu().tolist()):
                    candidate["monot5_score"] = float(score)
        self.synchronize()
        elapsed = time.perf_counter() - started
        # Python's sort is stable, as in pygaggle.Reranker.rerank. Initial
        # candidate order is the official BM25 order, including its tie rule.
        scored.sort(key=lambda row: row["monot5_score"], reverse=True)
        for rank, candidate in enumerate(scored, 1):
            candidate["monot5_rank"] = rank
        return scored, elapsed

    def synchronize(self) -> None:
        if self.device.startswith("cuda"):
            self.torch.cuda.synchronize(self.device)


def load_completed(output: Path, signature: str) -> dict[str, dict]:
    if not output.exists():
        return {}
    completed = {}
    content = output.read_bytes()
    lines = content.splitlines(keepends=True)
    valid_bytes = 0
    for line_number, raw_line in enumerate(lines, 1):
        try:
            row = json.loads(raw_line.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            if line_number == len(lines) and not raw_line.endswith(b"\n"):
                # Preserve the complete interrupted artifact before removing
                # only its uncommitted tail. All committed records are kept.
                backup = output.with_name(output.name + f".interrupted-{time.time_ns()}")
                backup.write_bytes(content)
                output.write_bytes(content[:valid_bytes])
                break
            raise RuntimeError(f"Invalid resume output at line {line_number}. Preserve it and use a new output path.") from error
        if row.get("run_signature") != signature:
            raise RuntimeError("Resume configuration/input signature mismatch")
        if str(row["id"]) in completed:
            raise RuntimeError("Duplicate ID in resume output")
        completed[str(row["id"])] = row
        valid_bytes += len(raw_line)
        if line_number == len(lines) and not raw_line.endswith(b"\n"):
            with output.open("ab") as stream:
                stream.write(b"\n")
    return completed


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--anserini-jar", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--model-revision", default=MODEL_REVISION)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--candidates", type=int, default=60)
    parser.add_argument("--k1", type=float, default=0.9)
    parser.add_argument("--b", type=float, default=0.4)
    parser.add_argument("--java", default="java")
    parser.add_argument("--javac", default="javac")
    parser.add_argument("--bm25-only", action="store_true")
    parser.add_argument("--limit", type=int, default=None, help="Engineering smoke test only. Recorded in manifest.")
    parser.add_argument("--seed", type=int, default=20261231)
    return parser.parse_args()


def main() -> None:
    args = get_args()
    started = time.perf_counter()
    all_inputs, corpus_rows = read_jsonl(args.inputs), read_jsonl(args.corpus)
    inputs = all_inputs[:args.limit] if args.limit is not None else all_inputs
    corpus = validate_inputs(inputs, corpus_rows)
    lucene = LuceneBM25(args.anserini_jar, args.work_dir, args.java, args.javac, args.k1, args.b)
    model_files = {}
    model_path = Path(args.model)
    if model_path.is_dir():
        for name in ["config.json", "pytorch_model.bin", "model.safetensors", "spiece.model",
                     "tokenizer_config.json", "special_tokens_map.json"]:
            file = model_path / name
            if file.exists():
                model_files[name] = sha256(file)
    configuration = {
        "inputs_sha256": sha256(args.inputs), "corpus_sha256": sha256(args.corpus),
        "input_count": len(inputs), "full_input_count": len(all_inputs), "limit": args.limit,
        "anserini_jar_sha256": lucene.jar_hash, "java_version": lucene.java_version,
        "bm25_k1": args.k1, "bm25_b": args.b, "candidate_count": args.candidates,
        "indexer": "io.anserini.index.IndexCollection", "searcher": "io.anserini.search.SimpleSearcher",
        "local_index_ids": "sent_{flat_sentence_index}",
        "model": args.model if not model_path.is_dir() else "local_author_monot5",
        "model_revision": args.model_revision, "model_file_sha256": model_files,
        "prompt": PROMPT, "tokenizer_use_fast": False, "max_length": 512,
        "score": "log_softmax([logit_false,logit_true])[true]", "precision": "float32_no_amp",
        "batch_size": args.batch_size, "device": args.device, "bm25_only": args.bm25_only,
        "seed": args.seed, "script_sha256": sha256(Path(__file__)),
    }
    signature = canonical_hash(configuration)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output.with_suffix(".manifest.json")
    completed = load_completed(args.output, signature)
    expected_ids = {str(x["id"]) for x in inputs}
    if set(completed) - expected_ids:
        raise RuntimeError("Resume output contains IDs absent from requested input")
    manifest = {"run_signature": signature, "configuration": configuration,
                "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "python": sys.version, "platform": platform.platform(), "resume_count": len(completed)}
    write_json(manifest_path, manifest)
    grouped = defaultdict(list)
    for row in inputs:
        if str(row["id"]) not in completed:
            grouped[str(row["reference_id"])].append(row)
    reranker = None
    if not args.bm25_only and grouped:
        import torch
        import transformers
        torch.manual_seed(args.seed)
        torch.set_float32_matmul_precision("highest")
        load_started = time.perf_counter()
        reranker = MonoT5Reranker(args.model, args.device, args.batch_size, args.model_revision)
        manifest.update({"torch": torch.__version__, "transformers": transformers.__version__,
                         "resolved_device": reranker.device, "model_dtype": reranker.model_dtype,
                         "model_load_seconds": time.perf_counter() - load_started,
                         "false_token_id": reranker.false_id, "true_token_id": reranker.true_id})
        if reranker.device.startswith("cuda"):
            manifest["gpu"] = torch.cuda.get_device_name(reranker.device)
            torch.cuda.reset_peak_memory_stats(reranker.device)
        write_json(manifest_path, manifest)
    status_counts = defaultdict(int)
    with args.output.open("a", encoding="utf-8", buffering=1) as stream:
        for reference, rows in grouped.items():
            print(f"Retrieving {reference}: {len(rows)} queries", flush=True)
            try:
                index_dir = lucene.index(reference, corpus[reference])
                retrieval = lucene.search(index_dir, rows, corpus[reference], args.candidates)
            except Exception as error:
                retrieval = {str(row["id"]): {"status": "retrieval_error", "error": repr(error),
                                              "candidates": []} for row in rows}
            for row in rows:
                result = retrieval[str(row["id"])]
                candidates = result.pop("candidates")
                stage_status = result["status"]
                record = {"id": str(row["id"]), "reference_id": reference,
                          "query": row["query"], "run_signature": signature,
                          "status": result.pop("status"), "bm25": candidates,
                          "bm25_status": stage_status,
                          "monot5_status": "not_run" if args.bm25_only else "no_candidates",
                          "bm25_monot5": [], "timing": {
                              "bm25_search_seconds": result.pop("bm25_search_seconds", None)}, **result}
                if reranker is not None and candidates:
                    try:
                        reranked, elapsed = reranker.score(row["query"], candidates)
                        record["bm25_monot5"] = reranked
                        record["monot5_status"] = "ok"
                        record["timing"]["monot5_seconds"] = elapsed
                    except Exception as error:
                        record["status"] = "reranker_error"
                        record["monot5_status"] = "reranker_error"
                        record["error"] = repr(error)
                        if reranker.device.startswith("cuda"):
                            reranker.torch.cuda.empty_cache()
                status_counts[record["status"]] += 1
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                stream.flush()
                print(f"{len(completed) + sum(status_counts.values())}/{len(inputs)} {record['id']} "
                      f"status={record['status']} candidates={len(candidates)}", flush=True)
    manifest.update({"finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                     "elapsed_seconds_this_invocation": time.perf_counter() - started,
                     "index_build_seconds_this_invocation": lucene.index_seconds,
                     "new_status_counts": dict(status_counts), "completed_count": len(read_jsonl(args.output))})
    if reranker is not None and reranker.device.startswith("cuda"):
        manifest["cuda_peak_allocated_bytes"] = reranker.torch.cuda.max_memory_allocated(reranker.device)
        manifest["cuda_peak_reserved_bytes"] = reranker.torch.cuda.max_memory_reserved(reranker.device)
    try:
        import resource
        manifest["process_maxrss_raw"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        manifest["process_maxrss_unit"] = "KiB on Linux, bytes on macOS"
    except ImportError:
        pass
    write_json(manifest_path, manifest)
    if manifest["completed_count"] != len(inputs):
        raise RuntimeError("Output coverage count mismatch")
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
