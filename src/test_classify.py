"""Tests for classification coverage, safe input selection and resumability."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import torch

import classify
from test_model_adapter import FakeTokenizer


class FakeModel(torch.nn.Module):
    def __init__(self, *, fail=False):
        super().__init__()
        self.fail = fail
        self.calls = 0
        self.load_report = {"missing_keys": [], "unexpected_keys": [], "test_double": True}

    def validate_tokenizer(self, tokenizer):
        return {"test_double": True}

    def predict_batch(self, tensors):
        self.calls += 1
        if self.fail:
            raise RuntimeError("controlled model failure")
        assert set(tensors) == {"input_ids", "attention_mask", "global_attention_mask"}
        return [{"predicted_label": "ACCURATE", "predicted_label_index": 2,
                 "label_probs": [0.2, 0.3, 0.5], "label_logits": [-0.3, 0.1, 0.5]}
                for _ in tensors["input_ids"]]


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


class ClassificationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.inputs_path = self.root / "inputs.jsonl"
        self.corpus_path = self.root / "corpus.jsonl"
        self.retrieval_path = self.root / "retrieval.jsonl"
        self.checkpoint_path = self.root / "checkpoint.ckpt"
        self.tokenizer_path = self.root / "tokenizer"
        self.output_path = self.root / "predictions.jsonl"
        self.tokenizer_path.mkdir()
        (self.tokenizer_path / "config.json").write_text('{"model_type":"test"}', encoding="utf-8")
        self.checkpoint_path.write_bytes(b"unit test checkpoint bytes")
        self.input_rows = [{"id": f"id-{index}", "reference_id": f"ref-{index % 2}",
                            "query": f"claim {index}", "gold_label": "MUST_NOT_REACH_MODEL"}
                           for index in range(3)]
        self.corpus_rows = [{"reference_id": f"ref-{reference}", "sentences": [
            {"sentence_id": f"ref-{reference}:p1:s{sentence}", "text": f"evidence {sentence}",
             "par_id": 1, "sentence_index": sentence} for sentence in range(25)]}
                            for reference in range(2)]
        self.retrieval_rows = []
        for row in self.input_rows:
            sentences = next(reference["sentences"] for reference in self.corpus_rows
                             if reference["reference_id"] == row["reference_id"])
            self.retrieval_rows.append({"id": row["id"], "reference_id": row["reference_id"],
                                        "query": row["query"], "status": "ok", "bm25_status": "ok", "monot5_status": "ok",
                                        "bm25": [dict(sentence) for sentence in sentences],
                                        "bm25_monot5": [dict(sentence) for sentence in reversed(sentences)]})
        self.write_fixtures()

    def tearDown(self):
        self.temp.cleanup()

    def write_fixtures(self):
        write_jsonl(self.inputs_path, self.input_rows)
        write_jsonl(self.corpus_path, self.corpus_rows)
        write_jsonl(self.retrieval_path, self.retrieval_rows)

    def args(self, *extra):
        return classify.parse_args([
            "--inputs", str(self.inputs_path), "--corpus", str(self.corpus_path),
            "--retrieval", str(self.retrieval_path), "--checkpoint", str(self.checkpoint_path),
            "--tokenizer", str(self.tokenizer_path), "--output", str(self.output_path),
            "--device", "cpu", *extra])

    def run_fake(self, args=None, model=None):
        model = model if model is not None else FakeModel()
        factory = mock.Mock(return_value=model)
        result = classify.run_classification(args or self.args(), model_factory=factory,
                                             tokenizer_factory=lambda _: FakeTokenizer())
        return result, model, factory

    def test_input_loader_whitelists_model_fields(self):
        rows = classify.load_inputs(self.inputs_path)
        self.assertTrue(all(set(row) == {"id", "reference_id", "query"} for row in rows))
        self.assertNotIn("gold_label", rows[0])

    def test_full_six_condition_coverage_and_fixed_evidence_order(self):
        metadata, model, factory = self.run_fake()
        rows = classify.read_jsonl(self.output_path)
        self.assertEqual(metadata["status"], "completed")
        self.assertEqual(len(rows), 18)
        self.assertEqual({row["condition"] for row in rows}, set(classify.CONDITIONS))
        self.assertTrue(all(row["status"] == "ok" for row in rows))
        self.assertEqual(factory.call_count, 1)
        selected = next(row for row in rows if row["id"] == "id-0" and row["condition"] == "BM25+MonoT5@5")
        self.assertEqual(selected["selected_sentence_ids"], [f"ref-0:p1:s{index}" for index in range(24, 19, -1)])
        self.assertEqual(selected["selected_evidence_count"], 5)
        self.assertFalse(selected["truncated"])
        self.assertEqual(selected["title"], "")
        self.assertEqual(selected["precision"], "float32")
        self.assertTrue(all(row["elapsed_seconds"] >= 0 for row in rows))

    def test_completed_resume_does_not_reload_model_or_duplicate(self):
        self.run_fake()
        before = self.output_path.read_bytes()
        metadata, model, factory = self.run_fake()
        self.assertEqual(factory.call_count, 0)
        self.assertEqual(self.output_path.read_bytes(), before)
        self.assertEqual(metadata["runs"][-1]["new_prediction_count"], 0)

    def test_partial_output_resumes_only_missing_pairs(self):
        self.run_fake()
        lines = self.output_path.read_bytes().splitlines(keepends=True)
        self.output_path.write_bytes(b"".join(lines[:-2]))
        metadata, model, factory = self.run_fake()
        rows = classify.read_jsonl(self.output_path)
        self.assertEqual(len(rows), 18)
        self.assertEqual(metadata["runs"][-1]["new_prediction_count"], 2)
        self.assertEqual(len({(row["id"], row["condition"]) for row in rows}), 18)

    def test_final_interrupted_json_line_is_recovered(self):
        self.run_fake()
        with self.output_path.open("ab") as stream:
            stream.write(b'{"id":')
        metadata, _, _ = self.run_fake()
        self.assertEqual(len(classify.read_jsonl(self.output_path)), 18)
        self.assertEqual(metadata["runs"][-1]["recovered_partial_bytes"], 6)

    def test_resume_refuses_changed_retrieval(self):
        self.run_fake()
        with self.retrieval_path.open("a", encoding="utf-8") as stream:
            stream.write("\n")
        with self.assertRaisesRegex(ValueError, "Cannot resume"):
            self.run_fake()

    def test_resume_refuses_changed_inference_code_signature(self):
        self.run_fake()
        with mock.patch.object(classify, "source_hashes", return_value={"changed.py": "a" * 64}):
            with self.assertRaisesRegex(ValueError, "Cannot resume"):
                self.run_fake()

    def test_no_resume_never_overwrites_existing_predictions(self):
        self.run_fake()
        before = self.output_path.read_bytes()
        with self.assertRaises(FileExistsError):
            self.run_fake(self.args("--no-resume"))
        self.assertEqual(self.output_path.read_bytes(), before)

    def test_missing_retrieval_keeps_all_failure_rows(self):
        self.retrieval_rows = []
        self.write_fixtures()
        metadata, model, _ = self.run_fake()
        rows = classify.read_jsonl(self.output_path)
        self.assertEqual(len(rows), 18)
        self.assertTrue(all(row["status"] == "missing_retrieval" and row["predicted_label"] is None for row in rows))
        self.assertEqual(metadata["status_counts"], {"missing_retrieval": 18})
        self.assertEqual(model.calls, 0)

    def test_reranker_failure_keeps_bm25_predictions(self):
        for row in self.retrieval_rows:
            row.update(status="reranker_error", monot5_status="error", bm25_monot5=[])
        self.write_fixtures()
        metadata, _, _ = self.run_fake()
        rows = classify.read_jsonl(self.output_path)
        self.assertTrue(all(row["status"] == "ok" for row in rows if row["condition"].startswith("BM25@")))
        self.assertTrue(all(row["status"] == "upstream_retrieval_failure" for row in rows if row["condition"].startswith("BM25+")))
        self.assertEqual(metadata["status_counts"]["ok"], 9)

    def test_model_failure_retains_zero_success_coverage(self):
        metadata, _, _ = self.run_fake(model=FakeModel(fail=True))
        rows = classify.read_jsonl(self.output_path)
        self.assertEqual(len(rows), 18)
        self.assertEqual(metadata["status_counts"], {"inference_error": 18})
        self.assertTrue(all(row["predicted_label"] is None for row in rows))
        self.assertTrue(all(row["inference_retry_overhead_seconds"] > 0 for row in rows))

    def test_failed_batch_retry_cost_is_included_after_success(self):
        model = FakeModel()
        original = model.predict_batch

        def singleton_only(tensors):
            if len(tensors["input_ids"]) > 1:
                raise RuntimeError("controlled large-batch failure")
            return original(tensors)

        model.predict_batch = singleton_only
        self.run_fake(model=model)
        rows = classify.read_jsonl(self.output_path)
        self.assertTrue(all(row["status"] == "ok" and row["batch_retry_depth"] == 1 for row in rows))
        self.assertTrue(all(row["inference_retry_overhead_seconds"] > 0 for row in rows))
        for row in rows:
            self.assertAlmostEqual(row["elapsed_seconds"], row["preprocessing_seconds"]
                                   + row["inference_amortized_seconds"]
                                   + row["inference_retry_overhead_seconds"])

    def test_invalid_model_outputs_are_preserved_as_failure_rows(self):
        variants = [
            {"label_probs": [0.2, float("nan"), 0.8]},
            {"label_probs": [0.0, 0.0, 0.0]},
            {"label_logits": [0.0, float("inf"), 0.0]},
            {"predicted_label_index": 0},
        ]
        for index, invalid in enumerate(variants):
            with self.subTest(invalid=invalid):
                self.output_path = self.root / f"invalid-{index}.jsonl"
                model = FakeModel()
                original = model.predict_batch

                def invalid_output(tensors):
                    rows = original(tensors)
                    return [{**row, **invalid} for row in rows]

                model.predict_batch = invalid_output
                metadata, _, _ = self.run_fake(model=model)
                rows = classify.read_jsonl(self.output_path)
                self.assertEqual(len(rows), 18)
                self.assertEqual(metadata["status_counts"], {"inference_error": 18})
                self.assertTrue(all(row["predicted_label"] is None for row in rows))

    def test_model_output_cannot_overwrite_case_identity(self):
        model = FakeModel()
        original = model.predict_batch

        def extended_output(tensors):
            return [{**row, "id": "wrong-id", "status": "wrong-status"} for row in original(tensors)]

        model.predict_batch = extended_output
        self.run_fake(model=model)
        rows = classify.read_jsonl(self.output_path)
        self.assertEqual({row["id"] for row in rows}, {row["id"] for row in self.input_rows})
        self.assertTrue(all(row["status"] == "ok" for row in rows))

    def test_global_model_load_failure_is_recorded_and_can_be_retried(self):
        with self.assertRaisesRegex(RuntimeError, "controlled load failure"):
            classify.run_classification(self.args(),
                                        model_factory=mock.Mock(side_effect=RuntimeError("controlled load failure")),
                                        tokenizer_factory=lambda _: FakeTokenizer())
        metadata_path = self.output_path.with_name(self.output_path.name + ".meta.json")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        self.assertEqual(metadata["status"], "model_load_failed")
        self.assertEqual(metadata["completed_prediction_count"], 0)
        self.assertFalse(self.output_path.exists())
        metadata, _, _ = self.run_fake()
        self.assertEqual(metadata["status_counts"], {"ok": 18})

    def test_stable_modulo_shards_cover_each_input_once(self):
        first, _, _ = self.run_fake(self.args("--shard-index", "0", "--shard-count", "2"))
        rows_a = classify.read_jsonl(self.output_path)
        self.output_path = self.root / "predictions-shard1.jsonl"
        second, _, _ = self.run_fake(self.args("--shard-index", "1", "--shard-count", "2"))
        rows_b = classify.read_jsonl(self.output_path)
        self.assertEqual({row["id"] for row in rows_a}, {"id-0", "id-2"})
        self.assertEqual({row["id"] for row in rows_b}, {"id-1"})
        self.assertEqual(len(rows_a) + len(rows_b), 18)
        self.assertEqual(first["experiment_signature"], second["experiment_signature"])
        self.assertNotEqual(first["run_signature"], second["run_signature"])

    def test_reference_boundary_violation_is_failure(self):
        self.retrieval_rows[0]["bm25"][0] = self.corpus_rows[1]["sentences"][0]
        self.write_fixtures()
        _, _, _ = self.run_fake()
        rows = classify.read_jsonl(self.output_path)
        affected = [row for row in rows if row["id"] == "id-0" and row["condition"].startswith("BM25@")]
        self.assertTrue(all(row["status"] == "preprocessing_error" for row in affected))
        self.assertTrue(all(row["predicted_label"] is None for row in affected))

    def test_overflow_is_not_silently_truncated(self):
        corpus = classify.load_corpus(self.corpus_path)
        row = classify.load_inputs(self.inputs_path)[0]
        job = classify.prepare_job(row, "BM25@5", self.retrieval_rows[0], corpus,
                                   FakeTokenizer(), "run", "experiment", 5)
        self.assertEqual(job["result"]["status"], "input_too_long")
        self.assertGreater(job["result"]["sequence_length"], 5)
        self.assertTrue(job["result"]["overflow"])
        self.assertFalse(job["result"]["truncated"])
        self.assertIsNone(job["tokens"])

    def test_checkpoint_hash_cache_is_shared_and_invalidated_by_stat(self):
        with mock.patch.object(classify, "sha256_file", wraps=classify.sha256_file) as hasher:
            first = classify.checkpoint_fingerprint(self.checkpoint_path)
            second = classify.checkpoint_fingerprint(self.checkpoint_path)
            self.assertEqual(first, second)
            self.assertEqual(hasher.call_count, 1)
            self.checkpoint_path.write_bytes(b"changed checkpoint with different size")
            third = classify.checkpoint_fingerprint(self.checkpoint_path)
            self.assertNotEqual(third["sha256"], first["sha256"])
            self.assertEqual(hasher.call_count, 2)

    def test_invalid_shard_arguments_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Invalid batch"):
            self.run_fake(self.args("--shard-index", "2", "--shard-count", "2"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
