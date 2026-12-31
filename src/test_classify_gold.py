"""Tests for human-evidence diagnostic isolation, coverage and corpus ordering."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import classify
import classify_gold as diagnostic
from test_classify import FakeModel, write_jsonl
from test_model_adapter import FakeTokenizer


class GoldDiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.inputs = self.root / "inputs.jsonl"
        self.corpus = self.root / "corpus.jsonl"
        self.evidence = self.root / "labels.jsonl"
        self.checkpoint = self.root / "checkpoint.ckpt"
        self.tokenizer = self.root / "tokenizer"
        self.output = self.root / "diagnostic.jsonl"
        self.checkpoint.write_bytes(b"test checkpoint")
        self.tokenizer.mkdir()
        (self.tokenizer / "config.json").write_text("{}")
        self.input_rows = [{"id": f"id-{index}", "reference_id": f"ref-{index % 2}",
                            "query": f"claim {index}", "label": "INPUT_POISON"} for index in range(4)]
        self.corpus_rows = [{"reference_id": f"ref-{reference}", "sentences": [
            {"sentence_id": f"ref-{reference}:p1:s{index}", "text": f"sentence {index}",
             "par_id": 1, "sentence_index": index} for index in range(3)]} for reference in range(2)]
        self.evidence_rows = [{"id": f"id-{index}", "label": "CLASS_POISON", "fine_label": "FINE_POISON",
                               "evidence_sentence_ids": ([f"ref-{index % 2}:p1:s2", f"ref-{index % 2}:p1:s0"]
                                                         if index != 3 else [])} for index in range(4)]
        self.write_fixtures()

    def tearDown(self):
        self.temp.cleanup()

    def write_fixtures(self):
        write_jsonl(self.inputs, self.input_rows)
        write_jsonl(self.corpus, self.corpus_rows)
        write_jsonl(self.evidence, self.evidence_rows)

    def args(self, *extra):
        return diagnostic.parse_args(["--inputs", str(self.inputs), "--corpus", str(self.corpus),
                                      "--evidence", str(self.evidence), "--checkpoint", str(self.checkpoint),
                                      "--tokenizer", str(self.tokenizer), "--output", str(self.output),
                                      "--device", "cpu", *extra])

    def run_fake(self, args=None, model=None):
        factory = mock.Mock(return_value=model if model is not None else FakeModel())
        metadata = diagnostic.run_gold_diagnostic(args or self.args(), model_factory=factory,
                                                  tokenizer_factory=lambda _: FakeTokenizer())
        return metadata, classify.read_jsonl(self.output), factory

    def test_projection_ignores_all_class_fields(self):
        projected = diagnostic.load_evidence_ids(self.evidence)
        self.assertEqual(projected["id-3"], [])
        self.assertEqual(projected["id-0"], ["ref-0:p1:s2", "ref-0:p1:s0"])
        self.assertNotIn("CLASS_POISON", json.dumps(projected))
        self.assertNotIn("FINE_POISON", json.dumps(projected))

    def test_all_rows_and_both_denominators_are_retained(self):
        metadata, rows, _ = self.run_fake()
        self.assertEqual(len(rows), 4)
        self.assertEqual(metadata["status_counts"], {"ok": 3, "empty_gold_evidence": 1})
        self.assertEqual(metadata["denominators"], {"all_inputs": 4, "nonempty_human_evidence": 3,
                                                    "empty_human_evidence": 1})
        self.assertEqual({row["condition"] for row in rows}, {"GOLD_EVIDENCE_DIAGNOSTIC"})
        self.assertTrue(all(row["diagnostic_only"] and not row["class_label_input"] for row in rows))
        self.assertTrue(all(row["title"] == "" and row["precision"] == "float32" for row in rows))
        empty = next(row for row in rows if row["id"] == "id-3")
        self.assertIsNone(empty["predicted_label"])
        self.assertFalse(empty["gold_evidence_available"])

    def test_evidence_is_sorted_in_original_corpus_order(self):
        _, rows, _ = self.run_fake()
        self.assertEqual(next(row for row in rows if row["id"] == "id-0")["selected_sentence_ids"],
                         ["ref-0:p1:s0", "ref-0:p1:s2"])

    def test_class_label_edits_do_not_change_inference_signature(self):
        first, original, _ = self.run_fake()
        for row in self.evidence_rows:
            row["label"] = "CHANGED_CLASS_POISON"
            row["fine_label"] = "CHANGED_FINE_POISON"
        self.write_fixtures()
        second, resumed, factory = self.run_fake()
        self.assertEqual(first["experiment_signature"], second["experiment_signature"])
        self.assertEqual(original, resumed)
        self.assertEqual(factory.call_count, 0)

    def test_model_failures_keep_all_nonempty_rows(self):
        metadata, rows, _ = self.run_fake(model=FakeModel(fail=True))
        self.assertEqual(len(rows), 4)
        self.assertEqual(metadata["status_counts"], {"inference_error": 3, "empty_gold_evidence": 1})
        self.assertTrue(all(row["predicted_label"] is None for row in rows))

    def test_overflow_is_explicit_without_truncation(self):
        metadata, rows, _ = self.run_fake(self.args("--max-length", "5"))
        self.assertEqual(metadata["status_counts"], {"input_too_long": 3, "empty_gold_evidence": 1})
        self.assertTrue(all(not row["truncated"] for row in rows))
        self.assertTrue(all(row["sequence_length"] > 5 for row in rows if row["gold_evidence_available"]))

    def test_reference_boundary_error_remains_a_failure_row(self):
        self.evidence_rows[0]["evidence_sentence_ids"] = ["ref-1:p1:s0"]
        self.write_fixtures()
        _, rows, _ = self.run_fake()
        affected = next(row for row in rows if row["id"] == "id-0")
        self.assertEqual(affected["status"], "preprocessing_error")
        self.assertIsNone(affected["predicted_label"])
        self.assertTrue(affected["gold_evidence_available"])

    def test_evidence_changes_prevent_resume(self):
        self.run_fake()
        self.evidence_rows[0]["evidence_sentence_ids"] = ["ref-0:p1:s1"]
        self.write_fixtures()
        with self.assertRaisesRegex(ValueError, "Cannot resume"):
            self.run_fake()

    def test_missing_annotation_ids_are_rejected(self):
        self.evidence_rows.pop()
        self.write_fixtures()
        with self.assertRaisesRegex(ValueError, "cover exactly"):
            self.run_fake()

    def test_duplicate_evidence_sentence_ids_are_rejected(self):
        self.evidence_rows[0]["evidence_sentence_ids"] = ["ref-0:p1:s0", "ref-0:p1:s0"]
        self.write_fixtures()
        with self.assertRaisesRegex(ValueError, "Repeated evidence"):
            diagnostic.load_evidence_ids(self.evidence)

    def test_modulo_shards_preserve_one_common_experiment(self):
        first, first_rows, _ = self.run_fake(self.args("--shard-index", "0", "--shard-count", "2"))
        self.output = self.root / "diagnostic-shard1.jsonl"
        second, second_rows, _ = self.run_fake(self.args("--shard-index", "1", "--shard-count", "2"))
        self.assertEqual(first["experiment_signature"], second["experiment_signature"])
        self.assertNotEqual(first["run_signature"], second["run_signature"])
        self.assertEqual({row["id"] for row in first_rows}, {"id-0", "id-2"})
        self.assertEqual({row["id"] for row in second_rows}, {"id-1", "id-3"})
        self.assertEqual(first["denominators"]["all_inputs"], 4)
        self.assertEqual(second["denominators"]["nonempty_human_evidence"], 3)

    def test_no_resume_protects_existing_results(self):
        self.run_fake()
        with self.assertRaises(FileExistsError):
            self.run_fake(self.args("--no-resume"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
