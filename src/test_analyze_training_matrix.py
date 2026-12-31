from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from analyze_training_matrix import (CONDITIONS, parse_assignments,
                                     validate_training_manifests, run)


class TrainingMatrixAnalysisTests(unittest.TestCase):
    def test_requires_exact_assignment_for_every_condition(self):
        with self.assertRaisesRegex(ValueError, "every condition"):
            parse_assignments([f"{CONDITIONS[0]}=pred.jsonl"], "prediction")

    def test_rejects_training_manifest_that_loaded_test_files(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "training.json"
            path.write_text(json.dumps({
                "condition": CONDITIONS[0],
                "finished_utc": "2026-12-31T00:00:00Z",
                "selection_uses_test": False,
                "test_files_loaded_by_fit_process": True,
                "best_checkpoint_sha256": "a" * 64,
            }), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "loaded Test files"):
                validate_training_manifests({CONDITIONS[0]: path})

    def test_runs_nine_paired_comparisons_and_writes_auditable_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            labels_path = root / "labels.jsonl"
            baseline_path = root / "baseline.jsonl"
            labels = [
                {"id": "a", "reference_id": "paper-a", "label": "ACCURATE",
                 "evidence_sentence_ids": []},
                {"id": "b", "reference_id": "paper-b", "label": "NOT_ACCURATE",
                 "evidence_sentence_ids": []},
                {"id": "c", "reference_id": "paper-b", "label": "IRRELEVANT",
                 "evidence_sentence_ids": []},
            ]
            labels_path.write_text("".join(json.dumps(row) + "\n" for row in labels),
                                   encoding="utf-8")
            baseline = []
            fine_paths = {}
            manifest_paths = {}
            for condition in CONDITIONS:
                baseline.extend([
                    {"id": "a", "reference_id": "paper-a", "condition": condition,
                     "status": "ok", "predicted_label": "ACCURATE"},
                    {"id": "b", "reference_id": "paper-b", "condition": condition,
                     "status": "ok", "predicted_label": "ACCURATE"},
                    {"id": "c", "reference_id": "paper-b", "condition": condition,
                     "status": "ok", "predicted_label": "IRRELEVANT"},
                ])
                fine_path = root / f"fine-{len(fine_paths)}.jsonl"
                rows = [
                    {"id": "a", "reference_id": "paper-a", "condition": condition,
                     "status": "ok", "predicted_label": "ACCURATE"},
                    {"id": "b", "reference_id": "paper-b", "condition": condition,
                     "status": "ok", "predicted_label": "NOT_ACCURATE"},
                    {"id": "c", "reference_id": "paper-b", "condition": condition,
                     "status": "ok", "predicted_label": "IRRELEVANT"},
                ]
                fine_path.write_text("".join(json.dumps(row) + "\n" for row in rows),
                                     encoding="utf-8")
                fine_paths[condition] = fine_path
                training_path = root / f"training-{len(manifest_paths)}.json"
                training_path.write_text(json.dumps({
                    "condition": condition,
                    "finished_utc": "2026-12-31T00:00:00Z",
                    "selection_uses_test": False,
                    "test_files_loaded_by_fit_process": False,
                    "best_checkpoint_sha256": "a" * 64,
                    "best_epoch": 2,
                    "best_dev_macro_f1": 0.5,
                    "best_dev_micro_f1": 0.7,
                }), encoding="utf-8")
                manifest_paths[condition] = training_path
            baseline_path.write_text("".join(json.dumps(row) + "\n" for row in baseline),
                                     encoding="utf-8")
            output_dir = root / "analysis"

            result = run(labels_path, baseline_path, fine_paths, manifest_paths,
                         output_dir, bootstrap_replicates=20, seed=7)

            self.assertEqual(result["comparison_n"], 9)
            self.assertEqual(result["test_n"], 3)
            self.assertEqual(result["comparisons"][0]["method_b_metrics"]["macro_f1"], 1.0)
            self.assertTrue((output_dir / "training_matrix_comparisons.json").exists())
            self.assertTrue((output_dir / "training_matrix_comparisons.csv").exists())
            manifest = json.loads((output_dir / "training_matrix_comparison_manifest.json").read_text(
                encoding="utf-8"))
            self.assertEqual(len(manifest["input_files"]), 14)


if __name__ == "__main__":
    unittest.main()
