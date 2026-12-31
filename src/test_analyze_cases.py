"""Regression tests for deterministic, traceable test-set case selection."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import analyze_cases


class CaseAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.labels_path = self.root / "labels.jsonl"
        self.inputs_path = self.root / "inputs.jsonl"
        self.corpus_path = self.root / "corpus.jsonl"
        self.retrieval_path = self.root / "retrieval.jsonl"
        self.classification_a_path = self.root / "class_a.jsonl"
        self.classification_b_path = self.root / "class_b.jsonl"
        self.output_dir = self.root / "out"

        self.ids = [f"q{i}" for i in range(8)]
        self.inputs = [{"id": sample_id, "reference_id": "paper-1",
                        "query": f"Claim text for case {i}.", "title": "Paper"}
                       for i, sample_id in enumerate(self.ids)]
        gold_ids = [[], ["s0"], ["s0", "s1"], ["s3"], ["s2"],
                    ["s4"], ["s1"], ["s3", "s4"]]
        fine_labels = ["FINE_A", "FINE_A", "FINE_B", "FINE_B",
                       "FINE_C", "FINE_C", "FINE_A", "FINE_B"]
        three_way = ["IRRELEVANT", "ACCURATE", "NOT_ACCURATE", "ACCURATE",
                     "NOT_ACCURATE", "IRRELEVANT", "ACCURATE", "NOT_ACCURATE"]
        self.labels = [{"id": sample_id, "reference_id": "paper-1",
                        "label": three_way[i], "fine_label": fine_labels[i],
                        "evidence_sentence_ids": gold_ids[i],
                        "raw_evidence_segments": ([{"text": f"Annotated quote {i}."}]
                                                   if gold_ids[i] else []),
                        "annotation_source": "released-gold", "official_claim_id": f"claim-{i}",
                        "claim_match_status": "matched"}
                       for i, sample_id in enumerate(self.ids)]
        self.sentences = [{"sentence_id": f"s{i}", "text": f"Evidence sentence {i}.",
                           "par_id": i // 2 + 1, "sentence_index": i % 2}
                          for i in range(5)]
        self.corpus = [{"reference_id": "paper-1", "sentences": self.sentences}]
        candidate_order = ["s0", "s1", "s2", "s3", "s4"]
        bm25 = [{**next(sentence for sentence in self.sentences if sentence["sentence_id"] == sid),
                 "bm25_rank": rank, "bm25_score": 5.0 - rank}
                for rank, sid in enumerate(candidate_order, start=1)]
        reranked_order = ["s2", "s0", "s1", "s4", "s3"]
        reranked = [{**next(sentence for sentence in self.sentences if sentence["sentence_id"] == sid),
                     "monot5_rank": rank, "monot5_score": 1.0 - rank / 10}
                    for rank, sid in enumerate(reranked_order, start=1)]
        self.retrievals = []
        for sample_id in self.ids:
            empty = sample_id == "q0"
            self.retrievals.append({"id": sample_id, "reference_id": "paper-1",
                                    "status": "no_bm25_hits" if empty else "ok",
                                    "bm25": [] if empty else bm25,
                                    "bm25_monot5": [] if empty else reranked})
        self.classifications = []
        for condition_index, condition in enumerate(analyze_cases.CONDITIONS):
            for index, sample_id in enumerate(self.ids):
                failed = sample_id == "q5" and condition == analyze_cases.PRIMARY
                predicted = ("ACCURATE" if (index + condition_index) % 2 else "NOT_ACCURATE")
                self.classifications.append({
                    "id": sample_id, "reference_id": "paper-1", "condition": condition,
                    "status": "model_error" if failed else "ok",
                    "predicted_label": None if failed else predicted,
                    "label_probs": None if failed else [0.2, 0.3, 0.5],
                    "label_order": ["NOT_ACCURATE", "IRRELEVANT", "ACCURATE"],
                    "sequence_length": None if failed else 84 + index,
                    "elapsed_seconds": None if failed else 0.012345 + condition_index / 100,
                    "cost": None if failed else {"input_tokens": 84 + index},
                })
        self._write_jsonl(self.labels_path, self.labels)
        self._write_jsonl(self.inputs_path, self.inputs)
        self._write_jsonl(self.corpus_path, self.corpus)
        self._write_jsonl(self.retrieval_path, self.retrievals)
        # Two shards exercise the repeatable --classification input contract.
        midpoint = len(self.classifications) // 2
        self._write_jsonl(self.classification_a_path, self.classifications[:midpoint])
        self._write_jsonl(self.classification_b_path, self.classifications[midpoint:])

    def tearDown(self):
        self.temp.cleanup()

    @staticmethod
    def _write_jsonl(path: Path, rows: list[dict]):
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                        encoding="utf-8")

    def test_selection_is_deterministic_and_covers_all_observed_fine_labels(self):
        first = analyze_cases.select_cases(self.labels, self.inputs, self.retrievals,
                                           self.classifications, min_cases=3, max_cases=6)
        second = analyze_cases.select_cases(self.labels, self.inputs, self.retrievals,
                                            self.classifications, min_cases=3, max_cases=6)
        first_rows, first_record = first
        second_rows, second_record = second
        self.assertEqual([row["id"] for row in first_rows], [row["id"] for row in second_rows])
        self.assertEqual(first_record["selection_order"], second_record["selection_order"])
        self.assertGreaterEqual(len(first_rows), 3)
        selected_fine_labels = {row["source"]["fine_label"] for row in first_rows}
        self.assertEqual(selected_fine_labels, {"FINE_A", "FINE_B", "FINE_C"})
        self.assertEqual(first_record["covered_target_features"], second_record["covered_target_features"])

    def test_selection_rejects_duplicate_ids_and_incomplete_conditions(self):
        with self.assertRaisesRegex(ValueError, "Duplicate label ID"):
            analyze_cases.select_cases(self.labels + [self.labels[0]], self.inputs,
                                       self.retrievals, self.classifications)
        missing = [row for row in self.classifications
                   if not (row["id"] == "q0" and row["condition"] == analyze_cases.PRIMARY)]
        with self.assertRaisesRegex(ValueError, "incomplete"):
            analyze_cases.select_cases(self.labels, self.inputs, self.retrievals, missing)

    def test_run_writes_complete_case_and_ranking_trace_artifacts(self):
        result = analyze_cases.run(self.labels_path, self.inputs_path, self.corpus_path,
                                   self.retrieval_path,
                                   [self.classification_a_path, self.classification_b_path],
                                   self.output_dir, min_cases=8, max_cases=8)
        self.assertEqual(len(result["case_ids"]), 8)
        expected_files = {"case_selection.json", "case_examples.json", "case_examples.csv",
                          "case_ranking_traces.csv", "case_analysis.md",
                          "case_analysis_manifest.json"}
        self.assertEqual({path.name for path in self.output_dir.iterdir()}, expected_files)

        cases = json.loads((self.output_dir / "case_examples.json").read_text(encoding="utf-8"))
        q1 = next(row for row in cases if row["id"] == "q1")
        self.assertEqual(q1["gold_evidence_sentences"], [{
            "sentence_id": "s0", "locator": "p1:s0",
            "text": "Evidence sentence 0.", "found_in_corpus": True,
        }])
        self.assertEqual(set(q1["condition_predictions"]), set(analyze_cases.CONDITIONS))
        self.assertTrue(all("status" in row and "prediction" in row
                            for row in q1["condition_predictions"].values()))
        q0 = next(row for row in cases if row["id"] == "q0")
        self.assertEqual(q0["gold_evidence_sentences"], [])
        self.assertIsNone(q0["gold_rank_bm25"])

        traces = (self.output_dir / "case_ranking_traces.csv").read_text(encoding="utf-8-sig")
        self.assertIn("locator", traces)
        self.assertIn("p1:s0", traces)
        self.assertIn("Evidence sentence 0.", traces)
        markdown = (self.output_dir / "case_analysis.md").read_text(encoding="utf-8")
        self.assertIn("0.0123", markdown)
        self.assertIn("p1:s0", markdown)
        self.assertIn("Evidence sentence 0.", markdown)
        self.assertIn("该实例没有可映射的发布金标准证据句", markdown)


if __name__ == "__main__":
    unittest.main()
