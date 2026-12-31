"""Tests for label-free retrieval artifact validation."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import audit_retrieval
import retrieve


class ArtifactAuditTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.directory = Path(self.temporary.name)
        self.inputs = self.directory / "inputs.jsonl"
        self.corpus = self.directory / "corpus.jsonl"
        self.output = self.directory / "output.jsonl"
        self.manifest = self.directory / "output.manifest.json"
        self.input_rows = [{"id": "q1", "reference_id": "ref1", "query": "Some claim."}]
        self.sentences = [{"sentence_id": f"s{i}", "text": f"Sentence {i}.",
                           "par_id": "p1", "sentence_index": i} for i in range(2)]
        self.write_lines(self.inputs, self.input_rows)
        self.write_lines(self.corpus, [{"reference_id": "ref1", "sentences": self.sentences}])
        self.config = {"inputs_sha256": retrieve.sha256(self.inputs),
                       "corpus_sha256": retrieve.sha256(self.corpus), "input_count": 1,
                       "full_input_count": 1, "limit": None, "candidate_count": 60,
                       "bm25_only": False}
        signature = retrieve.canonical_hash(self.config)
        bm25 = [{**sentence, "lucene_doc_id": f"sent_{i}", "bm25_rank": i + 1,
                 "bm25_score": 2.0 - i} for i, sentence in enumerate(self.sentences)]
        reranked = [{**candidate, "monot5_rank": i + 1, "monot5_score": -0.1 - i}
                    for i, candidate in enumerate(bm25)]
        self.row = {**self.input_rows[0], "run_signature": signature,
                    "status": "ok", "bm25_status": "ok", "monot5_status": "ok",
                    "bm25": bm25, "bm25_monot5": reranked,
                    "timing": {"bm25_search_seconds": 0.01, "monot5_seconds": 0.2}}
        self.save()

    def tearDown(self):
        self.temporary.cleanup()

    @staticmethod
    def write_lines(path, rows):
        path.write_text("".join(json.dumps(x) + "\n" for x in rows), encoding="utf-8")

    def save(self):
        self.write_lines(self.output, [self.row])
        retrieve.write_json(self.manifest, {"configuration": self.config,
                            "run_signature": retrieve.canonical_hash(self.config), "completed_count": 1})

    def check(self):
        return audit_retrieval.audit(self.inputs, self.corpus, self.output, self.manifest)

    def test_valid_artifact(self):
        report = self.check()
        self.assertTrue(report["audit_passed"])
        self.assertEqual(report["candidate_counts"]["sum"], 2)
        self.assertEqual(report["expected_count"], 1)

    def test_detects_query_and_corpus_changes(self):
        self.row["query"] = "A changed query."
        self.row["bm25"][0]["text"] = "A changed candidate."
        self.save()
        report = self.check()
        self.assertFalse(report["audit_passed"])
        self.assertTrue(any("Query mismatch" in x for x in report["errors"]))
        self.assertTrue(any("Corpus text mismatch" in x for x in report["errors"]))

    def test_detects_reranking_order_and_score(self):
        self.row["bm25_monot5"][1]["monot5_score"] = 0.2
        self.save()
        self.assertTrue(any("not descending" in x for x in self.check()["errors"]))
        self.row["bm25_monot5"][1]["monot5_score"] = float("nan")
        self.save()
        self.assertTrue(any("Nonfinite MonoT5" in x for x in self.check()["errors"]))

    def test_detects_hash_and_signature_changes(self):
        self.config["inputs_sha256"] = "wrong"
        self.save()
        report = self.check()
        self.assertTrue(any("Input byte hash mismatch" in x for x in report["errors"]))
        self.assertTrue(any("Run signature mismatch" in x for x in report["errors"]))

    def test_manifest_limit_selects_first_inputs(self):
        self.input_rows.append({"id": "q2", "reference_id": "ref1", "query": "Another claim."})
        self.write_lines(self.inputs, self.input_rows)
        self.config.update({"inputs_sha256": retrieve.sha256(self.inputs), "full_input_count": 2,
                            "limit": 1})
        self.row["run_signature"] = retrieve.canonical_hash(self.config)
        self.save()
        self.assertTrue(self.check()["audit_passed"])

    def test_natural_empty_retrieval_is_a_valid_artifact(self):
        self.row.update({"status": "no_bm25_hits", "bm25_status": "no_bm25_hits",
                         "monot5_status": "no_candidates", "bm25": [], "bm25_monot5": []})
        self.save()
        report = self.check()
        self.assertTrue(report["audit_passed"])
        self.assertEqual(report["empty_retrieval_count"], 1)
        self.assertEqual(report["execution_error_count"], 0)

    def test_execution_error_is_rejected_by_default(self):
        self.row.update({"status": "reranker_error", "monot5_status": "reranker_error",
                         "bm25_monot5": []})
        self.save()
        report = self.check()
        self.assertFalse(report["audit_passed"])
        self.assertEqual(report["execution_error_count"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
