"""Unit tests for independent evaluation and failure accounting."""
from __future__ import annotations
import copy
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

import evaluate


def gold(sample_id="x", label="ACCURATE", reference="ref1", evidence=None, raw_count=None):
    evidence = [] if evidence is None else evidence
    return {"id": sample_id, "reference_id": reference, "label": label, "fine_label": label,
            "evidence_sentence_ids": evidence, "raw_evidence_count": len(evidence) if raw_count is None else raw_count,
            "evidence_mapping_status": "mapped" if evidence else "no_evidence"}


def pred(sample_id="x", label="ACCURATE", reference="ref1", status="ok", condition="BM25@20"):
    return {"id": sample_id, "reference_id": reference, "predicted_label": label,
            "condition": condition, "status": status}


class ClassificationTests(unittest.TestCase):
    def setUp(self):
        self.labels = evaluate.load_labels([gold("a", "ACCURATE"), gold("b", "NOT_ACCURATE"), gold("c", "IRRELEVANT")])

    def test_perfect_three_way(self):
        rows = [pred("a", "ACCURATE"), pred("b", "NOT_ACCURATE"), pred("c", "IRRELEVANT")]
        result, records = evaluate.evaluate_classification(self.labels, rows, "test")
        self.assertEqual(result["micro_f1"], 1)
        self.assertEqual(result["macro_f1"], 1)
        self.assertEqual(result["coverage"], 1)
        self.assertEqual(len(records), 3)

    def test_missing_prediction_kept_in_denominator(self):
        rows = [pred("a", "ACCURATE"), pred("b", "NOT_ACCURATE")]
        result, records = evaluate.evaluate_classification(self.labels, rows, "test")
        self.assertEqual(result["n"], 3)
        self.assertAlmostEqual(result["micro_f1"], 2 / 3)
        self.assertAlmostEqual(result["macro_f1"], 2 / 3)
        self.assertEqual(result["covered_accuracy"], 1)
        self.assertEqual(result["missing_prediction_n"], 1)
        self.assertEqual(result["confusion_matrix"][2][3], 1)
        self.assertEqual(records[-1]["status"], "missing_prediction")

    def test_explicit_failure_same_as_missing(self):
        rows = [pred("a", "ACCURATE"), pred("b", "NOT_ACCURATE"), pred("c", None, status="model_error")]
        result, _ = evaluate.evaluate_classification(self.labels, rows, "test")
        self.assertEqual(result["failure_n"], 1)
        self.assertAlmostEqual(result["accuracy"], 2 / 3)
        self.assertAlmostEqual(result["micro_f1"], result["accuracy"])

    def test_all_failed_macro_is_zero(self):
        result, _ = evaluate.evaluate_classification(self.labels, [], "test")
        self.assertEqual(result["macro_f1"], 0)
        self.assertEqual(result["coverage"], 0)
        self.assertIsNone(result["covered_accuracy"])

    def test_fixed_three_class_macro(self):
        labels = evaluate.load_labels([gold("a", "ACCURATE")])
        result, _ = evaluate.evaluate_classification(labels, [pred("a")], "test")
        self.assertEqual(result["accuracy"], 1)
        self.assertAlmostEqual(result["macro_f1"], 1 / 3)

    def test_nei_alias_is_irrelevant(self):
        result, _ = evaluate.evaluate_classification(self.labels, [pred("c", "NEI")], "test")
        self.assertEqual(result["confusion_matrix"][2][2], 1)

    def test_duplicate_rejected(self):
        with self.assertRaisesRegex(ValueError, "Duplicate ID"):
            evaluate.evaluate_classification(self.labels, [pred("a"), pred("a")], "test")

    def test_extra_id_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unexpected prediction"):
            evaluate.evaluate_classification(self.labels, [pred("extra")], "test")

    def test_reference_mismatch_rejected(self):
        with self.assertRaisesRegex(ValueError, "Reference mismatch"):
            evaluate.evaluate_classification(self.labels, [pred("a", reference="wrong")], "test")

    def test_unknown_or_nonnull_failure_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown three-way"):
            evaluate.evaluate_classification(self.labels, [pred("a", "OTHER")], "test")
        with self.assertRaisesRegex(ValueError, "null predicted_label"):
            evaluate.evaluate_classification(self.labels, [pred("a", status="failed")], "test")

    def test_training_majority_only(self):
        training = [gold("t1", "NOT_ACCURATE", "trainref"), gold("t2", "NOT_ACCURATE", "trainref"), gold("t3", "ACCURATE", "trainref")]
        condition, rows, metadata = evaluate.majority_baseline(self.labels, training)
        self.assertEqual(condition, "MAJORITY_TRAIN")
        self.assertTrue(all(row["predicted_label"] == "NOT_ACCURATE" for row in rows))
        self.assertFalse(metadata["selection_uses_test_labels"])

    def test_training_reference_leak_rejected(self):
        with self.assertRaisesRegex(ValueError, "overlap"):
            evaluate.majority_baseline(self.labels, [gold("train", reference="ref1")])

    def test_published_test_majority_arithmetic(self):
        matrix = [[386, 0, 0, 0], [170, 0, 0, 0], [50, 0, 0, 0]]
        result = evaluate.metrics_from_confusion(matrix)
        self.assertAlmostEqual(result["micro_f1"], 386 / 606)
        self.assertAlmostEqual(result["macro_f1"], (2 * 386 / (606 + 386)) / 3)

    def test_random_confusion_matches_sklearn_including_failures(self):
        from sklearn.metrics import f1_score, precision_recall_fscore_support
        rng = random.Random(31)
        for _ in range(20):
            matrix = [[0] * 4 for _ in range(3)]
            truth, predictions = [], []
            for _ in range(200):
                row, column = rng.randrange(3), rng.randrange(4)
                matrix[row][column] += 1
                truth.append(evaluate.LABELS[row])
                predictions.append([*evaluate.LABELS, evaluate.FAILURE][column])
            result = evaluate.metrics_from_confusion(matrix)
            self.assertAlmostEqual(result["micro_f1"], f1_score(truth, predictions,
                                   labels=[*evaluate.LABELS, evaluate.FAILURE], average="micro", zero_division=0))
            self.assertAlmostEqual(result["macro_f1"], f1_score(truth, predictions,
                                   labels=list(evaluate.LABELS), average="macro", zero_division=0))
            precision, recall, f1, support = precision_recall_fscore_support(
                truth, predictions, labels=list(evaluate.LABELS), average=None, zero_division=0)
            for index, label in enumerate(evaluate.LABELS):
                for field, values in (("precision", precision), ("recall", recall), ("f1", f1), ("support", support)):
                    self.assertAlmostEqual(result["per_class"][label][field], values[index])


class LeakageTests(unittest.TestCase):
    def test_nested_answer_fields_rejected(self):
        for key in ("label", "gold_evidence", "evidence_sentence_ids", "Predict", "gold_label"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                evaluate.assert_no_gold_inputs([{"id": "x", "nested": {key: "answer"}}])

    def test_clean_input_ids_and_reference(self):
        labels = evaluate.load_labels([gold()])
        evaluate.validate_model_inputs([{"id": "x", "reference_id": "ref1", "query": "claim"}], labels)
        with self.assertRaisesRegex(ValueError, "IDs differ"):
            evaluate.validate_model_inputs([], labels)

    def test_duplicate_gold_ids_rejected(self):
        with self.assertRaisesRegex(ValueError, "Duplicate gold"):
            evaluate.load_labels([gold(evidence=["s1", "s1"])])


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.labels = evaluate.load_labels([
            gold("a", evidence=["s1", "s2"]), gold("b", evidence=["s1"]),
            gold("c", "IRRELEVANT", evidence=[], raw_count=0),
            gold("d", evidence=[], raw_count=2),
        ])
        self.rows = [
            {"id": "a", "reference_id": "ref1", "status": "ok", "bm25": [{"sentence_id": "s1"}], "bm25_monot5": [{"sentence_id": "s0"}, {"sentence_id": "s1"}, {"sentence_id": "s2"}]},
            {"id": "b", "reference_id": "ref1", "status": "reranker_error", "bm25": [{"sentence_id": "s1"}], "bm25_monot5": []},
            {"id": "c", "reference_id": "ref1", "status": "ok", "bm25": [{"sentence_id": "s0"}], "bm25_monot5": [{"sentence_id": "s0"}]},
        ]

    def test_macro_micro_recall_and_denominators(self):
        result, records = evaluate.evaluate_retrieval(self.labels, self.rows)
        bm25 = result["methods"]["BM25"]
        self.assertEqual(bm25["evaluable_query_n"], 2)
        self.assertEqual(bm25["gold_sentence_denominator"], 3)
        self.assertAlmostEqual(bm25["macro_recall_at_1"], .75)
        self.assertAlmostEqual(bm25["micro_recall_at_1"], 2 / 3)
        self.assertEqual(result["no_raw_gold_evidence_n"], 1)
        self.assertEqual(result["raw_evidence_but_no_mapped_sentence_n"], 1)
        self.assertEqual(result["missing_prediction_n"], 1)
        self.assertEqual(len(records), 8)

    def test_failed_reranker_preserves_bm25_only(self):
        result, _ = evaluate.evaluate_retrieval(self.labels, self.rows)
        self.assertEqual(result["methods"]["BM25"]["mrr_at_20"], 1)
        self.assertAlmostEqual(result["methods"]["BM25+MonoT5"]["mrr_at_20"], .25)
        self.assertAlmostEqual(result["methods"]["BM25+MonoT5"]["macro_recall_at_5"], .5)

    def test_no_gold_not_false_retrieval_failure(self):
        result, records = evaluate.evaluate_retrieval(self.labels, self.rows)
        c_records = [row for row in records if row["id"] == "c"]
        self.assertTrue(all(row["recall_at_20"] is None for row in c_records))
        self.assertTrue(all(row["ranking_returned"] == 1 for row in c_records))

    def test_duplicate_ranking_rejected(self):
        rows = copy.deepcopy(self.rows)
        rows[0]["bm25"].append({"sentence_id": "s1"})
        with self.assertRaisesRegex(ValueError, "Duplicate retrieved"):
            evaluate.evaluate_retrieval(self.labels, rows)

    def test_corpus_binding(self):
        corpus = [{"reference_id": "ref1", "sentences": [{"sentence_id": "s0"}, {"sentence_id": "s1"}, {"sentence_id": "s2"}]}]
        evaluate.evaluate_retrieval(self.labels, self.rows, corpus)
        corpus[0]["sentences"] = [{"sentence_id": "s0"}]
        with self.assertRaisesRegex(ValueError, "Gold sentence ID outside"):
            evaluate.evaluate_retrieval(self.labels, self.rows, corpus)

    def test_cutoff_mrr(self):
        labels = evaluate.load_labels([gold(evidence=["gold"])])
        candidates = [{"sentence_id": f"noise{i}"} for i in range(20)] + [{"sentence_id": "gold"}]
        result, _ = evaluate.evaluate_retrieval(labels, [{"id": "x", "bm25": candidates, "bm25_monot5": candidates}])
        self.assertEqual(result["methods"]["BM25"]["mrr_at_20"], 0)
        self.assertAlmostEqual(result["methods"]["BM25"]["mrr_at_candidate_depth"], 1 / 21)


class PairedTests(unittest.TestCase):
    def records(self, right=False):
        return [{"id": str(index), "reference_id": f"ref{index // 2}", "gold_label": evaluate.LABELS[index % 3],
                 "predicted_label": evaluate.LABELS[index % 3] if right or index < 2 else evaluate.LABELS[(index + 1) % 3],
                 "correct": int(right or index < 2)} for index in range(12)]

    def test_bootstrap_is_deterministic_and_paired(self):
        a, b = self.records(), self.records(True)
        first = evaluate.cluster_bootstrap(a, b, replicates=300, seed=7)
        second = evaluate.cluster_bootstrap(a, b, replicates=300, seed=7)
        self.assertEqual(first, second)
        self.assertEqual(first["cluster_n"], 6)
        self.assertAlmostEqual(first["metric_differences"]["micro_f1"]["estimate"], 10 / 12)
        self.assertGreaterEqual(first["metric_differences"]["micro_f1"]["ci_low"], 0)

    def test_identical_methods_zero_ci(self):
        records = self.records()
        result = evaluate.cluster_bootstrap(records, records, replicates=100, seed=2)
        for values in result["metric_differences"].values():
            self.assertEqual(values, {"estimate": 0, "ci_low": 0, "ci_high": 0})

    def test_pair_reference_mismatch_rejected(self):
        a, b = self.records(), self.records(True)
        b[0]["reference_id"] = "other"
        with self.assertRaisesRegex(ValueError, "Pairing mismatch"):
            evaluate.cluster_bootstrap(a, b, replicates=5)

    def test_mcnemar_exact_and_tie(self):
        a, b = self.records(), self.records(True)
        result = evaluate.exact_mcnemar(a, b)
        self.assertEqual(result["a_correct_b_wrong"], 0)
        self.assertEqual(result["a_wrong_b_correct"], 10)
        self.assertAlmostEqual(result["exact_two_sided_p"], 2 / 2**10)
        self.assertEqual(evaluate.exact_mcnemar(a, a)["exact_two_sided_p"], 1)


class CommandLineTests(unittest.TestCase):
    def test_end_to_end_file_outputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            labels = [gold("a", evidence=["s1"]), gold("b", "IRRELEVANT", "ref2")]
            rows = [pred("a", condition="BM25@20"), pred("b", "IRRELEVANT", "ref2", condition="BM25@20")]
            rows += [dict(row, condition="BM25+MonoT5@20") for row in rows]
            retrieval = [{"id": "a", "reference_id": "ref1", "status": "ok", "bm25": [{"sentence_id": "s1"}], "bm25_monot5": [{"sentence_id": "s1"}]},
                         {"id": "b", "reference_id": "ref2", "status": "no_bm25_hits", "bm25": [], "bm25_monot5": []}]
            for name, values in (("labels", labels), ("predictions", rows), ("retrieval", retrieval)):
                (root / f"{name}.jsonl").write_text("\n".join(json.dumps(row) for row in values), encoding="utf-8")
            process = subprocess.run([sys.executable, str(Path(evaluate.__file__)), "--labels", str(root / "labels.jsonl"),
                                      "--classification", str(root / "predictions.jsonl"), "--retrieval", str(root / "retrieval.jsonl"),
                                      "--output-dir", str(root / "scores"), "--bootstrap", "50"], capture_output=True, text=True, encoding="utf-8")
            self.assertEqual(process.returncode, 0, process.stderr)
            summary = json.loads((root / "scores" / "evaluation_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["n"], 2)
            self.assertEqual(summary["classification"]["BM25@20"]["accuracy"], 1)
            self.assertEqual(summary["paired_comparisons"][0]["cluster_bootstrap"]["cluster_n"], 2)
            self.assertTrue((root / "scores" / "classification_per_sample.csv").exists())
            self.assertTrue((root / "scores" / "evaluation_manifest.json").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
