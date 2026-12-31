from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from train_finetune import (IndexedDataset, checkpoint_is_better, choose_sentences,
                            collate_training, prepare_split, save_checkpoint)
from model_adapter import InputTooLongError


class TrainFinetuneTests(unittest.TestCase):
    def test_selects_rank_ordered_condition_top_k(self):
        row = {"id": "a", "reference_id": "ref1", "query": "claim"}
        retrieval = {
            "id": "a", "reference_id": "ref1", "query": "claim",
            "bm25": [{"sentence_id": f"b{i}", "text": f"BM25 {i}"} for i in range(20)],
            "bm25_monot5": [{"sentence_id": f"m{i}", "text": f"MonoT5 {i}"} for i in range(20)],
        }
        for method, prefix in (("BM25", "b"), ("BM25+MonoT5", "m")):
            for k in (5, 10, 20):
                selected, status = choose_sentences(row, retrieval, f"{method}@{k}", k)
                self.assertIsNone(status)
                self.assertEqual([x["sentence_id"] for x in selected],
                                 [f"{prefix}{i}" for i in range(k)])

    def test_records_no_candidate_as_failure_without_fabricating_text(self):
        row = {"id": "a", "reference_id": "ref1", "query": "claim"}
        selected, status = choose_sentences(
            row, {"id": "a", "reference_id": "ref1", "bm25_monot5": [],
                  "monot5_status": "no_bm25_hits"}, "BM25+MonoT5@5", 5)
        self.assertEqual(selected, [])
        self.assertEqual(status, "no_bm25_hits")

    def test_records_overlength_context_as_preprocessing_failure(self):
        inputs = [{"id": "a", "reference_id": "ref1", "query": "claim"}]
        labels = {"a": {"label": "ACCURATE"}}
        retrieval = {"a": {"id": "a", "reference_id": "ref1", "query": "claim",
                           "bm25": [{"sentence_id": "ref1:s0", "text": "Evidence."}]}}
        corpus = {"ref1:s0": {"reference_id": "ref1", "text": "Evidence."}}
        overflow = InputTooLongError("Input has 5109 tokens, exceeding 4096",
                                     sequence_length=5109, max_length=4096)
        with patch("train_finetune.tokenize_input", side_effect=overflow):
            prepared, failures = prepare_split(
                inputs, labels, retrieval, object(), "BM25@20", 4096, corpus)
        self.assertEqual(prepared, [])
        self.assertEqual(failures[0]["status"], "preprocessing_error")
        self.assertEqual(failures[0]["sequence_length"], 5109)
        self.assertEqual(failures[0]["max_length"], 4096)

    def test_rejects_rank_mismatch_and_duplicate_candidate_ids(self):
        row = {"id": "a", "reference_id": "ref1", "query": "claim"}
        with self.assertRaises(ValueError):
            choose_sentences(row, {"id": "b", "reference_id": "ref1", "bm25": []},
                             "BM25@5", 5)
        bad = {"id": "a", "reference_id": "ref1",
               "bm25": [{"sentence_id": "same", "text": "x"},
                        {"sentence_id": "same", "text": "y"}]}
        with self.assertRaises(ValueError):
            choose_sentences(row, bad, "BM25@5", 5)

    def test_collation_keeps_model_label_index_and_source_rows(self):
        rows = [{"id": "a", "label_index": 0,
                 "tokenized": {"input_ids": [0, 2], "attention_mask": [1, 1],
                               "global_attention_mask": [1, 1]}},
                {"id": "b", "label_index": 2,
                 "tokenized": {"input_ids": [0, 2, 3], "attention_mask": [1, 1, 1],
                               "global_attention_mask": [1, 1, 1]}}]
        batch = collate_training(rows, pad_token_id=1)
        self.assertEqual(batch["tokens"]["labels"].tolist(), [0, 2])
        self.assertEqual(batch["tokens"]["input_ids"].tolist(), [[0, 2, 1], [0, 2, 3]])
        self.assertEqual([row["id"] for row in batch["rows"]], ["a", "b"])

    def test_dataset_indices_keep_stable_order_when_not_shuffled(self):
        rows = [{"id": "first"}, {"id": "second"}]
        dataset = IndexedDataset(rows, indices=[1, 0])
        self.assertEqual(dataset[0]["id"], "second")
        self.assertEqual(dataset[1]["id"], "first")

    def test_dev_selection_uses_macro_then_micro_and_keeps_earliest_exact_tie(self):
        best = {"macro_f1": 0.5, "micro_f1": 0.7}
        self.assertTrue(checkpoint_is_better({"dev_macro_f1": 0.51, "dev_micro_f1": 0.6}, best))
        self.assertTrue(checkpoint_is_better({"dev_macro_f1": 0.5, "dev_micro_f1": 0.71}, best))
        self.assertFalse(checkpoint_is_better({"dev_macro_f1": 0.5, "dev_micro_f1": 0.7}, best))
        self.assertFalse(checkpoint_is_better({"dev_macro_f1": 0.49, "dev_micro_f1": 0.99}, best))

    def test_prepare_split_uses_label_file_and_binds_candidates_to_reference_corpus(self):
        inputs = [{"id": "a", "reference_id": "ref1", "query": "claim"},
                  {"id": "b", "reference_id": "ref2", "query": "another claim"}]
        labels = {"a": {"label": "NOT_ACCURATE"}, "b": {"label": "IRRELEVANT"}}
        retrieval = {"a": {"id": "a", "reference_id": "ref1", "query": "claim",
                           "bm25_monot5": [{"sentence_id": "ref1:s0", "text": "Evidence one."}]},
                     "b": {"id": "b", "reference_id": "ref2", "query": "another claim",
                           "bm25_monot5": [], "monot5_status": "no_bm25_hits"}}
        corpus = {"ref1:s0": {"reference_id": "ref1", "text": "Evidence one."}}
        with patch("train_finetune.tokenize_input", return_value={
                "tokenized": {"input_ids": [0, 2], "attention_mask": [1, 1],
                              "global_attention_mask": [1, 1]},
                "abstract_sent_idx": [1], "claim_sent_idx": 0, "sequence_length": 2}):
            prepared, failures = prepare_split(
                inputs, labels, retrieval, object(), "BM25+MonoT5@5", 4096, corpus)
        self.assertEqual(len(prepared), 1)
        self.assertEqual(prepared[0]["label_index"], 0)
        self.assertEqual(prepared[0]["selected_sentence_ids"], ["ref1:s0"])
        self.assertEqual(len(failures), 1)
        self.assertEqual(failures[0]["id"], "b")
        self.assertEqual(failures[0]["upstream_status"], "no_bm25_hits")

    def test_prepare_split_rejects_cross_reference_sentence(self):
        inputs = [{"id": "a", "reference_id": "ref1", "query": "claim"}]
        labels = {"a": {"label": "ACCURATE"}}
        retrieval = {"a": {"id": "a", "reference_id": "ref1", "query": "claim",
                           "bm25": [{"sentence_id": "ref2:s0", "text": "Wrong reference."}]}}
        corpus = {"ref2:s0": {"reference_id": "ref2", "text": "Wrong reference."}}
        with patch("train_finetune.tokenize_input", return_value={"tokenized": {},
                                                                   "sequence_length": 1}):
            with self.assertRaisesRegex(ValueError, "another reference"):
                prepare_split(inputs, labels, retrieval, object(), "BM25@5", 4096, corpus)

    def test_checkpoint_is_loadable_by_inference_adapter_shape(self):
        model = torch.nn.Linear(4, 3)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "best_model.ckpt"
            save_checkpoint(model, path, epoch=2, condition="BM25+MonoT5@5", seed=7,
                            metrics={"macro_f1": 0.4}, source_checkpoint_sha256="a" * 64)
            payload = torch.load(path, map_location="cpu", weights_only=False)
            self.assertEqual(payload["epoch"], 2)
            self.assertEqual(payload["hyper_parameters"]["hparams"]["label_threshold"], None)
            self.assertTrue(torch.equal(payload["state_dict"]["weight"], model.weight.detach().cpu()))


if __name__ == "__main__":
    unittest.main()
