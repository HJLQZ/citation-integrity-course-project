"""Unit and source-equivalence checks for the inference-only model adapter."""
from __future__ import annotations

import argparse
import ast
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import re
import tempfile
import unittest

import torch
from torch import nn
from torch.nn import functional as F
from transformers import LongformerConfig

from model_adapter import (ADDITIONAL_TOKENS, LABELS, UPSTREAM, CitationIntegrityModel,
                           InputTooLongError, collate_inputs, load_tokenizer, tokenize_input)


class Batch(dict):
    def __getattr__(self, key):
        return self[key]


class FakeTokenizer:
    bos_token_id = 0
    pad_token_id = 1
    eos_token_id = 2
    eos_token = "</s>"

    def __init__(self):
        self.vocab = {"<s>": 0, "<pad>": 1, "</s>": 2}

    def __call__(self, text, add_special_tokens=True):
        pieces = re.findall(r"</s>|<s>|[^\s<>]+", text)
        ids = []
        for piece in pieces:
            if piece not in self.vocab:
                self.vocab[piece] = len(self.vocab)
            ids.append(self.vocab[piece])
        if add_special_tokens:
            ids = [self.bos_token_id] + ids + [self.eos_token_id]
        return Batch(input_ids=ids, attention_mask=[1] * len(ids))


def official_tokenizer_reference():
    """Compile only four original methods, avoiding obsolete Lightning imports."""
    tree = ast.parse((UPSTREAM / "data_train.py").read_text(encoding="utf-8"))
    original = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "SciFactDataset")
    names = {"_tokenize_longformer", "_get_global_attention_mask", "_get_abstract_sent_tokens", "_get_claim_sent_tokens"}
    methods = [node for node in original.body if isinstance(node, ast.FunctionDef) and node.name in names]
    subset = ast.ClassDef(name="OfficialTokenizerReference", bases=[], keywords=[], body=methods, decorator_list=[])
    namespace = {"torch": torch}
    code = ast.fix_missing_locations(ast.Module(body=[subset], type_ignores=[]))
    exec(compile(code, str(UPSTREAM / "data_train.py"), "exec"), namespace)
    return namespace["OfficialTokenizerReference"]


def official_forward_reference():
    tree = ast.parse((UPSTREAM / "model.py").read_text(encoding="utf-8"))
    original = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "MultiVerSModel")
    method = next(node for node in original.body if isinstance(node, ast.FunctionDef) and node.name == "forward")
    method.name = "official_forward"
    code = ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[]))

    def batched_index_select(target, indices):
        batch_ids = torch.arange(target.shape[0], device=target.device).unsqueeze(1)
        return target[batch_ids, indices]

    namespace = {"torch": torch, "F": F, "batched_index_select": batched_index_select}
    exec(compile(code, str(UPSTREAM / "model.py"), "exec"), namespace)
    return namespace["official_forward"]


def tiny_config():
    return LongformerConfig(vocab_size=100, hidden_size=32, num_hidden_layers=2,
                            num_attention_heads=4, intermediate_size=48,
                            max_position_embeddings=66, attention_window=[8, 8],
                            hidden_dropout_prob=0.1, attention_probs_dropout_prob=0.1,
                            pad_token_id=1, bos_token_id=0, eos_token_id=2)


class TokenizationTests(unittest.TestCase):
    def test_matches_original_methods_for_each_title_mode(self):
        tokenizer = FakeTokenizer()
        original = official_tokenizer_reference()()
        original.tokenizer = tokenizer
        claim = "A citation claim with a condition"
        sentences = ["The first evidence sentence.", "A second piece of evidence."]
        for title in [None, "", "Reference title"]:
            with self.subTest(title=title):
                expected_tokens, expected_indices, expected_claim_index = original._tokenize_longformer(claim, sentences, title)
                actual = tokenize_input(tokenizer, claim, sentences, title=title)
                self.assertEqual(dict(expected_tokens), actual["tokenized"])
                self.assertEqual(expected_indices, actual["abstract_sent_idx"])
                self.assertEqual(int(expected_claim_index), actual["claim_sent_idx"])

    def test_none_and_empty_title_remain_distinct(self):
        tokenizer = FakeTokenizer()
        missing = tokenize_input(tokenizer, "a claim", ["evidence"], title=None)
        empty = tokenize_input(tokenizer, "a claim", ["evidence"], title="")
        self.assertEqual(empty["sequence_length"], missing["sequence_length"] + 1)
        self.assertNotEqual(missing["tokenized"]["input_ids"], empty["tokenized"]["input_ids"])

    def test_global_attention_covers_claim_and_every_boundary(self):
        tokenizer = FakeTokenizer()
        encoded = tokenize_input(tokenizer, "claim words", ["evidence words", "more words"], title="")
        ids = encoded["tokenized"]["input_ids"]
        mask = encoded["tokenized"]["global_attention_mask"]
        first_eos = ids.index(tokenizer.eos_token_id)
        self.assertEqual(mask, [int(i < first_eos or token in [0, 2]) for i, token in enumerate(ids)])
        self.assertTrue(all(mask[i] == 1 for i in encoded["abstract_sent_idx"]))

    def test_padding_has_no_attention(self):
        tokenizer = FakeTokenizer()
        entries = [tokenize_input(tokenizer, "claim", ["small"]),
                   tokenize_input(tokenizer, "longer claim", ["more evidence tokens"])]
        batch = collate_inputs(entries, pad_token_id=1)
        self.assertEqual(batch["input_ids"].shape[0], 2)
        for row, entry in enumerate(entries):
            length = entry["sequence_length"]
            self.assertTrue(torch.all(batch["input_ids"][row, length:] == 1))
            self.assertTrue(torch.all(batch["attention_mask"][row, length:] == 0))
            self.assertTrue(torch.all(batch["global_attention_mask"][row, length:] == 0))

    def test_overflow_is_reported(self):
        with self.assertRaises(InputTooLongError):
            tokenize_input(FakeTokenizer(), "a claim", ["evidence with several words"], max_length=5)

    def test_empty_evidence_requires_explicit_handling(self):
        with self.assertRaisesRegex(ValueError, "No evidence"):
            tokenize_input(FakeTokenizer(), "a claim", [])

    def test_additional_token_order_matches_official_source(self):
        tree = ast.parse((UPSTREAM / "data_train.py").read_text(encoding="utf-8"))
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "get_tokenizer")
        assignment = next(node for node in function.body if isinstance(node, ast.Assign)
                          and any(isinstance(target, ast.Name) and target.id == "ADDITIONAL_TOKENS" for target in node.targets))
        official = ast.literal_eval(assignment.value)
        self.assertEqual(tuple(official.values()), ADDITIONAL_TOKENS)
        self.assertEqual(len(ADDITIONAL_TOKENS), 13)


class NumericalTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(20261231)
        self.model = CitationIntegrityModel(tiny_config()).eval()
        self.model.rationale_threshold = 0.5
        self.tokenized = {
            "input_ids": torch.tensor([[0, 5, 6, 2, 2, 7, 8, 2, 9, 2],
                                       [0, 8, 9, 2, 2, 6, 4, 2, 3, 2]]),
            "attention_mask": torch.ones(2, 10, dtype=torch.long),
            "global_attention_mask": torch.tensor([[1, 1, 1, 1, 1, 0, 0, 1, 0, 1],
                                                    [1, 1, 1, 1, 1, 0, 0, 1, 0, 1]])}

    def test_disabling_attention_outputs_preserves_logits(self):
        with torch.inference_mode():
            enabled = self.model(self.tokenized, output_attentions=True)
            disabled = self.model(self.tokenized, output_attentions=False)
        torch.testing.assert_close(enabled["label_logits"], disabled["label_logits"], rtol=0, atol=1e-7)
        torch.testing.assert_close(enabled["label_probs"], disabled["label_probs"], rtol=0, atol=1e-7)

    def test_label_outputs_match_original_forward(self):
        official = official_forward_reference()
        with torch.inference_mode():
            expected = official(self.model, self.tokenized, torch.tensor([[7, 9], [7, 9]]), None, None)
            actual = self.model(self.tokenized)
        for key in ["label_logits", "label_probs", "predicted_labels"]:
            torch.testing.assert_close(expected[key], actual[key], rtol=0, atol=1e-7)
        self.assertNotIn("rationale_probs", actual)

    def test_threshold_semantics_match_original(self):
        self.model.label_threshold = 0.1
        official = official_forward_reference()
        with torch.inference_mode():
            expected = official(self.model, self.tokenized, torch.tensor([[7, 9], [7, 9]]), None, None)
            actual = self.model(self.tokenized)
        torch.testing.assert_close(expected["predicted_labels"], actual["predicted_labels"])

    def test_decoding_uses_paper_label_names(self):
        decoded = self.model.predict_batch(self.tokenized)
        self.assertEqual(len(decoded), 2)
        for item in decoded:
            self.assertEqual(item["predicted_label"], LABELS[item["predicted_label_index"]])
            self.assertAlmostEqual(sum(item["label_probs"]), 1, places=6)


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp.name)
        self.config = tiny_config()
        self.config.to_json_file(self.directory / "config.json")
        torch.manual_seed(5)
        self.original = CitationIntegrityModel(self.config).eval()
        self.path = self.directory / "model.ckpt"

    def tearDown(self):
        self.temp.cleanup()

    def save(self, state=None):
        torch.save({"state_dict": self.original.state_dict() if state is None else state,
                    "hyper_parameters": {"hparams": argparse.Namespace(label_threshold=None, rationale_weight=0)},
                    "epoch": 5, "global_step": 40}, self.path)

    def test_full_checkpoint_load_is_strict(self):
        self.save()
        loaded = CitationIntegrityModel.from_checkpoint(self.path, self.directory)
        self.assertEqual(loaded.load_report["missing_keys"], [])
        self.assertEqual(loaded.load_report["unexpected_keys"], [])
        for key, expected in self.original.state_dict().items():
            torch.testing.assert_close(loaded.state_dict()[key], expected, rtol=0, atol=0)
        self.assertFalse(loaded.training)
        self.assertFalse(any(parameter.requires_grad for parameter in loaded.parameters()))

    def test_missing_weight_is_rejected(self):
        state = self.original.state_dict()
        state.pop("label_classifier._linear_layers.1.bias")
        self.save(state)
        with self.assertRaisesRegex(ValueError, "missing_keys"):
            CitationIntegrityModel.from_checkpoint(self.path, self.directory)

    def test_unexpected_weight_is_rejected(self):
        state = self.original.state_dict()
        state["unknown.weight"] = torch.ones(1)
        self.save(state)
        with self.assertRaisesRegex(ValueError, "unexpected_keys"):
            CitationIntegrityModel.from_checkpoint(self.path, self.directory)

    def test_historical_position_ids_are_checked_and_recorded(self):
        state = self.original.state_dict()
        state["encoder.embeddings.position_ids"] = torch.arange(self.config.max_position_embeddings).unsqueeze(0)
        self.save(state)
        loaded = CitationIntegrityModel.from_checkpoint(self.path, self.directory)
        self.assertEqual(loaded.load_report["dropped_historical_buffers"], ["encoder.embeddings.position_ids"])

    def test_malformed_historical_position_ids_are_rejected(self):
        state = self.original.state_dict()
        state["encoder.embeddings.position_ids"] = torch.zeros(1, self.config.max_position_embeddings, dtype=torch.long)
        self.save(state)
        with self.assertRaisesRegex(ValueError, "not canonical"):
            CitationIntegrityModel.from_checkpoint(self.path, self.directory)


class LocalTokenizerTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("CI_TOKENIZER_DIR"), "Set CI_TOKENIZER_DIR for the real local tokenizer check")
    def test_real_tokenizer_matches_original_on_biomedical_text(self):
        tokenizer = load_tokenizer(os.environ["CI_TOKENIZER_DIR"])
        original = official_tokenizer_reference()()
        original.tokenizer = tokenizer
        claim = "PINK1 is required for Parkin-mediated mitophagy (<|multi_cit|>)."
        sentences = ["PINK1 accumulation is necessary and sufficient for Parkin recruitment.",
                     "Disease-causing mutations disrupt this pathway (<|other_cit|>)."]
        for title in [None, ""]:
            expected_tokens, expected_indices, expected_claim_index = original._tokenize_longformer(claim, sentences, title)
            actual = tokenize_input(tokenizer, claim, sentences, title=title)
            self.assertEqual(dict(expected_tokens), actual["tokenized"])
            self.assertEqual(expected_indices, actual["abstract_sent_idx"])
            self.assertEqual(int(expected_claim_index), actual["claim_sent_idx"])
        self.assertEqual(tokenizer.convert_tokens_to_ids(list(ADDITIONAL_TOKENS)), list(range(50265, 50278)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
