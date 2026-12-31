"""Tests for restricted loading and exact inference-checkpoint extraction."""
from __future__ import annotations

import argparse
from collections import OrderedDict
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

import torch

import extract_checkpoint as extraction


class UntrustedMetadataGlobal:
    """Pickle global that must remain blocked by weights-only loading."""

    pass


class ExtractionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.source = self.root / "original.ckpt"
        self.output = self.root / "inference.ckpt"
        self.report = self.root / "report.json"
        self.checkpoint = {
            "epoch": 5, "global_step": 1535, "pytorch-lightning_version": "1.2.1",
            "state_dict": OrderedDict([("encoder.weight", torch.arange(12, dtype=torch.float32).reshape(3, 4)),
                                        ("encoder.position_ids", torch.arange(6).unsqueeze(0))]),
            "hyper_parameters": {"hparams": argparse.Namespace(label_threshold=None, num_labels=3,
                                                                 tokens=["one", "two"])},
            "optimizer_states": [{"state": {0: {"exp_avg": torch.ones(50)}}}],
            "lr_schedulers": [{"last_epoch": 5}], "callbacks": {},
        }

    def tearDown(self):
        self.temp.cleanup()

    def save_source(self):
        torch.save(self.checkpoint, self.source)

    def test_exact_tensors_and_inference_metadata_survive(self):
        self.save_source()
        original_hash = extraction.sha256_file(self.source)
        report = extraction.extract_checkpoint(self.source, self.output, self.report)
        restored = torch.load(self.output, weights_only=True)
        self.assertEqual(report["status"], "verified")
        self.assertTrue(report["verification"]["all_tensors_torch_equal"])
        self.assertEqual(report["verification"]["tensor_count"], 2)
        self.assertEqual(report["original"]["sha256"], original_hash)
        self.assertEqual(extraction.sha256_file(self.source), original_hash)
        self.assertEqual(report["inference"]["sha256"], extraction.sha256_file(self.output))
        self.assertEqual(restored["epoch"], 5)
        self.assertEqual(restored["global_step"], 1535)
        self.assertEqual(restored["hyper_parameters"]["hparams"]["num_labels"], 3)
        self.assertNotIn("optimizer_states", restored)
        self.assertNotIn("lr_schedulers", restored)
        self.assertNotIn("callbacks", restored)
        self.assertTrue(report["loading"]["weights_only"])
        self.assertFalse(report["loading"]["trusted_pickle_fallback"])
        self.assertEqual(json.loads(self.report.read_text())["status"], "verified")

    def test_historical_globals_are_inert_and_plainly_normalized(self):
        modules = {name: types.ModuleType(name) for name in (
            "pytorch_lightning", "pytorch_lightning.callbacks", "pytorch_lightning.callbacks.model_checkpoint",
            "pytorch_lightning.utilities", "pytorch_lightning.utilities.argparse")}
        modules["pytorch_lightning.callbacks.model_checkpoint"].ModelCheckpoint = extraction._ModelCheckpointReference
        modules["pytorch_lightning.utilities.argparse"]._gpus_arg_default = extraction._gpu_default_reference
        self.checkpoint["callbacks"] = {extraction._ModelCheckpointReference: {"best_model_score": torch.tensor(0.8)}}
        self.checkpoint["hyper_parameters"]["hparams"].tpu_cores = extraction._gpu_default_reference
        with mock.patch.dict(sys.modules, modules):
            self.save_source()
        report = extraction.extract_checkpoint(self.source, self.output, self.report)
        self.assertEqual(len(report["loading"]["attempts"]), 2)
        self.assertEqual(report["loading"]["attempts"][0]["status"], "failed")
        self.assertEqual(report["loading"]["attempts"][1]["status"], "ok")
        restored = torch.load(self.output, weights_only=True)
        self.assertEqual(restored["hyper_parameters"]["hparams"]["tpu_cores"],
                         {"__inactive_training_python_global__": "pytorch_lightning.utilities.argparse._gpus_arg_default"})
        with self.assertRaisesRegex(RuntimeError, "cannot be instantiated"):
            extraction._ModelCheckpointReference()
        with self.assertRaisesRegex(RuntimeError, "cannot be called"):
            extraction._gpu_default_reference()

    def test_overwrite_requires_explicit_opt_in(self):
        self.save_source()
        self.output.write_bytes(b"existing artifact")
        with self.assertRaises(FileExistsError):
            extraction.extract_checkpoint(self.source, self.output, self.report)
        self.assertEqual(self.output.read_bytes(), b"existing artifact")

    def test_original_cannot_be_overwritten(self):
        self.save_source()
        with self.assertRaisesRegex(ValueError, "distinct"):
            extraction.extract_checkpoint(self.source, self.source, self.report)

    def test_metadata_with_unrecognized_objects_is_rejected(self):
        self.checkpoint["hyper_parameters"]["unknown"] = object()
        with self.assertRaisesRegex(TypeError, "Unsupported metadata value"):
            extraction.make_inference_checkpoint(self.checkpoint)

    def test_tensor_difference_is_detected(self):
        thin, _ = extraction.make_inference_checkpoint(self.checkpoint)
        modified = {**thin, "state_dict": {key: value.clone() for key, value in thin["state_dict"].items()}}
        modified["state_dict"]["encoder.weight"][0, 0] += 1
        verification = extraction.verify_checkpoint(self.checkpoint, thin, modified)
        self.assertEqual(verification["status"], "failed")
        self.assertFalse(verification["all_tensors_torch_equal"])

    def test_metadata_difference_is_detected(self):
        thin, _ = extraction.make_inference_checkpoint(self.checkpoint)
        modified = {**thin, "epoch": 6}
        verification = extraction.verify_checkpoint(self.checkpoint, thin, modified)
        self.assertEqual(verification["status"], "failed")
        self.assertFalse(verification["normalized_metadata_equal"])

    def test_missing_or_non_tensor_state_is_rejected(self):
        for invalid in ({}, {"state_dict": {}}, {"state_dict": {"x": "wrong"}}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                extraction.make_inference_checkpoint(invalid)

    def test_unknown_globals_do_not_trigger_automatic_pickle_fallback(self):
        self.checkpoint["hyper_parameters"]["unknown"] = UntrustedMetadataGlobal()
        self.save_source()
        with self.assertRaisesRegex(RuntimeError, "No unrestricted pickle fallback was authorized"):
            extraction.extract_checkpoint(self.source, self.output, self.report)
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
