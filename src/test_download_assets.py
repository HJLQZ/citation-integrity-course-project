"""Offline tests for fixed asset versions and checksum rejection."""
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import download_assets as assets


class AssetTests(unittest.TestCase):
    def test_lock_contains_exact_revisions_and_sizes(self):
        self.assertEqual(assets.LOCK["monot5_revision"], "7a4324f2785ab5f1dea00e7a39d6f81f3e2d273f")
        self.assertEqual(assets.LOCK["longformer_revision"], "b190dd42e462d2dee634d1162c839710079f97ab")
        self.assertEqual(len(assets.EXPECTED), 10)
        for url, item in assets.EXPECTED.items():
            self.assertEqual(url, item["url"])
            self.assertEqual(len(item["sha256"]), 64)
            self.assertGreater(item["bytes"], 0)
            self.assertFalse(Path(item["relative_path"]).is_absolute())
            self.assertNotIn("..", Path(item["relative_path"]).parts)

    def test_existing_asset_is_verified(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.bin"
            path.write_bytes(b"test model")
            expected = {"bytes": 10, "sha256": hashlib.sha256(b"test model").hexdigest()}
            with patch.dict(assets.EXPECTED, {"https://example.invalid/model": expected}, clear=True):
                result = assets.fetch("https://example.invalid/model", path)
            self.assertEqual(result["sha256"], expected["sha256"])

    def test_corrupt_existing_asset_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.bin"
            path.write_bytes(b"corrupt")
            with patch.dict(assets.EXPECTED, {"https://example.invalid/model": {"bytes": 7, "sha256": "0" * 64}}, clear=True):
                with self.assertRaisesRegex(ValueError, "SHA256"):
                    assets.fetch("https://example.invalid/model", path)

    def test_unknown_asset_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.bin"
            path.write_bytes(b"test")
            with self.assertRaisesRegex(ValueError, "absent"):
                assets.record("https://example.invalid/unknown", path)


if __name__ == "__main__":
    unittest.main()
