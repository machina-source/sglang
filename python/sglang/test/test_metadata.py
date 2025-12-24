"""
Test for runtime metadata export.
"""

import json
import os
import tempfile
import unittest
from argparse import Namespace

from sglang.srt.utils.metadata import build_runtime_metadata, write_json_atomic

class TestRuntimeMetadata(unittest.TestCase):
    def test_build_metadata(self):
        # Create a fake server args object
        fake_args = Namespace(
            model_path="test-model",
            api_key="secret-key-123",
            other_secret="some-secret",
            public_setting="public",
            revision="main",
            write_runtime_metadata="output.json",
            # Add complex types to test robust serialization
            complex_list=[1, "two", {"key": "val"}],
            none_val=None,
        )
        
        metadata = build_runtime_metadata(fake_args)
        
        # Check top-level keys
        self.assertEqual(metadata["schema_version"], "0.1")
        self.assertEqual(metadata["producer"], "sglang")
        self.assertIn("config", metadata)
        self.assertIn("model", metadata)
        
        # Check redaction
        sanitized_args = metadata["config"]["args"]
        self.assertEqual(sanitized_args["api_key"], "REDACTED")
        self.assertEqual(sanitized_args["model_path"], "test-model")
        
        # Check config digest
        self.assertTrue(metadata["config"]["config_digest"].startswith("sha256:"))
        
        # Check determinism (simple check)
        metadata2 = build_runtime_metadata(fake_args)
        self.assertEqual(metadata["config"]["config_digest"], metadata2["config"]["config_digest"])
        
    def test_write_atomic(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "subdir", "meta.json")
            data = {"foo": "bar"}
            # This should create the subdir too
            write_json_atomic(path, data)
            
            self.assertTrue(os.path.exists(path))
            with open(path, "r") as f:
                loaded = json.load(f)
            self.assertEqual(loaded, data)

if __name__ == "__main__":
    unittest.main()
