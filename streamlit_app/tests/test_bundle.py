"""Bundle integrity, schema, class-ordering, and tamper-detection tests."""

from __future__ import annotations

import copy
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from core.bundle import load_model_bundle
from core.policy import find_forbidden_terms, get_reviewed_guidance

BUNDLE_DIR = APP_ROOT / "artifacts" / "model_bundle_v1"


class TestBundleIntegrity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bundle = load_model_bundle(BUNDLE_DIR, verify_checksums=True, expected_num_classes=15)

    def test_checksums_and_schema_verified(self) -> None:
        self.assertEqual(self.bundle.model_name, "efficientnet_b0")
        self.assertEqual(len(self.bundle.class_names), 15)
        self.assertEqual(self.bundle.verified_file_count, 13)
        self.assertTrue((BUNDLE_DIR / "confusion_matrix.png").is_file())
        self.assertGreater(float(self.bundle.model_config["temperature"]), 0.0)
        self.assertTrue(self.bundle.metrics_summary["is_final_gpu_model"])

    def test_exact_class_order_preserved(self) -> None:
        raw_classes = json.loads((BUNDLE_DIR / "class_names.json").read_text(encoding="utf-8"))
        self.assertEqual(self.bundle.class_names, raw_classes)
        # Note: exported order puts uppercase 'Tomato_Bacterial_spot' before lowercase 'Tomato_healthy'
        self.assertEqual(self.bundle.class_names[0], "Pepper__bell___Bacterial_spot")
        self.assertEqual(self.bundle.class_names[-1], "Tomato_healthy")

    def test_tampered_file_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            copy_dir = Path(td) / "model_bundle_v1"
            shutil.copytree(BUNDLE_DIR, copy_dir)
            cfg_path = copy_dir / "model_config.json"
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            cfg["temperature"] = 2.0
            cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_model_bundle(copy_dir, verify_checksums=True, expected_num_classes=15)

    def test_missing_file_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            copy_dir = Path(td) / "model_bundle_v1"
            shutil.copytree(BUNDLE_DIR, copy_dir)
            (copy_dir / "class_names.json").unlink()
            with self.assertRaises(FileNotFoundError):
                load_model_bundle(copy_dir, verify_checksums=True, expected_num_classes=15)

    def test_missing_mandatory_manifest_hash_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            copy_dir = Path(td) / "model_bundle_v1"
            shutil.copytree(BUNDLE_DIR, copy_dir)
            man_path = copy_dir / "manifest.json"
            man = json.loads(man_path.read_text(encoding="utf-8"))
            del man["file_sha256"]["model.pt"]
            man_path.write_text(json.dumps(man), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_model_bundle(copy_dir, verify_checksums=True, expected_num_classes=15)

    def test_invalid_policy_and_config_bounds_rejected(self) -> None:
        from core.bundle import _validate_config_and_policy

        base = copy.deepcopy(self.bundle.model_config)
        bad_cases = []
        for mut in (
            lambda c: c.__setitem__("temperature", float("nan")),
            lambda c: c.__setitem__("temperature", 0.0),
            lambda c: c["abstention"].__setitem__("min_confidence", 1.5),
            lambda c: c["abstention"].__setitem__("min_confidence", -0.1),
            lambda c: c["abstention"].__setitem__("policy_approved", "yes"),
            lambda c: c["preprocess"]["std"].__setitem__(0, 0.0),
        ):
            cand = copy.deepcopy(base)
            mut(cand)
            bad_cases.append(cand)
        for bad in bad_cases:
            with self.assertRaises(ValueError):
                _validate_config_and_policy(bad)

    def test_recommendations_no_forbidden_terms_and_draft_gate(self) -> None:
        self.assertEqual(find_forbidden_terms(self.bundle.recommendations_kb), [])
        cls0 = self.bundle.class_names[0]
        entry, status = get_reviewed_guidance(self.bundle.recommendations_kb, cls0, accepted=True, require_approved=True)
        self.assertIsNone(entry)
        self.assertEqual(status, "PENDING_EXPERT_REVIEW")

        approved_kb = copy.deepcopy(self.bundle.recommendations_kb)
        approved_kb[cls0]["review_status"] = "approved"
        entry_ok, status_ok = get_reviewed_guidance(approved_kb, cls0, accepted=True, require_approved=True)
        self.assertIsNotNone(entry_ok)
        self.assertEqual(status_ok, "APPROVED")


if __name__ == "__main__":
    unittest.main()
