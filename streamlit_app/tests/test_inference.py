"""Kaggle-to-Streamlit parity, preprocessing, negative-case, policy, and Grad-CAM tests."""

from __future__ import annotations

import copy
import io
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from core.bundle import get_gradcam_target_layer, load_model_bundle
from core.gradcam import generate_gradcam, map_cam_to_original
from core.inference import predict_leaf_image
from core.preprocess import (
    MAX_UPLOAD_BYTES,
    compute_model_view_and_crop_box,
    preprocess_for_model,
    validate_and_decode_image,
)

BUNDLE_DIR = APP_ROOT / "artifacts" / "model_bundle_v1"


def _png_bytes(size=(256, 256), color=(60, 140, 60), pattern: bool = True) -> bytes:
    img = Image.new("RGB", size, color)
    if pattern:
        d = ImageDraw.Draw(img)
        for i in range(0, size[0], 16):
            d.line((i, 0, size[0] - i, size[1]), fill=(20, 70, 20), width=3)
            d.rectangle((i, i // 2, i + 12, i // 2 + 12), fill=(150, 100, 40))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class TestInferenceAndGradCAM(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bundle = load_model_bundle(BUNDLE_DIR, verify_checksums=True, expected_num_classes=15)

    def test_kaggle_parity_all_6_reference_samples(self) -> None:
        refs = json.loads((BUNDLE_DIR / "examples" / "parity_reference.json").read_text(encoding="utf-8"))
        self.assertEqual(len(refs), 6)
        temp = float(self.bundle.model_config["temperature"])
        max_prob_diff = 0.0
        max_logit_diff = 0.0
        for ref in refs:
            raw = (BUNDLE_DIR / "examples" / ref["filename"]).read_bytes()
            img, err = validate_and_decode_image(raw)
            self.assertIsNone(err)
            assert img is not None
            x = preprocess_for_model(img, self.bundle.model_config["preprocess"])
            with torch.inference_mode():
                logits = self.bundle.model(x).numpy()[0]
                probs = torch.softmax(torch.from_numpy(logits) / temp, dim=0).numpy()
            pred_cls = self.bundle.class_names[int(probs.argmax())]
            self.assertEqual(pred_cls, ref["expected_pred_class"])
            max_prob_diff = max(max_prob_diff, abs(float(probs.max()) - float(ref["expected_pred_prob"])))
            max_logit_diff = max(max_logit_diff, float(np.max(np.abs(logits - np.asarray(ref["expected_logits"])))))
        print(f"Parity OK | max_logit_diff={max_logit_diff:.2e} | max_prob_diff={max_prob_diff:.2e}")
        self.assertLess(max_prob_diff, 1e-3)
        self.assertLess(max_logit_diff, 1e-2)

    def test_repeated_inference_is_deterministic(self) -> None:
        raw = sorted((BUNDLE_DIR / "examples").glob("*.JPG"))[0].read_bytes()
        img, _ = validate_and_decode_image(raw)
        assert img is not None
        r1 = predict_leaf_image(self.bundle, img)
        r2 = predict_leaf_image(self.bundle, img)
        self.assertEqual(r1.predicted_class, r2.predicted_class)
        self.assertAlmostEqual(r1.top1_score or 0.0, r2.top1_score or 0.0, places=7)

    def test_invalid_corrupt_oversized_and_webp_rejected(self) -> None:
        for bad in (b"", b"not an image", b"RIFF1234WEBPxxxx"):
            img, err = validate_and_decode_image(bad, allow_webp=False)
            self.assertIsNone(img)
            self.assertIsNotNone(err)
        big_img, big_err = validate_and_decode_image(b"\xff\xd8\xff" + b"0" * (MAX_UPLOAD_BYTES + 1))
        self.assertIsNone(big_img)
        self.assertIn("limit", (big_err or "").lower())

    def test_low_quality_and_tiny_images_fail_closed(self) -> None:
        blank, _ = validate_and_decode_image(_png_bytes(color=(128, 128, 128), pattern=False))
        assert blank is not None
        r_blank = predict_leaf_image(self.bundle, blank)
        self.assertFalse(r_blank.decision.accepted)
        self.assertEqual(r_blank.decision.status, "LOW_QUALITY")
        self.assertIsNone(r_blank.guidance)

        tiny, _ = validate_and_decode_image(_png_bytes(size=(48, 48)))
        assert tiny is not None
        r_tiny = predict_leaf_image(self.bundle, tiny)
        self.assertFalse(r_tiny.decision.accepted)
        self.assertIsNone(r_tiny.guidance)

    def test_unapproved_policy_fails_closed(self) -> None:
        b2 = copy.copy(self.bundle)
        cfg2 = copy.deepcopy(self.bundle.model_config)
        cfg2["abstention"] = {"policy_approved": False, "min_confidence": None}
        b2.model_config = cfg2
        raw = sorted((BUNDLE_DIR / "examples").glob("*.JPG"))[0].read_bytes()
        img, _ = validate_and_decode_image(raw)
        assert img is not None
        res = predict_leaf_image(b2, img)
        self.assertFalse(res.decision.accepted)
        self.assertEqual(res.decision.status, "POLICY_UNAPPROVED")
        self.assertIsNone(res.guidance)

    def test_gradcam_alignment_nonsquare_and_hook_cleanup(self) -> None:
        spec = self.bundle.model_config["preprocess"]
        wide = Image.new("RGB", (400, 200), (60, 140, 60))
        mv, (x0, y0, x1, y1) = compute_model_view_and_crop_box(wide, spec)
        self.assertEqual(mv.size, (224, 224))
        self.assertGreater(x0, 50)
        self.assertLess(x1, 350)
        mapped = map_cam_to_original(np.ones((7, 7), dtype=np.float32), (400, 200), (x0, y0, x1, y1))
        self.assertEqual(float(mapped[:, :x0].max()), 0.0)
        self.assertEqual(float(mapped[:, x1:].max()), 0.0)

        img, _ = validate_and_decode_image(_png_bytes(size=(360, 240)))
        assert img is not None
        cls0 = self.bundle.class_names[0]
        base_mv, heat_mv, over_mv, _ = generate_gradcam(self.bundle, img, cls0, on_model_view=True)
        self.assertEqual(base_mv.size, (224, 224))
        self.assertEqual(heat_mv.size, (224, 224))
        self.assertEqual(over_mv.size, (224, 224))
        base_o, heat_o, over_o, _ = generate_gradcam(self.bundle, img, cls0, on_model_view=False)
        self.assertEqual(base_o.size, img.size)
        self.assertEqual(heat_o.size, img.size)
        self.assertEqual(over_o.size, img.size)

        layer = get_gradcam_target_layer(self.bundle.model, self.bundle.model_name)
        self.assertEqual(len(layer._forward_hooks), 0)
        self.assertEqual(len(layer._backward_hooks), 0)

    def test_concurrent_inference_and_gradcam_share_lock_safely(self) -> None:
        from concurrent.futures import ThreadPoolExecutor

        sample_paths = sorted((BUNDLE_DIR / "examples").glob("*.JPG"))
        imgs = [validate_and_decode_image(p.read_bytes())[0] for p in sample_paths[:4]]
        assert all(im is not None for im in imgs)
        ref_preds = [predict_leaf_image(self.bundle, im).predicted_class for im in imgs]  # type: ignore[arg-type]

        def _worker(idx: int):
            im = imgs[idx % len(imgs)]
            assert im is not None
            res = predict_leaf_image(self.bundle, im)
            assert res.predicted_class == ref_preds[idx % len(imgs)]
            if res.predicted_class is not None:
                _, _, over, _ = generate_gradcam(self.bundle, im, res.predicted_class, on_model_view=True)
                assert over.size == (224, 224)
            return res.top1_score

        with ThreadPoolExecutor(max_workers=4) as pool:
            scores = list(pool.map(_worker, range(8)))
        self.assertEqual(len(scores), 8)
        self.assertTrue(all(s is not None and 0.0 <= s <= 1.0 for s in scores))
        layer = get_gradcam_target_layer(self.bundle.model, self.bundle.model_name)
        self.assertEqual(len(layer._forward_hooks), 0)
        self.assertEqual(len(layer._backward_hooks), 0)


if __name__ == "__main__":
    unittest.main()
