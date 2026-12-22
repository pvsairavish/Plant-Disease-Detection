"""End-to-end PlantGuard AI Streamlit AppTest verification (4-page nav, flow, truthfulness)."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_ROOT = Path(__file__).resolve().parent.parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))


class TestPlantGuardApp(unittest.TestCase):
    def test_detect_page_flow_and_no_unreviewed_treatment(self) -> None:
        os.environ["MODEL_BUNDLE_DIR"] = str(APP_ROOT / "artifacts" / "model_bundle_v1")
        at = AppTest.from_file(str(APP_ROOT / "app.py"), default_timeout=45)
        at.run()
        self.assertFalse(at.exception, f"Initial load exception: {at.exception}")
        self.assertEqual(len(at.error), 0)

        md_init = "\n".join(m.value for m in at.markdown)
        self.assertIn("Understand your plant's health", md_init)
        self.assertIn("Upload a clear photo of a single leaf.", md_init)
        # 99.58% MUST live only on Model & performance page, not on Detect page
        self.assertNotIn("99.58%", md_init)

        # Pick first verified Kaggle reference sample
        self.assertGreaterEqual(len(at.selectbox), 1)
        opts = [o for o in at.selectbox[0].options if o != "(None)"]
        self.assertGreaterEqual(len(opts), 1)
        at.selectbox[0].select(opts[0]).run()
        self.assertFalse(at.exception)

        # Click primary Analyze leaf button
        analyze_btns = [b for b in at.button if "Analyze leaf" in b.label]
        self.assertEqual(len(analyze_btns), 1)
        analyze_btns[0].click().run()
        self.assertFalse(at.exception, f"Analyze exception: {at.exception}")
        self.assertEqual(len(at.error), 0)

        md_after = "\n".join(m.value for m in at.markdown)
        info_after = "\n".join(i.value for i in at.info)
        self.assertIn("Bell Pepper — Bacterial spot", md_after)
        self.assertIn("Model confidence", md_after)
        self.assertIn(
            "Warmer colors indicate regions contributing to the selected class, not disease severity.",
            md_after,
        )
        self.assertIn("pending qualified expert review", info_after.lower())

        # Click Analyze another image -> resets cleanly back to empty state
        reset_btns = [b for b in at.button if "Analyze another image" in b.label]
        self.assertEqual(len(reset_btns), 1)
        reset_btns[0].click().run()
        self.assertFalse(at.exception)
        md_reset = "\n".join(m.value for m in at.markdown)
        self.assertIn("Upload a clear photo of a single leaf.", md_reset)

    def test_no_emojis_in_ui_source(self) -> None:
        files = [APP_ROOT / "app.py", *(APP_ROOT / "ui").glob("*.py"), *(APP_ROOT / "core").glob("*.py")]
        for f in files:
            txt = f.read_text(encoding="utf-8")
            # Reject common emoji Unicode ranges
            for ch in txt:
                cp = ord(ch)
                self.assertFalse(
                    0x1F300 <= cp <= 0x1FAFF or 0x2600 <= cp <= 0x27BF,
                    f"Emoji character U+{cp:X} found in {f.name}",
                )


if __name__ == "__main__":
    unittest.main()
