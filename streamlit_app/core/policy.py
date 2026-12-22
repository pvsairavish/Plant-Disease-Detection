"""Image quality gate, export-driven abstention policy, and reviewed-guidance gate."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from PIL import Image

APPROVED_REVIEW_STATUSES = {"approved"}
FORBIDDEN_PRESCRIPTIVE_TERMS = ("fungicide xyz", "mg/l", "ml/l", "grams per liter", "spray twice weekly")


@dataclass(frozen=True)
class QualityAssessment:
    passed: bool
    issues: list[str]
    width: int
    height: int
    blur_laplacian_var: float
    brightness: float
    contrast: float


@dataclass(frozen=True)
class PolicyDecision:
    accepted: bool
    status: str  # "HEALTHY" | "POSSIBLE_DISEASE" | "ABSTAINED_LOW_CONFIDENCE" | "POLICY_UNAPPROVED" | "LOW_QUALITY"
    policy_approved: bool
    threshold: float | None
    message: str


_PRETTY_LABELS: dict[str, str] = {
    "Pepper__bell___Bacterial_spot": "Bell Pepper — Bacterial spot",
    "Pepper__bell___healthy": "Bell Pepper — Healthy",
    "Potato___Early_blight": "Potato — Early blight",
    "Potato___Late_blight": "Potato — Late blight",
    "Potato___healthy": "Potato — Healthy",
    "Tomato_Bacterial_spot": "Tomato — Bacterial spot",
    "Tomato_Early_blight": "Tomato — Early blight",
    "Tomato_Late_blight": "Tomato — Late blight",
    "Tomato_Leaf_Mold": "Tomato — Leaf mold",
    "Tomato_Septoria_leaf_spot": "Tomato — Septoria leaf spot",
    "Tomato_Spider_mites_Two_spotted_spider_mite": "Tomato — Two-spotted spider mite",
    "Tomato__Target_Spot": "Tomato — Target spot",
    "Tomato__Tomato_YellowLeaf__Curl_Virus": "Tomato — Yellow Leaf Curl Virus",
    "Tomato__Tomato_mosaic_virus": "Tomato — Mosaic virus",
    "Tomato_healthy": "Tomato — Healthy",
}


def format_display_label(class_name: str) -> str:
    if class_name in _PRETTY_LABELS:
        return _PRETTY_LABELS[class_name]
    return (
        class_name.replace("___", " — ")
        .replace("__", " — ")
        .replace("_", " ")
        .replace("  ", " ")
        .strip()
    )


def assess_image_quality(
    rgb_img: Image.Image,
    min_side: int = 96,
    min_blur_var: float = 20.0,
    min_brightness: float = 18.0,
    max_brightness: float = 242.0,
    min_contrast: float = 12.0,
) -> QualityAssessment:
    """Objective quality screen to reject tiny, blank, very blurry, or extreme-exposure images.

    Note: This is NOT an out-of-distribution / non-leaf detector.
    """
    w, h = rgb_img.size
    small = rgb_img.resize((min(256, w), min(256, h)), Image.Resampling.BILINEAR)
    arr = np.asarray(small, dtype=np.uint8)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

    blur_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(gray.mean())
    contrast = float(gray.std())

    issues: list[str] = []
    if min(w, h) < min_side:
        issues.append(f"Resolution is too small ({w}×{h}px; minimum side {min_side}px).")
    if blur_var < min_blur_var:
        issues.append(f"Image appears too blurry (sharpness {blur_var:.1f} < {min_blur_var:.0f}).")
    if brightness < min_brightness:
        issues.append(f"Image is too dark (brightness {brightness:.1f}/255).")
    elif brightness > max_brightness:
        issues.append(f"Image is overexposed (brightness {brightness:.1f}/255).")
    if contrast < min_contrast:
        issues.append(f"Image contrast is too low (std {contrast:.1f}) — looks nearly blank or uniform.")

    return QualityAssessment(
        passed=len(issues) == 0,
        issues=issues,
        width=int(w),
        height=int(h),
        blur_laplacian_var=round(blur_var, 2),
        brightness=round(brightness, 2),
        contrast=round(contrast, 2),
    )


def evaluate_prediction_policy(
    model_config: dict[str, Any],
    top1_class: str,
    top1_score: float,
    quality: QualityAssessment,
) -> PolicyDecision:
    """Evaluate exported abstention policy without silently inventing a fallback threshold."""
    abst = model_config.get("abstention", {})
    raw_thr = abst.get("min_confidence")
    approved_flag = bool(abst.get("policy_approved", False))
    policy_approved = approved_flag and (raw_thr is not None)
    threshold: float | None = float(raw_thr) if policy_approved else None

    if not quality.passed:
        return PolicyDecision(
            accepted=False,
            status="LOW_QUALITY",
            policy_approved=policy_approved,
            threshold=threshold,
            message="Image did not pass basic quality checks. Please retake a clear, focused, well-lit leaf photo.",
        )

    if not policy_approved or threshold is None:
        return PolicyDecision(
            accepted=False,
            status="POLICY_UNAPPROVED",
            policy_approved=False,
            threshold=None,
            message=(
                "The exported bundle has no approved abstention threshold. Predictions are withheld "
                "fail-closed until a validated policy is exported."
            ),
        )

    if top1_score < threshold:
        return PolicyDecision(
            accepted=False,
            status="ABSTAINED_LOW_CONFIDENCE",
            policy_approved=True,
            threshold=threshold,
            message=(
                f"Top score ({top1_score:.1%}) is below the exported abstention threshold "
                f"({threshold:.1%}). Unable to identify reliably — try a closer single-leaf photo "
                "or consult a local agricultural specialist."
            ),
        )

    is_healthy = "healthy" in top1_class.lower()
    return PolicyDecision(
        accepted=True,
        status="HEALTHY" if is_healthy else "POSSIBLE_DISEASE",
        policy_approved=True,
        threshold=threshold,
        message=(
            "No supported disease pattern detected in this photo. A healthy leaf result does not "
            "prove the entire plant is disease-free."
            if is_healthy
            else "Possible disease pattern detected (educational screening only — confirm locally "
            "before taking any management action)."
        ),
    )


def get_reviewed_guidance(
    kb: dict[str, dict[str, Any]],
    class_name: str | None,
    accepted: bool,
    require_approved: bool = True,
) -> tuple[dict[str, Any] | None, str]:
    """Return disease-specific guidance ONLY when accepted AND explicitly marked approved."""
    if not accepted or not class_name:
        return None, "SUPPRESSED_NOT_ACCEPTED"
    entry = kb.get(class_name)
    if entry is None:
        return None, "MISSING_ENTRY"
    status = str(entry.get("review_status", "")).strip().lower()
    if require_approved and status not in APPROVED_REVIEW_STATUSES:
        return None, "PENDING_EXPERT_REVIEW"
    return entry, "APPROVED"


def find_forbidden_terms(kb: dict[str, dict[str, Any]]) -> list[str]:
    hits = []
    for cls, entry in kb.items():
        blob = str(entry).lower()
        for term in FORBIDDEN_PRESCRIPTIVE_TERMS:
            if term in blob:
                hits.append(f"{cls}: {term}")
    return hits
