"""Deterministic CPU inference with temperature scaling and policy evaluation."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import torch
from PIL import Image

from core.bundle import ModelBundle
from core.policy import (
    PolicyDecision,
    QualityAssessment,
    assess_image_quality,
    evaluate_prediction_policy,
    format_display_label,
    get_reviewed_guidance,
)
from core.preprocess import preprocess_for_model


@dataclass(frozen=True)
class TopKPrediction:
    class_name: str
    display_name: str
    score: float


@dataclass(frozen=True)
class InferenceResult:
    decision: PolicyDecision
    predicted_class: str | None
    display_name: str
    crop: str | None
    top1_score: float | None
    top_k: list[TopKPrediction]
    raw_softmax_top1: float | None
    temperature: float
    latency_ms: float
    quality: QualityAssessment
    guidance: dict[str, Any] | None
    guidance_status: str
    limitations: list[str] = field(default_factory=list)


def predict_leaf_image(bundle: ModelBundle, rgb_img: Image.Image) -> InferenceResult:
    """Run quality check, deterministic Kaggle-parity preprocessing, inference & policy gating."""
    cfg = bundle.model_config
    temp = float(cfg["temperature"])
    quality = assess_image_quality(rgb_img)

    limitations = [
        "Trained on controlled studio-background PlantVillage images (Bell Pepper, Potato, Tomato only).",
        "Softmax scores are display scores, NOT guaranteed calibrated field accuracy or OOD detection.",
        "Unsupported crops, non-leaf objects, and severe lighting/blur may still receive high scores.",
    ]
    abst_thr = cfg.get("abstention", {}).get("min_confidence")
    if abst_thr is not None and float(abst_thr) <= 0.25:
        limitations.append(
            f"Exported abstention threshold ({float(abst_thr):.0%}) is permissive because it was "
            "selected on high-accuracy lab validation data; it will not reject most unknown/non-leaf photos."
        )

    if not quality.passed:
        dec = evaluate_prediction_policy(cfg, top1_class="", top1_score=0.0, quality=quality)
        return InferenceResult(
            decision=dec,
            predicted_class=None,
            display_name="Unable to assess — low image quality",
            crop=None,
            top1_score=None,
            top_k=[],
            raw_softmax_top1=None,
            temperature=temp,
            latency_ms=0.0,
            quality=quality,
            guidance=None,
            guidance_status="SUPPRESSED_NOT_ACCEPTED",
            limitations=limitations,
        )

    t0 = time.perf_counter()
    x = preprocess_for_model(rgb_img, cfg["preprocess"])
    # Share bundle.model_lock with Grad-CAM so concurrent forward passes never fire active CAM hooks
    with bundle.model_lock, torch.inference_mode():
        bundle.model.eval()
        logits = bundle.model(x)
        raw_probs = torch.softmax(logits, dim=1)[0]
        scaled_probs = torch.softmax(logits / temp, dim=1)[0]
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    if not torch.isfinite(scaled_probs).all():
        dec = PolicyDecision(
            accepted=False,
            status="LOW_QUALITY",
            policy_approved=bool(cfg.get("abstention", {}).get("policy_approved", False)),
            threshold=float(abst_thr) if abst_thr is not None else None,
            message="Model produced non-finite output values. Please try a different image.",
        )
        return InferenceResult(
            decision=dec,
            predicted_class=None,
            display_name="Unable to assess — numerical error",
            crop=None,
            top1_score=None,
            top_k=[],
            raw_softmax_top1=None,
            temperature=temp,
            latency_ms=latency_ms,
            quality=quality,
            guidance=None,
            guidance_status="SUPPRESSED_NOT_ACCEPTED",
            limitations=limitations,
        )

    k = min(3, len(bundle.class_names))
    vals, idxs = torch.topk(scaled_probs, k=k)
    top_k = [
        TopKPrediction(
            class_name=bundle.class_names[int(i)],
            display_name=format_display_label(bundle.class_names[int(i)]),
            score=float(v),
        )
        for v, i in zip(vals.tolist(), idxs.tolist())
    ]
    best = top_k[0]
    raw_top1 = float(raw_probs[int(idxs[0])].item())
    dec = evaluate_prediction_policy(cfg, best.class_name, best.score, quality)

    kb_meta = bundle.recommendations_kb.get(best.class_name, {}) if dec.accepted else {}
    guidance, g_status = get_reviewed_guidance(
        bundle.recommendations_kb,
        best.class_name if dec.accepted else None,
        accepted=dec.accepted,
        require_approved=True,
    )

    return InferenceResult(
        decision=dec,
        predicted_class=best.class_name if dec.accepted else None,
        display_name=best.display_name if dec.accepted else "Abstained — unable to identify reliably",
        crop=str(kb_meta.get("crop")) if dec.accepted and kb_meta.get("crop") else None,
        top1_score=best.score,
        top_k=top_k,
        raw_softmax_top1=raw_top1,
        temperature=temp,
        latency_ms=latency_ms,
        quality=quality,
        guidance=guidance,
        guidance_status=g_status,
        limitations=limitations,
    )
