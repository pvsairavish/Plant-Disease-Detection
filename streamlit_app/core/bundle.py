"""Strict loader, schema/bounds validator, and shared concurrency lock for model_bundle_v1."""

from __future__ import annotations

import hashlib
import json
import math
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torchvision import models

REQUIRED_PAYLOAD_FILES = (
    "model.pt",
    "model_config.json",
    "class_names.json",
    "metrics_summary.json",
    "recommendations.json",
)
REQUIRED_FILES = REQUIRED_PAYLOAD_FILES + ("manifest.json",)
REQUIRED_CONFIG_KEYS = (
    "model_name",
    "num_classes",
    "image_size",
    "preprocess",
    "temperature",
    "abstention",
)
REQUIRED_PREPROCESS_KEYS = (
    "image_size",
    "resize_size",
    "center_crop",
    "interpolation",
    "mean",
    "std",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _require_finite_float(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a numeric value, got {val!r}.")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {val!r}.")
    return fval


def _validate_config_and_policy(config: dict[str, Any]) -> None:
    missing_cfg = [k for k in REQUIRED_CONFIG_KEYS if k not in config]
    if missing_cfg:
        raise ValueError(f"model_config.json missing required keys: {missing_cfg}")

    prep = config["preprocess"]
    if not isinstance(prep, dict):
        raise ValueError("model_config.preprocess must be an object.")
    missing_prep = [k for k in REQUIRED_PREPROCESS_KEYS if k not in prep]
    if missing_prep:
        raise ValueError(f"model_config.preprocess missing required keys: {missing_prep}")

    img_size = config["image_size"]
    prep_img = prep["image_size"]
    prep_resize = prep["resize_size"]
    if isinstance(img_size, bool) or not isinstance(img_size, int) or img_size <= 0:
        raise ValueError(f"model_config.image_size must be a positive int, got {img_size!r}.")
    if isinstance(prep_img, bool) or not isinstance(prep_img, int) or prep_img != img_size:
        raise ValueError(f"preprocess.image_size ({prep_img!r}) must match image_size ({img_size!r}).")
    if isinstance(prep_resize, bool) or not isinstance(prep_resize, int) or prep_resize <= 0:
        raise ValueError(f"preprocess.resize_size must be a positive int, got {prep_resize!r}.")
    if not isinstance(prep["center_crop"], bool):
        raise ValueError("preprocess.center_crop must be a boolean.")
    if prep["center_crop"] and prep_resize < prep_img:
        raise ValueError(
            f"preprocess.resize_size ({prep_resize}) must be >= image_size ({prep_img}) when center_crop is True."
        )

    mean, std = prep["mean"], prep["std"]
    if not (isinstance(mean, list) and len(mean) == 3 and isinstance(std, list) and len(std) == 3):
        raise ValueError("preprocess.mean and preprocess.std must each be length-3 lists.")
    for idx in range(3):
        _require_finite_float(mean[idx], f"preprocess.mean[{idx}]")
        s_val = _require_finite_float(std[idx], f"preprocess.std[{idx}]")
        if s_val <= 0.0:
            raise ValueError(f"preprocess.std[{idx}] must be > 0, got {s_val}.")

    temperature = _require_finite_float(config["temperature"], "model_config.temperature")
    if temperature <= 0.0:
        raise ValueError(f"model_config.temperature must be > 0, got {temperature}.")

    abst = config["abstention"]
    if not isinstance(abst, dict):
        raise ValueError("model_config.abstention must be an object.")
    if "policy_approved" not in abst or not isinstance(abst["policy_approved"], bool):
        raise ValueError("model_config.abstention.policy_approved must be a boolean.")
    min_conf = abst.get("min_confidence")
    if min_conf is not None:
        mc_val = _require_finite_float(min_conf, "abstention.min_confidence")
        if not (0.0 <= mc_val <= 1.0):
            raise ValueError(f"abstention.min_confidence must be in [0, 1], got {mc_val}.")
    elif abst["policy_approved"]:
        raise ValueError("abstention.min_confidence cannot be None when policy_approved is True.")

    for bounded_key in ("target_max_risk", "min_coverage"):
        if bounded_key in abst and abst[bounded_key] is not None:
            bv = _require_finite_float(abst[bounded_key], f"abstention.{bounded_key}")
            if not (0.0 <= bv <= 1.0):
                raise ValueError(f"abstention.{bounded_key} must be in [0, 1], got {bv}.")


def build_classifier(model_name: str, num_classes: int, dropout: float = 0.3) -> nn.Module:
    """Reconstruct exact Kaggle architecture with pretrained=False for strict state_dict loading."""
    name = model_name.lower()
    if name == "efficientnet_b0":
        model = models.efficientnet_b0(weights=None)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(in_features, num_classes))
        return model
    if name == "mobilenet_v3_large":
        model = models.mobilenet_v3_large(weights=None)
        in_features = model.classifier[3].in_features
        model.classifier[2] = nn.Dropout(p=dropout)
        model.classifier[3] = nn.Linear(in_features, num_classes)
        return model
    if name == "resnet50":
        model = models.resnet50(weights=None)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(in_features, num_classes))
        return model
    raise ValueError(f"Unsupported architecture in model_config.json: {model_name!r}")


def get_gradcam_target_layer(model: nn.Module, model_name: str) -> nn.Module:
    name = model_name.lower()
    if name in ("efficientnet_b0", "mobilenet_v3_large"):
        return model.features[-1]  # type: ignore[attr-defined]
    if name == "resnet50":
        return model.layer4[-1]  # type: ignore[attr-defined]
    raise ValueError(f"No Grad-CAM target layer registered for: {model_name!r}")


@dataclass
class ModelBundle:
    bundle_dir: Path
    model: nn.Module
    model_name: str
    class_names: list[str]
    model_config: dict[str, Any]
    manifest: dict[str, Any]
    metrics_summary: dict[str, Any]
    recommendations_kb: dict[str, dict[str, Any]]
    recommendations_meta: dict[str, Any]
    verified_file_count: int
    # Single shared re-entrant lock protecting BOTH inference and Grad-CAM hooks on bundle.model
    model_lock: threading.RLock = field(default_factory=threading.RLock)


def load_model_bundle(
    bundle_dir: str | Path,
    verify_checksums: bool = True,
    expected_num_classes: int | None = 15,
) -> ModelBundle:
    """Validate manifest coverage, checksums, bounded policy/config, class order & state_dict."""
    bdir = Path(bundle_dir)
    if not bdir.is_dir():
        raise FileNotFoundError(f"Model bundle directory does not exist: {bdir}")

    missing = [name for name in REQUIRED_FILES if not (bdir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Model bundle missing required files: {missing}")

    manifest = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
    file_hashes = manifest.get("file_sha256", {})
    if not isinstance(file_hashes, dict) or not file_hashes:
        raise ValueError("manifest.json missing non-empty 'file_sha256' dictionary.")

    # Require SHA-256 entries for EVERY mandatory payload file (prevents omitting a tampered file!)
    missing_hashes = [req for req in REQUIRED_PAYLOAD_FILES if req not in file_hashes]
    if missing_hashes:
        raise ValueError(f"manifest.json missing checksums for mandatory payload files: {missing_hashes}")

    if verify_checksums:
        mismatches = []
        for rel, expected_sha in file_hashes.items():
            if not isinstance(expected_sha, str) or len(expected_sha) != 64:
                raise ValueError(f"manifest.json has invalid SHA-256 format for {rel!r}.")
            fpath = bdir / rel
            if not fpath.is_file():
                raise FileNotFoundError(f"Checksum-listed file missing from bundle: {rel}")
            if sha256_file(fpath) != expected_sha.lower():
                mismatches.append(rel)
        if mismatches:
            raise ValueError(f"SHA-256 verification FAILED for: {mismatches}")

    config = json.loads((bdir / "model_config.json").read_text(encoding="utf-8"))
    _validate_config_and_policy(config)

    class_names = json.loads((bdir / "class_names.json").read_text(encoding="utf-8"))
    if not isinstance(class_names, list) or not all(isinstance(c, str) and c for c in class_names):
        raise ValueError("class_names.json must be a non-empty list of strings.")
    if len(set(class_names)) != len(class_names):
        raise ValueError("class_names.json contains duplicate class names.")
    if len(class_names) != int(config["num_classes"]):
        raise ValueError(
            f"Class count mismatch: len(class_names)={len(class_names)} vs "
            f"model_config.num_classes={config['num_classes']}."
        )
    if expected_num_classes is not None and len(class_names) != expected_num_classes:
        raise ValueError(f"Expected {expected_num_classes}-class bundle, got {len(class_names)} classes.")

    metrics_summary = json.loads((bdir / "metrics_summary.json").read_text(encoding="utf-8"))
    rec_raw = json.loads((bdir / "recommendations.json").read_text(encoding="utf-8"))
    if isinstance(rec_raw, dict) and "entries" in rec_raw:
        rec_entries = dict(rec_raw["entries"])
        rec_meta = {k: v for k, v in rec_raw.items() if k != "entries"}
    else:
        rec_entries = dict(rec_raw)
        rec_meta = {}

    missing_kb = [c for c in class_names if c not in rec_entries]
    if missing_kb:
        raise ValueError(f"recommendations.json missing entries for classes: {missing_kb}")

    state = torch.load(bdir / "model.pt", map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise TypeError(f"model.pt must be a state_dict dict, got {type(state).__name__}.")

    model = build_classifier(config["model_name"], num_classes=len(class_names))
    model.load_state_dict(state, strict=True)
    model.eval()

    return ModelBundle(
        bundle_dir=bdir,
        model=model,
        model_name=str(config["model_name"]),
        class_names=class_names,
        model_config=config,
        manifest=manifest,
        metrics_summary=metrics_summary,
        recommendations_kb=rec_entries,
        recommendations_meta=rec_meta,
        verified_file_count=len(file_hashes),
    )
