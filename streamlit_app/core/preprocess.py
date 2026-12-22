"""Untrusted upload validation, EXIF normalization, and exact Kaggle-parity transforms."""

from __future__ import annotations

import io
from typing import Any

import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB compressed cap
MAX_DECODED_PIXELS = 25_000_000      # 25 MP decompression-bomb guard
ALLOWED_FORMATS = {"JPEG", "PNG"}    # Primary PDF requirement; WEBP accepted optionally below
ACCEPTED_UPLOAD_TYPES = ("jpg", "jpeg", "png")

Image.MAX_IMAGE_PIXELS = MAX_DECODED_PIXELS


def _has_allowed_magic(raw: bytes, allow_webp: bool = False) -> bool:
    if len(raw) < 12:
        return False
    if raw[:3] == b"\xff\xd8\xff":
        return True  # JPEG
    if raw[:8] == b"\x89PNG\r\n\x1a\n":
        return True  # PNG
    if allow_webp and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return True
    return False


def validate_and_decode_image(
    raw_bytes: bytes,
    max_bytes: int = MAX_UPLOAD_BYTES,
    max_pixels: int = MAX_DECODED_PIXELS,
    allow_webp: bool = False,
) -> tuple[Image.Image | None, str | None]:
    """Validate untrusted upload bytes, apply EXIF orientation, strip metadata, return RGB PIL."""
    if not raw_bytes:
        return None, "The uploaded file is empty."
    if len(raw_bytes) > max_bytes:
        mb = len(raw_bytes) / (1024 * 1024)
        return None, f"File exceeds the {max_bytes // (1024 * 1024)} MB limit ({mb:.1f} MB uploaded)."
    if not _has_allowed_magic(raw_bytes, allow_webp=allow_webp):
        allowed_txt = "JPG, JPEG, PNG, or WEBP" if allow_webp else "JPG, JPEG, or PNG"
        return None, f"Unsupported or corrupted file. Please upload a valid {allowed_txt} image."

    allowed = ALLOWED_FORMATS | ({"WEBP"} if allow_webp else set())
    try:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            fmt = (im.format or "").upper()
            if fmt not in allowed:
                return None, f"Unsupported image format ({fmt or 'unknown'}). Upload JPG, JPEG, or PNG."
            w, h = im.size
            if w <= 0 or h <= 0 or (w * h) > max_pixels:
                return None, f"Image dimensions ({w}×{h}px) exceed the safe decoded pixel limit."
            im.load()
            oriented = ImageOps.exif_transpose(im)
            rgb = oriented.convert("RGB")
            # Copy pixel data into a clean image buffer so EXIF/GPS/comments are stripped
            clean = Image.new("RGB", rgb.size)
            clean.paste(rgb)
            return clean, None
    except Image.DecompressionBombError:
        return None, "Image rejected by the decompression-bomb pixel safety guard."
    except (UnidentifiedImageError, OSError, ValueError):
        return None, "Could not decode image. The file appears corrupted or truncated."


def _get_interp(name: str) -> InterpolationMode:
    low = name.lower()
    if low == "bicubic":
        return InterpolationMode.BICUBIC
    return InterpolationMode.BILINEAR


def build_eval_transform(preprocess_spec: dict[str, Any]) -> transforms.Compose:
    """Reproduce exact Kaggle inference resize / crop / tensor / normalization contract."""
    img_size = int(preprocess_spec["image_size"])
    resize_size = int(preprocess_spec.get("resize_size", img_size))
    interp = _get_interp(str(preprocess_spec.get("interpolation", "bilinear")))
    mean = preprocess_spec["mean"]
    std = preprocess_spec["std"]

    ops: list[Any] = []
    if bool(preprocess_spec.get("center_crop", False)):
        ops.append(transforms.Resize(resize_size, interpolation=interp))
        ops.append(transforms.CenterCrop(img_size))
    else:
        ops.append(transforms.Resize((img_size, img_size), interpolation=interp))
    ops.append(transforms.ToTensor())
    ops.append(transforms.Normalize(mean=mean, std=std))
    return transforms.Compose(ops)


def compute_model_view_and_crop_box(
    rgb_img: Image.Image,
    preprocess_spec: dict[str, Any],
) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Return exact preprocessed PIL crop seen by the model and (x0, y0, x1, y1) in original coords."""
    w, h = rgb_img.size
    img_size = int(preprocess_spec["image_size"])
    resize_size = int(preprocess_spec.get("resize_size", img_size))
    interp = _get_interp(str(preprocess_spec.get("interpolation", "bilinear")))

    if bool(preprocess_spec.get("center_crop", False)):
        if w <= h:
            rw, rh = resize_size, int(resize_size * h / w)
        else:
            rh, rw = resize_size, int(resize_size * w / h)
        resized = TF.resize(rgb_img, resize_size, interpolation=interp)
        model_view = TF.center_crop(resized, [img_size, img_size])

        left = int(round((rw - img_size) / 2.0))
        top = int(round((rh - img_size) / 2.0))
        sx, sy = w / float(rw), h / float(rh)
        x0 = max(0, min(w - 1, int(round(left * sx))))
        y0 = max(0, min(h - 1, int(round(top * sy))))
        x1 = max(x0 + 1, min(w, int(round((left + img_size) * sx))))
        y1 = max(y0 + 1, min(h, int(round((top + img_size) * sy))))
        return model_view, (x0, y0, x1, y1)

    model_view = TF.resize(rgb_img, [img_size, img_size], interpolation=interp)
    return model_view, (0, 0, w, h)


def preprocess_for_model(rgb_img: Image.Image, preprocess_spec: dict[str, Any]) -> torch.Tensor:
    return build_eval_transform(preprocess_spec)(rgb_img).unsqueeze(0)
