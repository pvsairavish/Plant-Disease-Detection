"""Thread-safe PyTorch Grad-CAM targeting final conv block with crop-accurate geometry."""

from __future__ import annotations

import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from core.bundle import ModelBundle, get_gradcam_target_layer
from core.preprocess import compute_model_view_and_crop_box, preprocess_for_model


def map_cam_to_original(
    cam: np.ndarray,
    orig_size: tuple[int, int],
    crop_box: tuple[int, int, int, int],
) -> np.ndarray:
    w, h = orig_size
    x0, y0, x1, y1 = crop_box
    canvas = np.zeros((h, w), dtype=np.float32)
    cw, ch = max(1, x1 - x0), max(1, y1 - y0)
    canvas[y0:y1, x0:x1] = cv2.resize(np.clip(cam, 0.0, 1.0), (cw, ch), interpolation=cv2.INTER_LINEAR)
    return canvas


def generate_gradcam(
    bundle: ModelBundle,
    rgb_img: Image.Image,
    target_class_name: str,
    alpha: float = 0.45,
    on_model_view: bool = True,
) -> tuple[Image.Image, Image.Image, Image.Image, float]:
    """Return (base_view_pil, heatmap_pil, overlay_pil, gradcam_ms) aligned to inference crop."""
    cls_idx = bundle.class_names.index(target_class_name)
    layer = get_gradcam_target_layer(bundle.model, bundle.model_name)
    spec = bundle.model_config["preprocess"]
    model_view, crop_box = compute_model_view_and_crop_box(rgb_img, spec)
    x = preprocess_for_model(rgb_img, spec)

    t0 = time.perf_counter()
    with bundle.model_lock:
        activations: list[torch.Tensor] = []
        gradients: list[torch.Tensor] = []

        def _fwd(_m, _i, out) -> None:
            activations.append(out.detach())

        def _bwd(_m, _gi, grad_out) -> None:
            gradients.append(grad_out[0].detach())

        hf = layer.register_forward_hook(_fwd)
        hb = layer.register_full_backward_hook(_bwd)
        try:
            bundle.model.eval()
            bundle.model.zero_grad(set_to_none=True)
            xg = x.clone().detach().requires_grad_(True)
            logits = bundle.model(xg)
            logits[0, cls_idx].backward()
            act = activations[0][0]
            grad = gradients[0][0]
            weights = grad.mean(dim=(1, 2), keepdim=True)
            cam = F.relu((weights * act).sum(dim=0)).cpu().numpy()
            cmin, cmax = float(cam.min()), float(cam.max())
            cam = ((cam - cmin) / (cmax - cmin)).astype(np.float32) if (cmax - cmin) > 1e-8 else np.zeros_like(cam, dtype=np.float32)
        finally:
            hf.remove()
            hb.remove()
            bundle.model.zero_grad(set_to_none=True)

    if on_model_view:
        mw, mh = model_view.size
        cam_view = cv2.resize(np.clip(cam, 0.0, 1.0), (mw, mh), interpolation=cv2.INTER_LINEAR)
        heat_rgb = cv2.cvtColor(cv2.applyColorMap((cam_view * 255).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
        base_np = np.asarray(model_view, dtype=np.float32)
        blended = np.clip((1.0 - alpha) * base_np + alpha * heat_rgb.astype(np.float32), 0, 255).astype(np.uint8)
        return model_view, Image.fromarray(heat_rgb), Image.fromarray(blended), round((time.perf_counter() - t0) * 1000.0, 2)

    w, h = rgb_img.size
    x0, y0, x1, y1 = crop_box
    cam_canvas = map_cam_to_original(cam, (w, h), crop_box)
    heat_rgb = cv2.cvtColor(cv2.applyColorMap((cam_canvas * 255).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    inside = np.zeros((h, w), dtype=bool)
    inside[y0:y1, x0:x1] = True
    heat_rgb[~inside] = 0
    base_np = np.asarray(rgb_img, dtype=np.float32)
    blended = base_np.copy()
    blended[~inside] = blended[~inside] * 0.42
    blended[inside] = np.clip((1.0 - alpha) * base_np[inside] + alpha * heat_rgb[inside].astype(np.float32), 0, 255)
    blended_u8 = blended.astype(np.uint8)
    if crop_box != (0, 0, w, h):
        cv2.rectangle(blended_u8, (x0, y0), (x1 - 1, y1 - 1), (255, 255, 255), thickness=2)
    return rgb_img, Image.fromarray(heat_rgb), Image.fromarray(blended_u8), round((time.perf_counter() - t0) * 1000.0, 2)
