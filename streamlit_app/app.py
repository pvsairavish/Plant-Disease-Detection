"""PlantGuard AI — Part 2 Streamlit Application (V1.0 Design System, 4-Page Navigation).

Pages:
  1. Detect disease (default)
  2. Disease library
  3. Model & performance
  4. Help & about

Consumes frozen model_bundle_v1 on CPU only. No training, database, or Docker required.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pandas as pd
import streamlit as st
from core.bundle import ModelBundle, load_model_bundle
from core.gradcam import generate_gradcam
from core.inference import predict_leaf_image
from core.policy import format_display_label
from core.preprocess import ACCEPTED_UPLOAD_TYPES, MAX_UPLOAD_BYTES, validate_and_decode_image
from ui.components import (
    build_summary_json,
    render_brand_header,
    render_empty_result_state,
    render_guidance_card,
    render_heatmap_legend,
    render_hero,
    render_result_panel,
)
from ui.theme import apply_design_system

st.set_page_config(
    page_title="PlantGuard AI",
    page_icon=":material/eco:",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_design_system()

APP_DIR = Path(__file__).resolve().parent
DEFAULT_BUNDLE = APP_DIR / "artifacts" / "model_bundle_v1"
BUNDLE_PATH = Path(os.environ.get("MODEL_BUNDLE_DIR", str(DEFAULT_BUNDLE)))


@st.cache_resource(show_spinner="Verifying model bundle...")
def get_bundle(path_str: str) -> ModelBundle:
    return load_model_bundle(path_str, verify_checksums=True, expected_num_classes=15)


try:
    BUNDLE = get_bundle(str(BUNDLE_PATH))
except Exception as exc:
    st.error(
        f"Unable to load verified model bundle from `{BUNDLE_PATH}`: {exc}",
        icon=":material/error:",
    )
    st.stop()


def _reset_detection_state() -> None:
    st.session_state.pop("pg_result", None)
    st.session_state.pop("pg_img_key", None)
    st.session_state.pop("pg_cam_cache", None)
    st.session_state["pg_upload_nonce"] = st.session_state.get("pg_upload_nonce", 0) + 1


# ==============================================================================
# PAGE 1: DETECT DISEASE (DEFAULT)
# ==============================================================================
def page_detect() -> None:
    render_brand_header(MODEL_PAGE)
    render_hero()

    nonce = st.session_state.get("pg_upload_nonce", 0)
    col_input, col_result = st.columns([1.0, 1.05], gap="large")

    raw_bytes: bytes | None = None
    source_label: str | None = None

    with col_input:
        st.markdown("#### :material/upload_file: Leaf image")
        uploaded = st.file_uploader(
            "Upload JPG, JPEG, or PNG (max 10 MB)",
            type=list(ACCEPTED_UPLOAD_TYPES),
            key=f"pg_uploader_{nonce}",
            help="Single leaf, plain background, diffused daylight. Metadata is stripped.",
        )

        ex_dir = BUNDLE.bundle_dir / "examples"
        sample_files = (
            sorted(p for p in ex_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"})
            if ex_dir.is_dir()
            else []
        )
        if uploaded is not None:
            raw_bytes = uploaded.getvalue()
            source_label = uploaded.name
        elif sample_files:
            sample_pick = st.selectbox(
                "Or pick a sample image",
                options=["(None)"] + [p.name for p in sample_files],
                index=0,
                key=f"pg_sample_{nonce}",
            )
            if sample_pick != "(None)":
                raw_bytes = (ex_dir / sample_pick).read_bytes()
                source_label = sample_pick

        rgb_img = None
        if raw_bytes is not None:
            rgb_img, decode_err = validate_and_decode_image(
                raw_bytes, max_bytes=MAX_UPLOAD_BYTES, allow_webp=False
            )
            if decode_err or rgb_img is None:
                st.error(decode_err or "Invalid image file. Try a clear JPG or PNG.", icon=":material/error:")
            else:
                st.image(
                    rgb_img,
                    caption=f"Preview: {source_label} ({rgb_img.size[0]}×{rgb_img.size[1]} px)",
                    width="stretch",
                )

        img_key = hashlib.sha256(raw_bytes).hexdigest()[:16] if (raw_bytes and rgb_img is not None) else None
        analyze_disabled = rgb_img is None
        if st.button(
            "Analyze leaf",
            type="primary",
            disabled=analyze_disabled,
            width="stretch",
            icon=":material/biotech:",
        ):
            if rgb_img is not None and img_key is not None:
                with st.spinner("Analyzing leaf..."):
                    st.session_state["pg_img_key"] = img_key
                    st.session_state["pg_result"] = predict_leaf_image(BUNDLE, rgb_img)

    has_result = (
        rgb_img is not None
        and img_key is not None
        and st.session_state.get("pg_img_key") == img_key
        and "pg_result" in st.session_state
    )

    with col_result:
        st.markdown("#### :material/check_circle: Screening result")
        if not has_result:
            render_empty_result_state()
        else:
            render_result_panel(st.session_state["pg_result"])

    if not has_result or rgb_img is None:
        return

    result = st.session_state["pg_result"]

    # Below results: Original & Grad-CAM side by side (cached per image/bundle/model/class)
    if result.decision.accepted and result.predicted_class is not None:
        st.markdown('<p class="pg-section-heading">Visual explanation</p>', unsafe_allow_html=True)
        cam_cache_key = (
            img_key,
            str(BUNDLE.model_config.get("bundle_version", "")),
            BUNDLE.model_name,
            result.predicted_class,
        )
        cam_cache = st.session_state.setdefault("pg_cam_cache", {})
        if cam_cache_key not in cam_cache:
            with st.spinner("Preparing Grad-CAM overlay..."):
                cam_cache[cam_cache_key] = generate_gradcam(
                    BUNDLE, rgb_img, result.predicted_class, alpha=0.45, on_model_view=True
                )
        model_crop, _heat, overlay_pil, cam_ms = cam_cache[cam_cache_key]
        c_orig, c_cam = st.columns(2, gap="medium")
        with c_orig:
            st.image(model_crop, caption="Original (224×224 model input crop)", width="stretch")
        with c_cam:
            st.image(overlay_pil, caption=f"Grad-CAM overlay ({cam_ms:.0f} ms)", width="stretch")
        render_heatmap_legend()

    render_guidance_card(result)

    st.markdown("---")
    b_reset, b_dl = st.columns([1, 1])
    with b_reset:
        st.button(
            "Analyze another image",
            type="secondary",
            icon=":material/refresh:",
            on_click=_reset_detection_state,
            width="stretch",
        )
    with b_dl:
        st.download_button(
            "Download summary (JSON)",
            data=build_summary_json(BUNDLE, result),
            file_name="plantguard_summary.json",
            mime="application/json",
            width="stretch",
        )


# ==============================================================================
# PAGE 2: DISEASE LIBRARY
# ==============================================================================
def page_library() -> None:
    render_brand_header(MODEL_PAGE)
    st.markdown("## Disease library")
    st.caption(
        "Browse all 15 supported labels grouped by crop. Only reviewed entries display "
        "care instructions; draft entries are marked pending expert review."
    )

    query = st.text_input(
        "Search supported crop or condition",
        placeholder="e.g., blight, curl, healthy, potato",
        icon=":material/search:",
    ).strip().lower()

    grouped: dict[str, list[str]] = {}
    for cname in BUNDLE.class_names:
        meta = BUNDLE.recommendations_kb.get(cname, {})
        crop = str(meta.get("crop", "Other"))
        label = format_display_label(cname)
        haystack = f"{crop} {label} {cname} {meta.get('summary', '')}".lower()
        if query and query not in haystack:
            continue
        grouped.setdefault(crop, []).append(cname)

    if not grouped:
        st.info("No supported labels match your search.", icon=":material/info:")
        return

    for crop_name in sorted(grouped.keys()):
        st.markdown(f'<p class="pg-section-heading">{crop_name}</p>', unsafe_allow_html=True)
        for cname in grouped[crop_name]:
            entry = BUNDLE.recommendations_kb.get(cname, {})
            rev = str(entry.get("review_status", "draft")).lower()
            is_approved = rev == "approved"
            badge_cls = "pg-status-success" if is_approved else "pg-status-neutral"
            badge_txt = "Reviewed" if is_approved else "Pending expert review"
            title = format_display_label(cname)
            with st.expander(title):
                st.markdown(
                    f'<span class="pg-status {badge_cls}">{badge_txt}</span>',
                    unsafe_allow_html=True,
                )
                st.write(f"**Canonical label:** `{cname}`")
                if is_approved:
                    st.write(entry.get("summary", ""))
                    if entry.get("nonchemical_care"):
                        st.markdown("**Non-chemical care**")
                        for item in entry["nonchemical_care"]:
                            st.markdown(f"- {item}")
                    if entry.get("prevention"):
                        st.markdown("**Prevention**")
                        for item in entry["prevention"]:
                            st.markdown(f"- {item}")
                else:
                    st.info(
                        "Care recommendations for this label are pending qualified expert review "
                        "and are withheld from display as treatment instructions.",
                        icon=":material/info:",
                    )


# ==============================================================================
# PAGE 3: MODEL & PERFORMANCE (99.58% DISPLAYED ONLY HERE WITH CONTEXT)
# ==============================================================================
def page_model() -> None:
    render_brand_header(None)
    st.markdown("## Model & performance")
    st.caption(
        "Recorded held-out PlantVillage benchmark metrics from the Kaggle GPU export. "
        "Studio-background test accuracy is NOT evidence of real-world field accuracy."
    )

    ms = BUNDLE.metrics_summary
    cfg = BUNDLE.model_config
    prov = cfg.get("training_provenance", {})

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("PlantVillage test top-1", f"{float(ms['top1_accuracy']):.2%}")
    m2.metric("Macro-F1", f"{float(ms['macro_f1']):.2%}")
    m3.metric("Top-3 accuracy", f"{float(ms['top3_accuracy']):.2%}")
    m4.metric("Calibrated ECE", f"{float(ms['test_ece_cal']):.4f}")

    st.caption(
        f"Held-out PlantVillage split: n = {ms['test_samples']:,} images | "
        f"Balanced accuracy: {float(ms['balanced_accuracy']):.2%} | "
        f"Brier score: {float(ms['test_brier_cal']):.4f} | "
        f"NLL: {float(ms['test_nll_cal']):.4f}"
    )

    st.markdown('<p class="pg-section-heading">Architecture &amp; calibration</p>', unsafe_allow_html=True)
    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown(
            f"- **Model:** `{BUNDLE.model_name}` (`strict=True`, CPU `weights_only=True`)\n"
            f"- **Bundle version:** `{cfg.get('bundle_version')}`\n"
            f"- **Scope:** `{prov.get('declared_scope', '15 classes / 3 crops')}`\n"
            f"- **Input transform:** `Resize({cfg['preprocess']['resize_size']}, {cfg['preprocess']['interpolation']})` "
            f"→ `CenterCrop({cfg['preprocess']['image_size']})` → ImageNet norm"
        )
    with c_right:
        abst = cfg.get("abstention", {})
        st.markdown(
            f"- **Training GPU:** `{prov.get('gpu_name', 'N/A')}` (seed `{prov.get('seed')}`)\n"
            f"- **Temperature scaling:** `T = {cfg['temperature']}`\n"
            f"- **Exported abstention cutoff:** `{abst.get('min_confidence')}` "
            f"(approved: `{abst.get('policy_approved')}`)\n"
            f"- **Kaggle CPU latency:** `p50 = {ms.get('cpu_p50_ms')} ms`, `p95 = {ms.get('cpu_p95_ms')} ms`"
        )

    st.markdown('<p class="pg-section-heading">Confusion matrix</p>', unsafe_allow_html=True)
    cm_candidates = [
        BUNDLE.bundle_dir / "confusion_matrix.png",
        BUNDLE.bundle_dir / "eval_01_confusion_matrix.png",
    ]
    cm_found = next((p for p in cm_candidates if p.is_file()), None)
    if cm_found is not None:
        st.image(cm_found, caption="Exported held-out PlantVillage confusion matrix", width="stretch")
    else:
        st.info(
            "No confusion matrix image was included inside `model_bundle_v1`. "
            "Export `part1_outputs/figures/eval_01_confusion_matrix.png` from Kaggle into "
            "`artifacts/model_bundle_v1/confusion_matrix.png` to display it here.",
            icon=":material/info:",
        )

    st.markdown('<p class="pg-section-heading">Dataset scope &amp; limitations</p>', unsafe_allow_html=True)
    for lim in ms.get("limitations", []):
        st.markdown(f"- {lim}")
    st.markdown(
        "- Exported abstention threshold (`0.10`) reflects very high studio validation accuracy; "
        "it does **not** reliably reject unsupported crops or non-leaf photographs."
    )
    st.markdown("- **External field validation:** Pending independent real-world labeled field photos.")

    with st.expander("Verified SHA-256 manifest checksums", expanded=False):
        rows = [{"File": k, "SHA-256": v} for k, v in BUNDLE.manifest.get("file_sha256", {}).items()]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


# ==============================================================================
# PAGE 4: HELP & ABOUT
# ==============================================================================
def page_help() -> None:
    render_brand_header(MODEL_PAGE)
    st.markdown("## Help & about")

    st.markdown('<p class="pg-section-heading">How to take a good leaf photo</p>', unsafe_allow_html=True)
    st.markdown(
        "- Photograph a **single leaf** filling most of the frame.\n"
        "- Use soft, natural daylight; avoid harsh flash glare and deep shadows.\n"
        "- Hold the camera steady so spots, edges, and surface textures stay sharp.\n"
        "- Use a plain contrasting background whenever possible.\n"
        "- Upload `JPG`, `JPEG`, or `PNG` files up to `10 MB`."
    )

    st.markdown('<p class="pg-section-heading">Supported crops</p>', unsafe_allow_html=True)
    st.markdown(
        "This release supports **15 classes across 3 crops only**: **Bell Pepper** (2), "
        "**Potato** (3), and **Tomato** (10). Other crops, pests outside these labels, "
        "nutrient deficiencies, and non-leaf objects are out of scope."
    )

    st.markdown('<p class="pg-section-heading">Privacy &amp; data handling</p>', unsafe_allow_html=True)
    st.markdown(
        "- No user account, database, or persistent image history is used.\n"
        "- Uploaded images remain session-local in memory; EXIF and GPS metadata are stripped after orientation correction.\n"
        "- Downloadable JSON summaries omit the uploaded image.\n"
        "- On hosted platforms (such as Streamlit Community Cloud), transient request logs are governed by the host's policy."
    )

    st.markdown('<p class="pg-section-heading">About this project</p>', unsafe_allow_html=True)
    st.markdown(
        "**PlantGuard AI** is a proposed educational interface for the "
        "*Automated Plant Disease Detection Using Deep Learning and Cloud Deployment* project. "
        "It pairs a Kaggle-trained PyTorch EfficientNet-B0 classifier (`model_bundle_v1`) with "
        "a Python-native Streamlit web app (no Docker required). It is not a certified agronomic "
        "diagnosis tool or chemical prescription service."
    )


# ==============================================================================
# NAVIGATION SETUP (EXACT 4 PAGES VIA st.navigation)
# ==============================================================================
DETECT_PAGE = st.Page(page_detect, title="Detect disease", icon=":material/biotech:", default=True)
LIBRARY_PAGE = st.Page(page_library, title="Disease library", icon=":material/search:")
MODEL_PAGE = st.Page(page_model, title="Model & performance", icon=":material/monitoring:")
HELP_PAGE = st.Page(page_help, title="Help & about", icon=":material/info:")

nav = st.navigation([DETECT_PAGE, LIBRARY_PAGE, MODEL_PAGE, HELP_PAGE])
nav.run()
