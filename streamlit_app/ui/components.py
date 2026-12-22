"""Reusable PlantGuard AI V1.0 UI components (Material icons only, zero emojis)."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import streamlit as st
from core.bundle import ModelBundle
from core.inference import InferenceResult

# Minimal inline SVG leaf mark matching outline Material Symbols style
_LEAF_SVG = (
    '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" '
    'stroke="currentColor" stroke-width="2" stroke-linecap="round" '
    'stroke-linejoin="round" aria-hidden="true">'
    '<path d="M11 20A7 7 0 0 1 9.8 6.1C15.5 5 17 4.48 19 2c1 2 2 4.18 2 8 '
    '0 5.5-4.78 10-10 10Z"/><path d="M2 21c0-3 1.85-5.36 5.08-6C9.5 14.52 12 13 13 12"/></svg>'
)


def render_brand_header(model_page=None) -> None:
    """Header: Leaf mark + PlantGuard AI; short subtitle; link to Model & performance."""
    col_brand, col_link = st.columns([4, 1.4], vertical_alignment="center")
    with col_brand:
        st.markdown(
            f"""
            <div class="pg-brand" role="banner">
              <span class="pg-brand-mark">{_LEAF_SVG}</span>
              <div>
                <p class="pg-brand-title">PlantGuard AI</p>
                <p class="pg-brand-sub">Bell pepper, potato &amp; tomato leaf screening</p>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_link:
        if model_page is not None:
            st.page_link(model_page, label="Model information", icon=":material/monitoring:")
    st.markdown('<div style="border-bottom:1px solid #DCE5DD; margin:12px 0 24px 0;"></div>', unsafe_allow_html=True)


def render_hero() -> None:
    st.markdown(
        """
        <div class="pg-hero">
          <h1>Understand your plant's health</h1>
          <p>
            Upload a clear, single-leaf photo of a bell pepper, potato, or tomato plant
            to screen for supported conditions with visual explanation.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_empty_result_state() -> None:
    st.markdown(
        """
        <div class="pg-empty" role="status" aria-live="polite">
          Upload a clear photo of a single leaf.
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_result_panel(result: InferenceResult) -> None:
    """Right-hand result panel: condition name, 'Model confidence' bar, semantic status + text."""
    dec = result.decision

    if dec.status == "HEALTHY":
        status_cls, status_label, icon_name = "pg-status-success", "Healthy", "check_circle"
        headline = result.display_name
        body_msg = dec.message
    elif dec.status == "POSSIBLE_DISEASE":
        status_cls, status_label, icon_name = "pg-status-warning", "Possible disease", "warning"
        headline = result.display_name
        body_msg = dec.message
    elif dec.status in ("ABSTAINED_LOW_CONFIDENCE", "POLICY_UNAPPROVED"):
        status_cls, status_label, icon_name = "pg-status-warning", "Uncertain", "warning"
        headline = "Unable to make a reliable prediction"
        body_msg = "Unable to make a reliable prediction. Try a clearer image or consult an expert."
    else:
        status_cls, status_label, icon_name = "pg-status-error", "Input issue", "error"
        headline = "Unable to assess image"
        body_msg = dec.message

    crop_text = result.crop if result.crop else "Not accepted"
    st.markdown(
        f"""
        <div class="pg-card" role="status" aria-live="polite">
          <span class="pg-status {status_cls}">{status_label}</span>
          <p class="pg-condition">{headline}</p>
          <p class="pg-muted">Crop: {crop_text} &middot; Inference: {result.latency_ms:.1f} ms</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if dec.status == "HEALTHY":
        st.success(body_msg, icon=f":material/{icon_name}:")
    elif dec.status in ("POSSIBLE_DISEASE", "ABSTAINED_LOW_CONFIDENCE", "POLICY_UNAPPROVED"):
        st.warning(body_msg, icon=f":material/{icon_name}:")
    else:
        st.error(body_msg, icon=f":material/{icon_name}:")

    if dec.accepted and result.top1_score is not None:
        st.markdown(
            f'<div class="pg-conf-row"><span><strong>Model confidence</strong></span>'
            f'<span>{result.top1_score:.1%}</span></div>',
            unsafe_allow_html=True,
        )
        st.progress(min(1.0, max(0.0, result.top1_score)))
        st.caption(
            "Model confidence is a temperature-scaled softmax score, not a guarantee of "
            "accuracy or proof that the image belongs to a supported crop."
        )

        # Show top alternatives only when useful (when runner-up >= 2% or inside expander)
        runners = result.top_k[1:]
        if runners and any(r.score >= 0.02 for r in runners):
            with st.expander("Top alternatives", expanded=False):
                for alt in runners:
                    st.write(f"{alt.display_name} — {alt.score:.1%}")


def render_heatmap_legend() -> None:
    st.markdown(
        """
        <div class="pg-legend-bar" aria-hidden="true"></div>
        <p class="pg-caption" style="margin-top:4px;">
          Warmer colors indicate regions contributing to the selected class, not disease severity.
        </p>
        """,
        unsafe_allow_html=True,
    )


def render_guidance_card(result: InferenceResult) -> None:
    """Strictly withhold unreviewed draft guidance from being shown as treatment instructions."""
    st.markdown('<p class="pg-section-heading">Guidance</p>', unsafe_allow_html=True)
    if not result.decision.accepted:
        st.info(
            "No condition-specific guidance is displayed because this image was not accepted. "
            "Try a clearer single-leaf photograph or consult an agricultural specialist.",
            icon=":material/info:",
        )
        return

    if result.guidance is None or result.guidance_status != "APPROVED":
        st.info(
            "Condition-specific recommendations are currently pending qualified expert review "
            "and are not displayed as treatment instructions. No chemical or dosage advice is "
            "provided. Consult your local agricultural extension office for verified guidance.",
            icon=":material/info:",
        )
        return

    g = result.guidance
    st.markdown(f"**{g.get('condition', result.display_name)}** — {g.get('summary', '')}")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Non-chemical care**")
        for step in g.get("nonchemical_care", []):
            st.markdown(f"- {step}")
    with c2:
        st.markdown("**Prevention**")
        for tip in g.get("prevention", []):
            st.markdown(f"- {tip}")
    if g.get("when_to_seek_expert"):
        st.caption(g["when_to_seek_expert"])
    if g.get("disclaimer"):
        st.caption(g["disclaimer"])


def build_summary_json(bundle: ModelBundle, result: InferenceResult) -> str:
    payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "product": "PlantGuard AI",
        "bundle_version": bundle.model_config.get("bundle_version"),
        "model_name": bundle.model_name,
        "image_included": False,
        "status": result.decision.status,
        "accepted": result.decision.accepted,
        "predicted_class": result.predicted_class,
        "crop": result.crop,
        "model_confidence_display_score": round(result.top1_score, 6) if result.top1_score is not None else None,
        "temperature": result.temperature,
        "policy_approved": result.decision.policy_approved,
        "abstention_threshold": result.decision.threshold,
        "top_3": [{"class_name": t.class_name, "score": round(t.score, 6)} for t in result.top_k],
        "guidance_status": result.guidance_status,
        "guidance": result.guidance if (result.decision.accepted and result.guidance_status == "APPROVED") else None,
        "limitations": result.limitations,
    }
    return json.dumps(payload, indent=2)
