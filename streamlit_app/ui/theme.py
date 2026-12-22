"""PlantGuard AI V1.0 Emerald & Ivory design tokens and minimal accessible CSS."""

from __future__ import annotations

import streamlit as st

# Exact design tokens from specification Section 02
PRIMARY_EMERALD = "#14543D"
HOVER_EMERALD = "#10432F"
ACCENT_TEAL = "#0D766E"
IVORY_CANVAS = "#F7F8F3"
WHITE = "#FFFFFF"
INK = "#172B24"
MUTED = "#52645A"
BORDER = "#DCE5DD"
SUCCESS = "#166534"
WARNING = "#92400E"
ERROR = "#B42318"


def apply_design_system() -> None:
    """Apply calm, high-contrast, flat light-mode styling on an 8px spacing grid.

    No gradients, no glassmorphism, no excessive shadows, no fixed-width CSS.
    """
    st.markdown(
        f"""
        <style>
        html, body, .stApp {{
            font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            background-color: {IVORY_CANVAS};
            color: {INK};
            line-height: 1.5;
        }}
        .pg-header {{
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 16px;
            padding-bottom: 16px;
            margin-bottom: 24px;
            border-bottom: 1px solid {BORDER};
        }}
        .pg-brand {{
            display: flex;
            align-items: center;
            gap: 12px;
        }}
        .pg-brand-mark {{
            width: 36px;
            height: 36px;
            border-radius: 8px;
            background-color: {PRIMARY_EMERALD};
            color: {WHITE};
            display: inline-flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }}
        .pg-brand-title {{
            font-size: 20px;
            font-weight: 700;
            color: {INK};
            margin: 0;
            line-height: 1.2;
        }}
        .pg-brand-sub {{
            font-size: 13px;
            color: {MUTED};
            margin: 2px 0 0 0;
        }}
        .pg-hero {{
            margin-bottom: 24px;
        }}
        .pg-hero h1 {{
            font-size: 34px;
            font-weight: 700;
            color: {INK};
            letter-spacing: -0.02em;
            line-height: 1.2;
            margin: 0 0 8px 0;
        }}
        .pg-hero p {{
            font-size: 16px;
            font-weight: 400;
            color: {MUTED};
            margin: 0;
            line-height: 1.5;
        }}
        .pg-card {{
            background-color: {WHITE};
            border: 1px solid {BORDER};
            border-radius: 12px;
            padding: 20px 24px;
            margin-bottom: 16px;
        }}
        .pg-card h2, .pg-card h3 {{
            color: {INK};
            margin: 0 0 8px 0;
            line-height: 1.3;
        }}
        .pg-condition {{
            font-size: 24px;
            font-weight: 600;
            color: {INK};
            margin: 8px 0 4px 0;
            line-height: 1.25;
        }}
        .pg-muted {{
            color: {MUTED};
            font-size: 14px;
            margin: 0;
        }}
        .pg-caption {{
            color: {MUTED};
            font-size: 13px;
            line-height: 1.45;
            margin-top: 8px;
        }}
        .pg-status {{
            display: inline-flex;
            align-items: center;
            gap: 6px;
            font-size: 13px;
            font-weight: 600;
            padding: 4px 10px;
            border-radius: 999px;
            border: 1px solid {BORDER};
        }}
        .pg-status-success {{
            color: {SUCCESS};
            background-color: #EEF7F1;
            border-color: #B7DFC3;
        }}
        .pg-status-warning {{
            color: {WARNING};
            background-color: #FEF7EC;
            border-color: #F3D1A0;
        }}
        .pg-status-error {{
            color: {ERROR};
            background-color: #FEF2F1;
            border-color: #F5C2BD;
        }}
        .pg-status-neutral {{
            color: {MUTED};
            background-color: {IVORY_CANVAS};
            border-color: {BORDER};
        }}
        .pg-section-heading {{
            font-size: 22px;
            font-weight: 600;
            color: {INK};
            margin: 24px 0 12px 0;
            line-height: 1.3;
        }}
        .pg-legend-bar {{
            height: 8px;
            border-radius: 4px;
            border: 1px solid {BORDER};
            background: linear-gradient(90deg, #000080, #0080FF, #00FF80, #FFFF00, #FF0000);
            margin: 8px 0 4px 0;
        }}
        .pg-conf-row {{
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            margin: 12px 0 6px 0;
            font-size: 14px;
            color: {INK};
        }}
        .pg-conf-row strong {{
            font-weight: 600;
        }}
        .pg-empty {{
            background-color: {WHITE};
            border: 1px dashed {BORDER};
            border-radius: 12px;
            padding: 32px 24px;
            text-align: center;
            color: {MUTED};
            font-size: 15px;
        }}
        /* Buttons: 8px radius, >=44px touch target, visible focus */
        .stButton > button {{
            border-radius: 8px;
            min-height: 44px;
            font-weight: 600;
            font-size: 15px;
        }}
        .stButton > button[kind="primary"] {{
            background-color: {PRIMARY_EMERALD};
            border-color: {PRIMARY_EMERALD};
            color: {WHITE};
        }}
        .stButton > button[kind="primary"]:hover {{
            background-color: {HOVER_EMERALD};
            border-color: {HOVER_EMERALD};
            color: {WHITE};
        }}
        .stButton > button[kind="secondary"] {{
            background-color: {WHITE};
            border: 1px solid {BORDER};
            color: {PRIMARY_EMERALD};
        }}
        .stButton > button[kind="secondary"]:hover {{
            border-color: {PRIMARY_EMERALD};
            color: {HOVER_EMERALD};
        }}
        .stButton > button:focus-visible, a:focus-visible {{
            outline: 2px solid {ACCENT_TEAL};
            outline-offset: 2px;
        }}
        @media (max-width: 768px) {{
            .pg-hero h1 {{
                font-size: 28px;
            }}
            .pg-card {{
                padding: 16px;
            }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )
