"""
app.py
======
Root Entry Point for RiskLens v2.1.0.
Enterprise Intelligence Platform with lazy tab routing and low-latency architecture.
"""

import sys
from pathlib import Path

# Force the project root into sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Initialize Hardened Logging
from risklens.logging_config import setup_logging
setup_logging()

import streamlit as st

# Page Configuration
st.set_page_config(
    page_title="RiskLens — Enterprise Misinformation Intelligence",
    page_icon="https://raw.githubusercontent.com/feathericons/feather/master/icons/shield.svg",
    layout="wide",
    initial_sidebar_state="expanded",
)

from risklens import __version__ as APP_VERSION
from app.ui.utils import render_html
from app.ui.theme import inject_theme
from app.ui.sidebar import render_sidebar
from app.ui.components.telegram_popover import render_telegram_popover

TABS = ["Verify", "Analytics", "Pipeline", "History", "Settings"]


def _toggle_theme():
    is_dark = st.session_state.get("theme", "dark") == "dark"
    st.session_state.theme = "light" if is_dark else "dark"


def main():
    inject_theme()

    # 1. UNIFIED SINGLE TOP ROW: BRAND (LEFT) + THEME TOGGLE (RIGHT)
    brand_col1, brand_col2 = st.columns([7, 3])

    with brand_col1:
        render_html(f"""
            <div class="header-row-wrap">
                <div class="brand-box">
                    <div class="eyebrow">Enterprise intelligence platform</div>
                    <div class="brand-row">
                        <span class="brand-name">RiskLens</span>
                        <span class="badge">v{APP_VERSION}</span>
                    </div>
                </div>
            </div>
        """)

    with brand_col2:
        is_dark = st.session_state.get("theme", "dark") == "dark"
        t_label = "Dark Mode" if is_dark else "Light Mode"

        c_tg, c_thm = st.columns([1.1, 1.2])
        with c_tg:
            render_telegram_popover()
        with c_thm:
            st.markdown("<div class='theme-toggle-wrap' style='text-align: right; padding-top: 4px;'>", unsafe_allow_html=True)
            st.button(
                t_label,
                key="top_theme_toggle",
                help="Toggle visual color mode",
                on_click=_toggle_theme,
            )
            st.markdown("</div>", unsafe_allow_html=True)

    # 2. LAZY PILL NAVIGATION (Only the selected tab imports and executes)
    st.markdown("<div class='nav-pill-wrap'>", unsafe_allow_html=True)
    active_tab = st.radio(
        "Navigation",
        options=TABS,
        horizontal=True,
        label_visibility="collapsed",
        key="active_tab",
    )
    st.markdown("</div>", unsafe_allow_html=True)

    # 3. SIDEBAR TELEMETRY (Cached)
    render_sidebar()

    # 4. LAZY TAB RENDERING
    if active_tab == "Verify":
        from app.ui.tab_verify import render_tab_verify
        render_tab_verify()
    elif active_tab == "Analytics":
        from app.ui.tab_analytics import render_tab_analytics
        render_tab_analytics()
    elif active_tab == "Pipeline":
        from app.ui.tab_pipeline import render_tab_pipeline
        render_tab_pipeline()
    elif active_tab == "History":
        from app.ui.tab_history import render_tab_history
        render_tab_history()
    elif active_tab == "Settings":
        from app.ui.tab_settings import render_tab_settings
        render_tab_settings()


if __name__ == "__main__":
    main()
