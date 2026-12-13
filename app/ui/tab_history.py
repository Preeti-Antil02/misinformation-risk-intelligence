import streamlit as st
from app.ui.utils import escape_html, get_history_rows, render_html


def _set_history_filter(filter_name: str):
    st.session_state.history_filter = filter_name


def render_tab_history():
    """Renders the high-end verification history interface with cached queries and batched HTML."""
    st.markdown("<div class='page-head'><h1>History</h1><p>Audit trail of all system verifications and risk assessments.</p></div>", unsafe_allow_html=True)

    if "history_filter" not in st.session_state:
        st.session_state.history_filter = "All"

    # 1. Filter Chips (use on_click callback — zero redundant st.rerun)
    filters = ["All", "Critical", "High", "Moderate", "Low"]
    cols = st.columns(len(filters))
    for i, f in enumerate(filters):
        with cols[i]:
            is_active = st.session_state.history_filter == f
            st.button(
                f,
                key=f"filter_{f}",
                use_container_width=True,
                type="primary" if is_active else "secondary",
                on_click=_set_history_filter,
                args=(f,),
            )

    # 2. Fetch Cached History
    rows = get_history_rows(st.session_state.history_filter, limit=100)

    # 3. Single Batched Table Render
    if not rows:
        body_html = "<div style='padding: 80px; text-align: center; color: var(--text-faint); font-family:var(--font-display);'>No real verification records found in the database.</div>"
    else:
        row_chunks = []
        for row in rows:
            risk_raw = str(row.get("risk_level", "Moderate"))
            risk_cls = risk_raw.lower()
            if risk_cls not in ("critical", "high", "moderate", "low"):
                risk_cls = "moderate"
            claim_text = escape_html(row.get("text", ""))
            lang_text = escape_html(str(row.get("language", "en")).upper())
            model_parts = str(row.get("model_used", "Ensemble")).split()
            model_text = escape_html(model_parts[-1] if model_parts else "Ensemble")
            ts_str = str(row.get("timestamp", ""))
            time_text = escape_html(ts_str[11:16] if len(ts_str) >= 16 else ts_str)
            row_chunks.append(
                f'<div class="h-row" style="display:grid; grid-template-columns:90px 1fr 110px 130px 90px; align-items:center; padding:14px 20px; border-bottom:1px solid var(--border); gap:12px;">'
                f'<span class="h-badge {risk_cls}" style="display:inline-flex; align-items:center; gap:5px; padding:4px 10px; border-radius:8px; font-size:11px; font-weight:700; width:fit-content; background:var(--{risk_cls}-soft); color:var(--{risk_cls});">{escape_html(risk_raw)}</span>'
                f'<span class="h-text" style="font-size:13px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; color:var(--text);">{claim_text}</span>'
                f'<span class="h-lang" style="font-size:12px; color:var(--text-muted);">{lang_text}</span>'
                f'<span class="h-lang" style="font-size:12px; color:var(--text-muted); font-weight:600;">{model_text}</span>'
                f'<span class="h-time" style="font-size:11.5px; color:var(--text-faint); font-family:\'JetBrains Mono\',monospace;">{time_text}</span>'
                f'</div>'
            )
        body_html = "".join(row_chunks)

    table_html = f"""
        <div class='card history-table' style='border-radius:var(--radius-lg); overflow:hidden; padding:0; margin-top:12px;'>
            <div class='h-row head' style='display:grid; grid-template-columns:90px 1fr 110px 130px 90px; align-items:center; padding:14px 20px; background:var(--surface-alt); font-size:11px; font-weight:700; text-transform:uppercase; letter-spacing:.04em; color:var(--text-muted); gap:12px;'>
                <span>Risk</span>
                <span>Claim / text</span>
                <span>Language</span>
                <span>Model</span>
                <span>Time</span>
            </div>
            {body_html}
        </div>
    """
    render_html(table_html)
