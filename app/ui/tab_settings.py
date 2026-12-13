import streamlit as st


def render_tab_settings():
    """Renders the neural routing and notification settings tab."""
    st.markdown(
        "<div class='page-head'><h1>System Configuration</h1>"
        "<p>Manage regional neural routing and node alert preferences.</p></div>",
        unsafe_allow_html=True,
    )

    # 1. Intelligence Routing
    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
    st.markdown("### 🌐 Intelligence Routing Control")
    st.markdown(
        "<div style='font-size: 13px; color: var(--text-muted); margin-bottom: 20px;'>"
        "Toggle high-fidelity MuRIL transformer analysis for Indic regional flows."
        "</div>",
        unsafe_allow_html=True,
    )

    languages = {
        "hi": "Hindi Neural Cluster",
        "ta": "Tamil Neural Cluster",
        "te": "Telugu Neural Cluster",
        "bn": "Bengali Neural Cluster",
        "mr": "Marathi Neural Cluster",
    }

    cols = st.columns(2)
    for i, (code, label) in enumerate(languages.items()):
        with cols[i % 2]:
            st.toggle(label, value=True, key=f"route_{code}")

    # 2. Notifications
    st.markdown("<div style='height: 30px;'></div>", unsafe_allow_html=True)
    st.markdown("### 🔔 Node Alerts")
    st.toggle("Push high-risk critical alerts to Telegram", value=True, key="alert_high_risk_tg")
    st.toggle("Infrastructure health notifications", value=True, key="alert_infra_health")
    st.markdown(
        "<div style='font-size: 11px; color: var(--text-faint); margin-top: 10px;'>"
        "Node alerts require the Telegram bot to be active."
        "</div>",
        unsafe_allow_html=True,
    )
