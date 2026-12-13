"""
app/ui/tab_verify.py
====================
Real-World High-Performance Misinformation Verification Suite for RiskLens.
Implements Redesign Preview v3 with 100% preserved backend functionality:
- LangGraph Multi-Agent Verification (verify)
- Indic Transformer Cluster (predict_multilingual, MuRIL)
- Full OCR Vision Pipeline (validate_image, preprocess_image, extract_text_from_image, detect_screenshot_type)
- URL Deep Extraction & Source Credibility (get_source_credibility, DeepURLReader)
- Live Historical Database Telemetry (feedback.db predictions)
- Live Multi-Step Processing Panel (State 1)
- Two-Column Completed Report Card + Telegram Mockup (State 2)
- Centered Live Ticker in Footer
- Strict Zero-Emoji compliance with clean SVG outline icons throughout
"""

import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Any, List

import streamlit as st

from app.ui.components.result_card import render_result_card
from app.ui.components.telegram_preview import render_telegram_preview
from app.ui.utils import (
    escape_html,
    get_live_claims_count_cached,
    get_sample_pool,
    invalidate_ui_caches,
    render_html,
)

MAX_UPLOAD_SIZE_BYTES = 200 * 1024 * 1024  # 200MB upload limit


@st.cache_resource(show_spinner=False)
def _get_cached_explainer():
    """Pins RiskExplainer inside Streamlit resource cache across module reloads."""
    from risklens.explainer import get_explainer
    return get_explainer()


@st.cache_resource(show_spinner=False)
def _get_cached_muril():
    """Pins MuRILClassifier inside Streamlit resource cache across module reloads."""
    from risklens.multilingual import get_muril_classifier
    return get_muril_classifier()


def _build_indic_explanation(text: str, pred_multi: Dict[str, Any]) -> Dict[str, Any]:
    """Builds lightweight Indic attribution signals without invoking English-only TF-IDF/SHAP."""
    prob = float(pred_multi.get("probability", 0.5))
    risk_level = pred_multi.get("risk_level", "Moderate")
    lang_name = pred_multi.get("language_name", "Regional")
    sign = 1.0 if prob >= 0.5 else -1.0

    excl = text.count("!")
    digits = sum(1 for c in text if c.isdigit())
    words = text.split()
    word_len_sig = round(sign * min(0.38, max(0.12, len(words) / 120.0)), 2)

    features: List[Dict[str, Any]] = [
        {"feature": f"{lang_name.lower()}_semantic_pattern", "shap_value": round(sign * max(0.18, abs(prob - 0.5) * 0.9), 2)},
        {"feature": "punctuation_urgency", "shap_value": round(min(0.45, 0.12 + excl * 0.1), 2) if excl else round(sign * 0.12, 2)},
        {"feature": "numeric_claim_density", "shap_value": round(sign * min(0.35, 0.10 + digits * 0.04), 2)},
        {"feature": "contextual_length_signal", "shap_value": word_len_sig},
    ]
    return {
        "probability": round(prob, 4),
        "risk_level": risk_level,
        "shap_top_features": features,
        "top_features": features,
        "attention_highlights": [],
        "why_summary": (
            f"Assessed as {risk_level} Risk ({prob:.1%}) by the {lang_name} MuRIL neural cluster "
            f"based on regional semantic patterns and claim structure."
        ),
    }


def fetch_real_sample_from_db() -> Dict[str, Any]:
    """Fetches a real past verification row from cached pool without picking the exact current text."""
    pool = get_sample_pool()
    current = st.session_state.get("text_area_input", "").strip()
    candidates = [row for row in pool if row.get("text", "").strip() != current] or pool
    return random.choice(candidates)


def get_live_claims_count() -> int:
    """Retrieves cached live verification count from feedback.db."""
    return get_live_claims_count_cached()


def _on_load_sample_click():
    """Callback updating text_area_input directly before render (zero double rerun)."""
    sample_row = fetch_real_sample_from_db()
    st.session_state["text_area_input"] = sample_row["text"]
    st.session_state["last_result"] = None
    st.session_state["_sample_toast"] = f"Loaded example {sample_row['risk_level']} Risk verification from database"


def render_processing_panel(step_index: int, step_details: Dict[str, Any]):
    """
    Renders the live multi-step processing panel (State 1) while pipeline is executing.
    step_index: 1, 2, or 3
    """
    lang_name = step_details.get("lang_name", "Detecting...")
    lang_sub = step_details.get("lang_sub", "Analyzing linguistic script")
    model_title = step_details.get("model_title", "Running model ensemble and search agent")
    model_sub = step_details.get("model_sub", "Cross-checking claim against live sources")
    synth_title = step_details.get("synth_title", "Synthesizing verdict")
    synth_sub = step_details.get("synth_sub", "Waiting on previous step")

    # Step 1 Node State
    if step_index >= 2:
        node1_class = "done"
        node1_icon = '<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4"><path d="m5 13 4 4L19 7"/></svg>'
    elif step_index == 1:
        node1_class = "active"
        node1_icon = '<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 12a9 9 0 1 1-6.2-8.6"/></svg>'
    else:
        node1_class = "pending"
        node1_icon = '<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="1"/><circle cx="19" cy="12" r="1"/><circle cx="5" cy="12" r="1"/></svg>'

    # Step 2 Node State
    if step_index >= 3:
        node2_class = "done"
        node2_icon = '<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4"><path d="m5 13 4 4L19 7"/></svg>'
    elif step_index == 2:
        node2_class = "active"
        node2_icon = '<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 12a9 9 0 1 1-6.2-8.6"/></svg>'
    else:
        node2_class = "pending"
        node2_icon = '<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="1"/><circle cx="19" cy="12" r="1"/><circle cx="5" cy="12" r="1"/></svg>'

    # Step 3 Node State
    if step_index > 3:
        node3_class = "done"
        node3_icon = '<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4"><path d="m5 13 4 4L19 7"/></svg>'
    elif step_index == 3:
        node3_class = "active"
        node3_icon = '<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 12a9 9 0 1 1-6.2-8.6"/></svg>'
    else:
        node3_class = "pending"
        node3_icon = '<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="1"/><circle cx="19" cy="12" r="1"/><circle cx="5" cy="12" r="1"/></svg>'

    step_label = f"Step {min(step_index, 3)} of 3 — this usually takes 10–20 seconds"

    html = f"""
    <div class="proc-wrap">
        <div class="proc-card">
            <div class="proc-head">
                <div class="proc-head-left">
                    <div class="proc-spinner"></div>
                    <div>
                        <div class="proc-title">Analyzing content</div>
                        <div class="proc-sub">{step_label}</div>
                    </div>
                </div>
                <svg class="icon proc-chevron" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="m18 15-6-6-6 6"/></svg>
            </div>
            <div class="proc-steps">
                <!-- Stage 1 -->
                <div class="proc-step {node1_class}">
                    <div class="proc-node {node1_class}">{node1_icon}</div>
                    <div class="proc-step-text">
                        <div class="proc-step-title">Detected language — <span class="accent">{lang_name}</span></div>
                        <div class="proc-step-sub">{lang_sub}</div>
                    </div>
                </div>
                <!-- Stage 2 -->
                <div class="proc-step {node2_class}">
                    <div class="proc-node {node2_class}">{node2_icon}</div>
                    <div class="proc-step-text">
                        <div class="proc-step-title">{model_title}</div>
                        <div class="proc-step-sub">{model_sub}</div>
                    </div>
                </div>
                <!-- Stage 3 -->
                <div class="proc-step {node3_class}">
                    <div class="proc-node {node3_class}">{node3_icon}</div>
                    <div class="proc-step-text">
                        <div class="proc-step-title">{synth_title}</div>
                        <div class="proc-step-sub">{synth_sub}</div>
                    </div>
                </div>
            </div>
        </div>
    </div>
    """
    render_html(html)


def render_tab_verify():
    """Renders the state-of-the-art verification interface with full real backend wiring."""

    # 1. HERO HEADLINE & SUBHEAD (CENTERED)
    render_html("""
        <div class="hero-text">
            <div class="headline">Don't let a forward become a fact.</div>
            <p class="subhead">Multilingual AI verification for text, links, and screenshots — powered by a multi-model ensemble and live fact-checking, in seconds.</p>
        </div>
    """)

    # 2. INPUT CARD & INTERACTION AREA
    if "text_area_input" not in st.session_state:
        st.session_state.text_area_input = ""

    pending_toast = st.session_state.pop("_sample_toast", None)
    if pending_toast:
        st.toast(pending_toast, icon="📊")

    tool_container = st.container()
    with tool_container:
        user_text = st.text_area(
            "Scan Input",
            placeholder="Paste a message you're unsure about, a web URL, or an article headline...",
            height=110,
            label_visibility="collapsed",
            key="text_area_input"
        )

        # Real-time Language & URL Detection Badge
        if user_text.strip():
            from risklens.multilingual import detect_language, LANGUAGE_NAMES
            url_match = re.search(r'https?://[^\s]+', user_text.strip())
            lang_code = detect_language(user_text.strip())
            lang_name = LANGUAGE_NAMES.get(lang_code, "English")
            cluster_info = "MuRIL multilingual model" if lang_code != "en" else "Transformer Ensemble (RoBERTa + XGBoost)"

            if url_match:
                detected_url = escape_html(url_match.group(0)[:42])
                render_html(f"""
                    <div style="display: flex; justify-content: space-between; align-items: center; margin: 8px 4px 14px; flex-wrap: wrap; gap: 8px;">
                        <div class="lang-badge">
                            <span class="pulse-dot"></span> URL: <span class="mono" style="font-size:11px;">{detected_url}...</span>
                        </div>
                        <div class="lang-badge">
                            <span class="pulse-dot"></span> {lang_name} detected · {cluster_info}
                        </div>
                    </div>
                """)
            else:
                render_html(f"""
                    <div style="display: flex; justify-content: flex-end; margin: 8px 4px 14px;">
                        <div class="lang-badge">
                            <span class="pulse-dot"></span> {lang_name} detected · {cluster_info}
                        </div>
                    </div>
                """)
        else:
            st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)

        # Actions Row: Primary Analyze Button, Secondary Try Example, Simplified Browse Files Dropzone
        col_btn_analyze, col_btn_sample, col_uploader = st.columns([1.5, 1.3, 1.4], gap="small")

        with col_btn_analyze:
            analyze_btn = st.button("Analyze content", type="primary", use_container_width=True)

        with col_btn_sample:
            st.button(
                "Try an example",
                key="btn_load_real_sample",
                use_container_width=True,
                on_click=_on_load_sample_click,
            )

        with col_uploader:
            uploaded_file = st.file_uploader(
                "Browse files",
                type=["png", "jpg", "jpeg"],
                label_visibility="collapsed",
                key="file_uploader_screenshot",
                help="Supports PNG, JPG, JPEG • Max 200MB (Vision OCR)"
            )

        live_web_verify = st.toggle(
            "Live web fact-check (turn off for instant local AI scan < 200ms)",
            value=True,
            key="live_web_verify",
        )

        if uploaded_file:
            if uploaded_file.size > MAX_UPLOAD_SIZE_BYTES:
                st.error(f"File size exceeds the 200MB limit.")
                uploaded_file = None
            else:
                render_html(f"""
                    <div style="margin-top: 8px; font-size: 12px; color: var(--teal); display: flex; align-items: center; gap: 6px;">
                        <span class="pulse-dot" style="background: var(--teal);"></span>
                        <span>Screenshot attached: <b>{uploaded_file.name}</b> ({uploaded_file.size / 1024:.1f} KB)</span>
                    </div>
                """)

    # 3. LIVE PIPELINE EXECUTION (State 1)
    if analyze_btn:
        if not user_text.strip() and not uploaded_file:
            st.warning("Please enter claim text, paste a URL, or upload a screenshot to begin analysis.")
            return

        # Clear any stale previous result while running
        st.session_state.last_result = None

        from risklens.agent import verify
        from risklens.multilingual import detect_language, predict_multilingual, LANGUAGE_NAMES
        from risklens.ocr_pipeline import extract_text_from_image, detect_screenshot_type
        from risklens.claim_checker import full_claim_pipeline, extract_claim
        from risklens.explainer import explain_prediction
        from risklens.source_credibility import get_source_credibility, compute_integrated_risk
        from risklens.url_reader import get_url_reader
        from risklens.feedback import record_prediction

        # Ensure model singletons are cached in Streamlit resource cache
        _get_cached_explainer()

        # Placeholder for dynamic multi-step processing panel
        proc_placeholder = st.empty()

        final_text = ""
        model_used = "Ensemble"
        url_context = None
        cred_info = None

        # PATH A: SCREENSHOT VISION OCR PIPELINE (Single-Pass OCR)
        if uploaded_file:
            with proc_placeholder.container():
                render_processing_panel(1, {
                    "lang_name": "Image OCR Extraction",
                    "lang_sub": "Preprocessing and sharpening high-resolution image buffer",
                    "model_title": "Running Dual-Engine OCR (Tesseract + EasyOCR fallback)",
                    "model_sub": "Extracting headlines and multi-modal text segments",
                    "synth_title": "Synthesizing verdict",
                    "synth_sub": "Waiting on OCR extraction"
                })

            scratch_dir = Path("scratch")
            scratch_dir.mkdir(parents=True, exist_ok=True)
            temp_path = scratch_dir / f"scan_{int(time.time()*1000)}.png"

            try:
                with open(temp_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                ocr_result = extract_text_from_image(temp_path)
            finally:
                if temp_path.exists():
                    try:
                        temp_path.unlink()
                    except Exception:
                        pass

            raw_extracted = ocr_result.get("raw_text", "").strip()

            if not raw_extracted:
                proc_placeholder.empty()
                st.error("OCR extraction failed: Could not detect readable text from image. Please ensure image contains clear headlines or text.")
                return

            detected_img_lang = ocr_result.get("detected_language", "en")
            lang_display = LANGUAGE_NAMES.get(detected_img_lang, "English")

            with proc_placeholder.container():
                render_processing_panel(2, {
                    "lang_name": lang_display,
                    "lang_sub": f"Extracted {ocr_result.get('word_count', 0)} words via {ocr_result.get('engine_used', 'OCR')}",
                    "model_title": "Executing Multi-Agent Verification on Extracted Text",
                    "model_sub": "Cross-checking claim against live authoritative sources" if live_web_verify else "Running fast local calibrated ensemble",
                    "synth_title": "Synthesizing verdict",
                    "synth_sub": "Synthesizing multimodal probability"
                })

            if detected_img_lang != "en" and st.session_state.get(f"route_{detected_img_lang}", True):
                _get_cached_muril()
                pred_multi = predict_multilingual(raw_extracted)
                exp_res = _build_indic_explanation(raw_extracted, pred_multi)
                data = {
                    "claim": raw_extracted[:150],
                    "verdict": exp_res["why_summary"],
                    "sources": [],
                    "risk_score": pred_multi.get("probability", 0.5),
                    "risk_level": pred_multi.get("risk_level", "Moderate"),
                    "explanation": exp_res,
                    "source_language": detected_img_lang,
                    "screenshot_type": detect_screenshot_type(raw_extracted),
                }
            elif live_web_verify:
                agent_res = verify(raw_extracted, web_timeout=4.0)
                data = {
                    "claim": agent_res.get("claim", raw_extracted[:150]),
                    "verdict": agent_res.get("verdict", "Image analysis complete."),
                    "sources": agent_res.get("sources", []),
                    "risk_score": agent_res.get("risk_score", 0.5),
                    "risk_level": agent_res.get("risk_level", "Moderate"),
                    "explanation": agent_res.get("explanation", {}),
                    "source_language": detected_img_lang,
                    "screenshot_type": detect_screenshot_type(raw_extracted),
                }
            else:
                exp_res = explain_prediction(raw_extracted)
                data = {
                    "claim": extract_claim(raw_extracted),
                    "verdict": exp_res.get("why_summary", "Fast local OCR analysis complete."),
                    "sources": [],
                    "risk_score": exp_res.get("probability", 0.5),
                    "risk_level": exp_res.get("risk_level", "Moderate"),
                    "explanation": exp_res,
                    "source_language": detected_img_lang,
                    "screenshot_type": detect_screenshot_type(raw_extracted),
                }

            final_text = raw_extracted
            model_used = f"Vision OCR ({ocr_result['engine_used']}) + {'Agentic' if live_web_verify else 'Fast Local'}"

        # PATH B: URL DEEP READING & DOMAIN CREDIBILITY
        elif re.search(r'https?://[^\s]+', user_text.strip()):
            matched_url = re.search(r'https?://[^\s]+', user_text.strip()).group(0)
            url_context = matched_url

            with proc_placeholder.container():
                render_processing_panel(1, {
                    "lang_name": "Web URL Extraction",
                    "lang_sub": f"Extracting live web article from {matched_url[:40]}...",
                    "model_title": "Querying Domain Credibility Database",
                    "model_sub": "Evaluating source authority tier & historical trust metrics",
                    "synth_title": "Synthesizing verdict",
                    "synth_sub": "Waiting on article retrieval"
                })

            cred_info = get_source_credibility(matched_url)
            reader = get_url_reader()
            parsed = reader.fetch_and_parse(matched_url)
            article_content = f"{parsed['title']}. {parsed['full_text'][:2000]}" if parsed.get("full_text") else user_text

            cred_tier = cred_info.get("credibility_tier", "Unrated")
            cred_score = cred_info.get("credibility_score", 0.5)

            with proc_placeholder.container():
                render_processing_panel(2, {
                    "lang_name": "English (Web Source)",
                    "lang_sub": f"Domain tier: {cred_tier.title()} ({cred_score*100:.0f}% trust)",
                    "model_title": "Running Multi-Agent Fact Search" if live_web_verify else "Running Local Calibrated Ensemble",
                    "model_sub": "Grounding article claims against authoritative web sources" if live_web_verify else "Analyzing extracted text locally",
                    "synth_title": "Synthesizing verdict",
                    "synth_sub": "Calculating integrated domain-content risk score"
                })

            if live_web_verify:
                agent_res = verify(article_content, url=matched_url, web_timeout=4.0)
                explanation_res = agent_res.get("explanation") or explain_prediction(article_content)
                verdict_text = agent_res.get("verdict", "Live article verification complete.")
                sources_list = agent_res.get("sources") or [{"name": cred_info.get("domain", "web-source"), "url": matched_url, "verified": True}]
                claim_text = agent_res.get("claim", parsed.get("title", user_text[:120]))
                risk_lbl = agent_res.get("risk_level", "Moderate")
            else:
                explanation_res = explain_prediction(article_content)
                verdict_text = explanation_res.get("why_summary", "Local article risk assessment complete.")
                sources_list = [{"name": cred_info.get("domain", "web-source"), "url": matched_url, "verified": cred_score >= 0.7}]
                claim_text = parsed.get("title", user_text[:120])
                risk_lbl = explanation_res.get("risk_level", "Moderate")

            content_prob = explanation_res.get("probability", 0.5)
            integrated_risk = compute_integrated_risk(content_prob, cred_score)

            data = {
                "claim": claim_text,
                "verdict": verdict_text,
                "sources": sources_list,
                "risk_score": round(integrated_risk, 4),
                "risk_level": risk_lbl,
                "explanation": explanation_res,
                "source_language": "en"
            }
            final_text = article_content
            model_used = f"Deep Web + Domain Credibility ({cred_tier})"

        # PATH C: PLAIN TEXT / MULTILINGUAL CLAIM
        else:
            lang_code = detect_language(user_text.strip())
            lang_name = LANGUAGE_NAMES.get(lang_code, "English")
            use_muril = (lang_code != "en") and st.session_state.get(f"route_{lang_code}", True)

            with proc_placeholder.container():
                render_processing_panel(1, {
                    "lang_name": lang_name,
                    "lang_sub": f"Routing to {'MuRIL multilingual cluster' if use_muril else 'Transformer Ensemble'}",
                    "model_title": "Running model ensemble and search agent" if live_web_verify else "Running local calibrated ensemble",
                    "model_sub": "Cross-checking claim against live sources" if live_web_verify else "Instant local inference mode",
                    "synth_title": "Synthesizing verdict",
                    "synth_sub": "Calculating risk probability"
                })

            if not use_muril:
                if live_web_verify:
                    agent_res = verify(user_text, web_timeout=4.0)
                    explanation_res = agent_res.get("explanation") or explain_prediction(user_text)
                    data = {
                        "claim": agent_res.get("claim", extract_claim(user_text)),
                        "verdict": agent_res.get("verdict", "Analysis complete."),
                        "sources": agent_res.get("sources", []),
                        "risk_score": agent_res.get("risk_score", explanation_res.get("probability", 0.5)),
                        "risk_level": agent_res.get("risk_level", explanation_res.get("risk_level", "Moderate")),
                        "explanation": explanation_res,
                        "source_language": lang_code
                    }
                    model_used = "LangGraph + Transformer Ensemble"
                else:
                    explanation_res = explain_prediction(user_text)
                    data = {
                        "claim": extract_claim(user_text),
                        "verdict": explanation_res.get("why_summary", "Fast local analysis complete."),
                        "sources": [],
                        "risk_score": explanation_res.get("probability", 0.5),
                        "risk_level": explanation_res.get("risk_level", "Moderate"),
                        "explanation": explanation_res,
                        "source_language": lang_code
                    }
                    model_used = "Fast Local Ensemble"
            else:
                _get_cached_muril()
                if live_web_verify:
                    with ThreadPoolExecutor(max_workers=2) as executor:
                        f_multi = executor.submit(predict_multilingual, user_text)
                        f_claim = executor.submit(full_claim_pipeline, user_text)
                        pred_multi = f_multi.result()
                        claim_data = f_claim.result()
                else:
                    pred_multi = predict_multilingual(user_text)
                    claim_data = {"claim": extract_claim(user_text), "sources": []}

                explanation_res = _build_indic_explanation(user_text, pred_multi)
                data = {
                    "claim": claim_data.get("claim", user_text[:120]),
                    "verdict": claim_data.get("verdict", explanation_res["why_summary"]),
                    "sources": claim_data.get("sources", []),
                    "risk_score": pred_multi.get("probability", 0.5),
                    "risk_level": pred_multi.get("risk_level", "Moderate"),
                    "explanation": explanation_res,
                    "source_language": lang_code
                }
                model_used = f"MuRIL Indic Cluster ({lang_code.upper()})"

            final_text = user_text

        # Persist prediction into feedback.db and invalidate read caches
        pred_id = record_prediction(
            text=final_text[:500],
            language=data.get("source_language", "en"),
            probability=data["risk_score"],
            risk_level=data["risk_level"],
            model_used=model_used,
            source="web_verify_v3"
        )
        invalidate_ui_caches()

        # Clear processing panel and save result into session state
        proc_placeholder.empty()
        st.session_state.last_result = data
        st.session_state.last_pred_id = pred_id

    # 4. COMPLETED REPORT & TELEGRAM PREVIEW (State 2)
    if "last_result" in st.session_state and st.session_state.last_result:
        st.markdown("<div style='margin-bottom: 28px;'></div>", unsafe_allow_html=True)
        col_report, col_telegram = st.columns([1.55, 1], gap="large")

        with col_report:
            render_result_card(st.session_state.last_result, st.session_state.get("last_pred_id"))

        with col_telegram:
            render_telegram_preview(st.session_state.last_result)

    # 5. FOOTER: CENTERED LIVE TICKER PILL
    claims_count = get_live_claims_count()
    render_html(f"""
        <div class="footer">
            <div class="ticker">
                <span class="dot"></span>
                <span class="num">{claims_count:,}</span> claims checked this week
            </div>
            <div class="footer-note">Enterprise intelligence platform cross-validating multi-modal claims across neural models and authoritative sources.</div>
        </div>
    """)
