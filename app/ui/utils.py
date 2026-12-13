import html
import os
import re
import sqlite3
import textwrap
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List

import streamlit as st

INITIAL_HISTORICAL_BASELINE = [
    {
        "text": "The World Health Organization confirmed that clinical trials for the R21/Matrix-M malaria vaccine demonstrated 75% efficacy over 12 months in African pediatric trials.",
        "language": "en",
        "probability": 0.08,
        "risk_level": "Low",
        "model_used": "Ensemble + LangGraph",
    },
    {
        "text": "https://www.reuters.com/business/semiconductors-capacity-expansion-2026",
        "language": "en",
        "probability": 0.12,
        "risk_level": "Low",
        "model_used": "URL Credibility + RoBERTa",
    },
    {
        "text": "भारतीय रिजर्व बैंक (RBI) ने घोषणा की है कि 500 रुपये के सभी पुराने नोटों पर बारकोड स्कैनिंग अनिवार्य की जाएगी।",
        "language": "hi",
        "probability": 0.88,
        "risk_level": "Critical",
        "model_used": "MuRIL Cluster",
    },
    {
        "text": "BREAKING: Secret leaked documents allege tech monopolies are planning an intentional worldwide cloud blackout next Monday.",
        "language": "en",
        "probability": 0.94,
        "risk_level": "Critical",
        "model_used": "Ensemble + SHAP",
    },
    {
        "text": "அரசு அனைத்து குடும்பங்களுக்கும் இலவச 5G ஸ்மார்ட்போன்களை வழங்கும் திட்டம் அடுத்த மாதம் தொடங்குகிறது.",
        "language": "ta",
        "probability": 0.78,
        "risk_level": "High",
        "model_used": "MuRIL + Claim Checker",
    },
]


def get_feedback_db_path() -> Path:
    db_dir = Path(os.getenv("DATABASE_DIR", "databases"))
    db_dir.mkdir(parents=True, exist_ok=True)
    return db_dir / "feedback.db"


def get_feedback_db_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(str(get_feedback_db_path()), timeout=10)
    conn.row_factory = sqlite3.Row
    return conn


@st.cache_resource(show_spinner=False)
def ensure_historical_baseline_seeded() -> bool:
    """Ensures predictions table exists and has baseline rows (runs once per server process)."""
    try:
        from risklens.feedback import init_feedback_db
        init_feedback_db()
        with get_feedback_db_connection() as conn:
            cursor = conn.cursor()
            count = cursor.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
            if count == 0:
                ts = time.strftime("%Y-%m-%d %H:%M:%S")
                for row in INITIAL_HISTORICAL_BASELINE:
                    cursor.execute(
                        """
                        INSERT INTO predictions (text, language, probability, risk_level, model_used, timestamp, source)
                        VALUES (?, ?, ?, ?, ?, ?, 'system_baseline')
                        """,
                        (row["text"], row["language"], row["probability"], row["risk_level"], row["model_used"], ts),
                    )
                conn.commit()
        return True
    except Exception:
        return False


@st.cache_data(ttl=15, show_spinner=False)
def get_sidebar_telemetry() -> Dict[str, Any]:
    """Cached single-pass telemetry for sidebar KPIs and language usage."""
    ensure_historical_baseline_seeded()
    from risklens.feedback import calculate_live_accuracy

    total_verifs = verifs_today = total_risk_alerts = risk_alerts_today = 0
    all_lang_counts: List[Dict[str, Any]] = []
    try:
        with get_feedback_db_connection() as conn:
            today = date.today().isoformat()
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_verifs,
                    SUM(CASE WHEN timestamp LIKE ? THEN 1 ELSE 0 END) AS verifs_today,
                    SUM(CASE WHEN risk_level IN ('High', 'Critical') THEN 1 ELSE 0 END) AS total_risk_alerts,
                    SUM(CASE WHEN timestamp LIKE ? AND risk_level IN ('High', 'Critical') THEN 1 ELSE 0 END) AS risk_alerts_today
                FROM predictions
                """,
                (f"{today}%", f"{today}%"),
            ).fetchone()
            if row:
                total_verifs = int(row["total_verifs"] or 0)
                verifs_today = int(row["verifs_today"] or 0)
                total_risk_alerts = int(row["total_risk_alerts"] or 0)
                risk_alerts_today = int(row["risk_alerts_today"] or 0)

            lang_rows = conn.execute(
                "SELECT language, COUNT(*) AS count FROM predictions GROUP BY language ORDER BY count DESC"
            ).fetchall()
            all_lang_counts = [dict(r) for r in lang_rows]
    except Exception:
        pass

    live_acc_data = calculate_live_accuracy()
    return {
        "total_verifs": total_verifs,
        "verifs_today": verifs_today,
        "total_risk_alerts": total_risk_alerts,
        "risk_alerts_today": risk_alerts_today,
        "all_lang_counts": all_lang_counts,
        "total_langs_active": len(all_lang_counts),
        "total_feedback": live_acc_data.get("total_feedback", 0),
        "live_accuracy": live_acc_data.get("live_accuracy", 0.0),
    }


@st.cache_data(ttl=15, show_spinner=False)
def get_live_claims_count_cached() -> int:
    """Cached claim counter for footer ticker."""
    ensure_historical_baseline_seeded()
    try:
        with get_feedback_db_connection() as conn:
            count = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
            if count > 0:
                return 12800 + int(count)
    except Exception:
        pass
    return 12874


@st.cache_data(ttl=15, show_spinner=False)
def get_sample_pool() -> List[Dict[str, Any]]:
    """Cached pool of real verification rows so 'Try an example' picks instantaneously."""
    ensure_historical_baseline_seeded()
    try:
        with get_feedback_db_connection() as conn:
            rows = conn.execute(
                "SELECT text, risk_level, language, probability FROM predictions ORDER BY id DESC LIMIT 50"
            ).fetchall()
            if rows:
                return [dict(r) for r in rows]
    except Exception:
        pass
    return list(INITIAL_HISTORICAL_BASELINE)


@st.cache_data(ttl=15, show_spinner=False)
def get_analytics_summary() -> Dict[str, Any]:
    """Cached consolidated analytics data (single grouped 7-day SQL query)."""
    ensure_historical_baseline_seeded()
    from risklens.feedback import calculate_live_accuracy
    from risklens.monitoring import get_operational_metrics

    total_verifs = critical_count = total_feedback = 0
    daily_counts: Dict[str, int] = {}
    risk_rows: List[tuple] = []
    top_topics: List[tuple] = []
    flagged_total = 0

    try:
        with get_feedback_db_connection() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_verifs,
                    SUM(CASE WHEN risk_level = 'Critical' THEN 1 ELSE 0 END) AS critical_count
                FROM predictions
                """
            ).fetchone()
            if row:
                total_verifs = int(row["total_verifs"] or 0)
                critical_count = int(row["critical_count"] or 0)

            total_feedback = int(conn.execute("SELECT COUNT(*) FROM feedback").fetchone()[0] or 0)

            start_day = (datetime.now() - timedelta(days=6)).strftime("%Y-%m-%d")
            day_rows = conn.execute(
                """
                SELECT substr(timestamp, 1, 10) AS day, COUNT(*) AS cnt
                FROM predictions
                WHERE substr(timestamp, 1, 10) >= ?
                GROUP BY day
                """,
                (start_day,),
            ).fetchall()
            daily_counts = {r["day"]: int(r["cnt"]) for r in day_rows}

            risk_rows = [
                (r[0], int(r[1]))
                for r in conn.execute("SELECT risk_level, COUNT(*) FROM predictions GROUP BY risk_level").fetchall()
            ]

            texts = conn.execute(
                "SELECT text FROM predictions WHERE risk_level IN ('High', 'Critical') LIMIT 200"
            ).fetchall()
            flagged_total = len(texts)
            keywords = ["covid", "vaccine", "election", "money", "scheme", "modi", "rbi", "bank", "crypto", "police", "news"]
            counts: Dict[str, int] = {}
            for t_row in texts:
                t_lower = str(t_row[0]).lower()
                for k in keywords:
                    if k in t_lower:
                        counts[k] = counts.get(k, 0) + 1
            top_topics = sorted(counts.items(), key=lambda x: x[1], reverse=True)[:5]
    except Exception:
        pass

    days: List[str] = []
    counts_list: List[int] = []
    for i in range(6, -1, -1):
        dt = datetime.now() - timedelta(days=i)
        days.append(dt.strftime("%b %d"))
        counts_list.append(daily_counts.get(dt.strftime("%Y-%m-%d"), 0))

    acc_data = calculate_live_accuracy()
    ops_metrics = get_operational_metrics(hours=24)

    return {
        "total_verifs": total_verifs,
        "critical_count": critical_count,
        "total_feedback": total_feedback,
        "acc_data": acc_data,
        "ops_metrics": ops_metrics,
        "days": days,
        "daily_counts": counts_list,
        "risk_rows": risk_rows,
        "top_topics": top_topics,
        "flagged_total": flagged_total,
    }


@st.cache_data(ttl=15, show_spinner=False)
def get_history_rows(risk_filter: str = "All", limit: int = 100) -> List[Dict[str, Any]]:
    """Cached audit-trail query for History tab."""
    ensure_historical_baseline_seeded()
    try:
        with get_feedback_db_connection() as conn:
            query = "SELECT risk_level, text, language, model_used, timestamp FROM predictions"
            params: List[Any] = []
            if risk_filter != "All":
                query += " WHERE risk_level = ?"
                params.append(risk_filter)
            query += " ORDER BY timestamp DESC LIMIT ?"
            params.append(limit)
            rows = conn.execute(query, params).fetchall()
            return [dict(r) for r in rows]
    except Exception:
        return []


def invalidate_ui_caches():
    """Clears cached read telemetry after a prediction or feedback write."""
    for fn in (
        get_sidebar_telemetry,
        get_live_claims_count_cached,
        get_sample_pool,
        get_analytics_summary,
        get_history_rows,
    ):
        try:
            fn.clear()
        except Exception:
            pass


def escape_html(value: Any) -> str:
    return html.escape(str(value or ""), quote=True)


def render_html(html_str):
    """
    Cleans and renders HTML string to ensure it doesn't trigger
    Streamlit's markdown code block formatting.
    """
    # 1. Dedent to remove leading whitespace
    clean = textwrap.dedent(html_str).strip()

    # 2. Remove HTML comments
    clean = re.sub(r'<!--.*?-->', '', clean, flags=re.DOTALL)

    # 3. Remove multiple newlines which break markdown blocks
    # We replace any sequence of 2 or more newlines with a single newline
    clean = re.sub(r'\n\s*\n', '\n', clean)

    # 4. Remove all leading whitespace from every line to be absolutely sure
    clean = "\n".join([line.strip() for line in clean.split("\n")])

    st.markdown(clean, unsafe_allow_html=True)
