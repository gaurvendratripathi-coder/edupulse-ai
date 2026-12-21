import html
import io
import sqlite3
import textwrap
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
try:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas

    REPORTLAB_OK = True
except ImportError:
    REPORTLAB_OK = False


# ============================================================
# PAGE CONFIG (Must be the first Streamlit call)
# ============================================================
st.set_page_config(
    page_title="EduPulse AI • GT Analytics",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

DB_PATH = "edupulse_gt.db"
TIERS = ["Needs Support", "Average", "Good", "Excellent"]
TIER_COLORS = {
    "Needs Support": "#f43f5e",
    "Average": "#f59e0b",
    "Good": "#38bdf8",
    "Excellent": "#10b981",
}
FEATURE_COLS = [
    "attendance",
    "previous_marks",
    "study_hours",
    "assignments",
    "participation",
    "sleep_hours",
]
FEATURE_LABELS = {
    "attendance": "Attendance (%)",
    "previous_marks": "Previous Marks (%)",
    "study_hours": "Study Hours / Day",
    "assignments": "Assignments (%)",
    "participation": "Class Participation",
    "sleep_hours": "Sleep Hours / Day",
}
NAV_ITEMS = [
    ("Dashboard", "📊", "Dashboard"),
    ("Add Student", "➕", "Add Student"),
    ("AI Prediction", "✨", "AI Prediction"),
    ("Analytics", "📈", "Analytics"),
    ("Student Records", "🗂️", "Student Records"),
    ("About Project", "ℹ️", "About Project"),
]


# ============================================================
# HELPERS & CUSTOM CSS
# ============================================================
def render_html(raw: str) -> None:
    """Safely render multiline HTML without Markdown code-block indentation bugs."""
    cleaned = "\n".join(line.strip() for line in raw.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def set_page(page_name: str) -> None:
    st.session_state["active_page"] = page_name


if "active_page" not in st.session_state:
    st.session_state["active_page"] = "Dashboard"


CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

:root {
    --bg-deep: #060913;
    --bg-card: rgba(15, 23, 42, 0.58);
    --bg-card-hover: rgba(20, 30, 56, 0.78);
    --border-subtle: rgba(148, 163, 184, 0.14);
    --border-glow: rgba(56, 189, 248, 0.45);
    --accent-cyan: #38bdf8;
    --accent-indigo: #818cf8;
    --accent-emerald: #10b981;
    --accent-amber: #f59e0b;
    --accent-rose: #f43f5e;
    --text-primary: #f8fafc;
    --text-muted: #94a3b8;
}

/* Global Typography & Ambient Aurora Background */
html, body, [class*="css"], .stApp {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
    color: var(--text-primary);
}

.stApp {
    background:
        radial-gradient(circle at 12% 18%, rgba(56, 189, 248, 0.13) 0%, transparent 36%),
        radial-gradient(circle at 88% 12%, rgba(99, 102, 241, 0.14) 0%, transparent 38%),
        radial-gradient(circle at 50% 90%, rgba(16, 185, 129, 0.08) 0%, transparent 42%),
        linear-gradient(160deg, #050811 0%, #090f20 55%, #060a16 100%) !important;
    background-attachment: fixed !important;
}

/* Subtle top bar blending */
header[data-testid="stHeader"] {
    background: rgba(6, 9, 19, 0.45) !important;
    backdrop-filter: blur(12px);
}
footer { visibility: hidden; }

.block-container {
    padding-top: 2.2rem !important;
    padding-bottom: 3rem !important;
    max-width: 1400px;
}

/* Sidebar Glass Styling */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, rgba(10, 15, 30, 0.96) 0%, rgba(7, 11, 22, 0.98) 100%) !important;
    border-right: 1px solid rgba(148, 163, 184, 0.12) !important;
    box-shadow: 4px 0 32px rgba(0, 0, 0, 0.35);
}

section[data-testid="stSidebar"] .block-container {
    padding-top: 1.4rem !important;
}

/* Sidebar Buttons */
section[data-testid="stSidebar"] div.stButton > button {
    border-radius: 12px !important;
    padding: 0.62rem 1rem !important;
    font-weight: 600 !important;
    font-size: 0.92rem !important;
    text-align: left !important;
    justify-content: flex-start !important;
    transition: all 0.24s cubic-bezier(0.22, 1, 0.36, 1) !important;
    margin-bottom: 0.15rem !important;
}

section[data-testid="stSidebar"] div.stButton > button[kind="secondary"],
section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"] {
    background: rgba(30, 41, 59, 0.42) !important;
    border: 1px solid rgba(148, 163, 184, 0.12) !important;
    color: #cbd5e1 !important;
}

section[data-testid="stSidebar"] div.stButton > button[kind="secondary"]:hover,
section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"]:hover {
    background: rgba(56, 189, 248, 0.12) !important;
    border-color: rgba(56, 189, 248, 0.4) !important;
    color: #f8fafc !important;
    transform: translateX(4px);
}

section[data-testid="stSidebar"] div.stButton > button[kind="primary"],
section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] {
    background: linear-gradient(135deg, #0ea5e9 0%, #6366f1 100%) !important;
    border: 1px solid rgba(125, 211, 252, 0.55) !important;
    color: #ffffff !important;
    box-shadow: 0 8px 24px -6px rgba(14, 165, 233, 0.55), 0 0 18px rgba(99, 102, 241, 0.28) !important;
}

/* Primary Buttons inside main content */
div.stButton > button[kind="primary"],
button[data-testid="stBaseButton-primary"] {
    background: linear-gradient(135deg, #0ea5e9 0%, #6366f1 100%) !important;
    border: 1px solid rgba(125, 211, 252, 0.4) !important;
    color: #ffffff !important;
    font-weight: 600 !important;
    border-radius: 11px !important;
    box-shadow: 0 8px 20px -6px rgba(14, 165, 233, 0.48) !important;
    transition: all 0.22s ease !important;
}
div.stButton > button[kind="primary"]:hover,
button[data-testid="stBaseButton-primary"]:hover {
    transform: translateY(-2px);
    box-shadow: 0 12px 26px -6px rgba(56, 189, 248, 0.65) !important;
}

/* Brand Block */
.gt-brand {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 12px 14px;
    border-radius: 16px;
    background: linear-gradient(145deg, rgba(30, 41, 59, 0.62), rgba(15, 23, 42, 0.8));
    border: 1px solid rgba(99, 102, 241, 0.3);
    margin-bottom: 18px;
}

.gt-logo-badge {
    width: 44px;
    height: 44px;
    border-radius: 12px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 800;
    font-size: 1.05rem;
    letter-spacing: 0.04em;
    color: #ffffff;
    background: linear-gradient(135deg, #0ea5e9 0%, #6366f1 100%);
    box-shadow: 0 0 20px rgba(56, 189, 248, 0.42);
    flex-shrink: 0;
}

.gt-brand-title {
    font-size: 1.08rem;
    font-weight: 800;
    color: #f8fafc;
    line-height: 1.15;
}

.gt-brand-sub {
    font-size: 0.68rem;
    font-family: 'JetBrains Mono', monospace;
    letter-spacing: 0.12em;
    color: #38bdf8;
    margin-top: 2px;
}

/* Animated Hero Banner */
@keyframes borderGlow {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

@keyframes pulseDot {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.55; transform: scale(1.28); }
}

.hero-shell {
    padding: 1.6px;
    border-radius: 22px;
    background: linear-gradient(120deg, #38bdf8, #6366f1, #a855f7, #10b981, #38bdf8);
    background-size: 300% 300%;
    animation: borderGlow 9s ease infinite;
    box-shadow: 0 20px 45px -18px rgba(56, 189, 248, 0.35);
    margin-bottom: 1.45rem;
}

.hero-inner {
    background: radial-gradient(circle at 85% 20%, rgba(99, 102, 241, 0.22), transparent 48%),
                linear-gradient(135deg, rgba(9, 14, 28, 0.96), rgba(14, 21, 42, 0.94));
    border-radius: 20.5px;
    padding: 1.7rem 2rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 20px;
    flex-wrap: wrap;
}

.hero-left {
    display: flex;
    align-items: center;
    gap: 20px;
    flex: 1 1 520px;
}

.hero-emblem {
    width: 68px;
    height: 68px;
    border-radius: 18px;
    background: linear-gradient(145deg, rgba(56, 189, 248, 0.16), rgba(99, 102, 241, 0.24));
    border: 1.5px solid rgba(56, 189, 248, 0.55);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.55rem;
    font-weight: 800;
    color: #e0f2fe;
    box-shadow: inset 0 0 20px rgba(56, 189, 248, 0.2), 0 0 28px rgba(56, 189, 248, 0.25);
    flex-shrink: 0;
}

.hero-pill {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 4px 12px;
    border-radius: 999px;
    background: rgba(56, 189, 248, 0.12);
    border: 1px solid rgba(56, 189, 248, 0.34);
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 0.1em;
    color: #7dd3fc;
    margin-bottom: 10px;
}

.live-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #10b981;
    box-shadow: 0 0 10px #10b981;
    animation: pulseDot 2s infinite;
}

.hero-title {
    font-size: clamp(1.55rem, 2.7vw, 2.25rem);
    font-weight: 800;
    letter-spacing: -0.025em;
    line-height: 1.15;
    background: linear-gradient(95deg, #ffffff 0%, #bae6fd 52%, #a5b4fc 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0 0 6px 0;
}

.hero-desc {
    color: #94a3b8;
    font-size: 0.96rem;
    margin: 0;
}

.hero-status-box {
    text-align: right;
    padding: 12px 16px;
    border-radius: 14px;
    background: rgba(15, 23, 42, 0.7);
    border: 1px solid rgba(148, 163, 184, 0.16);
}

.hero-status-label {
    font-size: 0.7rem;
    font-family: 'JetBrains Mono', monospace;
    color: #64748b;
    letter-spacing: 0.08em;
}

.hero-status-val {
    font-size: 1.2rem;
    font-weight: 800;
    color: #10b981;
    margin-top: 2px;
}

/* Glass KPI Cards */
.kpi-card {
    background: var(--bg-card);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid var(--border-subtle);
    border-radius: 18px;
    padding: 1.15rem 1.25rem;
    position: relative;
    overflow: hidden;
    transition: all 0.28s cubic-bezier(0.22, 1, 0.36, 1);
    height: 100%;
    min-height: 128px;
}

.kpi-card::before {
    content: "";
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 2.5px;
    background: var(--card-accent, linear-gradient(90deg, #38bdf8, #6366f1));
    opacity: 0.85;
}

.kpi-card:hover {
    transform: translateY(-4px);
    background: var(--bg-card-hover);
    border-color: rgba(56, 189, 248, 0.35);
    box-shadow: 0 18px 34px -16px rgba(14, 165, 233, 0.35);
}

.kpi-label {
    font-size: 0.78rem;
    font-weight: 600;
    color: #94a3b8;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    display: flex;
    justify-content: space-between;
    align-items: center;
}

.kpi-value {
    font-size: 1.9rem;
    font-weight: 800;
    color: #f8fafc;
    margin: 8px 0 8px 0;
    letter-spacing: -0.02em;
    font-family: 'Plus Jakarta Sans', sans-serif;
}

.kpi-pill {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.73rem;
    font-weight: 600;
}
.pill-green { background: rgba(16, 185, 129, 0.16); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.32); }
.pill-blue  { background: rgba(56, 189, 248, 0.16); color: #7dd3fc; border: 1px solid rgba(56, 189, 248, 0.32); }
.pill-amber { background: rgba(245, 158, 11, 0.16); color: #fbbf24; border: 1px solid rgba(245, 158, 11, 0.32); }
.pill-rose  { background: rgba(244, 63, 94, 0.16);  color: #fb7185; border: 1px solid rgba(244, 63, 94, 0.32); }

/* Content Glass Panels */
.glass-panel {
    background: var(--bg-card);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid var(--border-subtle);
    border-radius: 18px;
    padding: 1.25rem 1.4rem;
    margin-bottom: 1rem;
    transition: border-color 0.25s ease;
}
.glass-panel:hover {
    border-color: rgba(129, 140, 248, 0.35);
}

.section-heading {
    font-size: 1.18rem;
    font-weight: 700;
    color: #f8fafc;
    margin: 0.35rem 0 0.75rem 0;
    display: flex;
    align-items: center;
    gap: 8px;
}

/* Student Row Cards (Top Performers & Watchlist) */
.student-row {
    background: rgba(15, 23, 42, 0.72);
    border: 1px solid rgba(148, 163, 184, 0.14);
    border-radius: 14px;
    padding: 12px 14px;
    margin-bottom: 10px;
    transition: all 0.22s ease;
}
.student-row:hover {
    border-color: rgba(56, 189, 248, 0.4);
    transform: translateX(3px);
}

.student-row-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    margin-bottom: 7px;
}

.student-name {
    font-weight: 700;
    color: #f1f5f9;
    font-size: 0.94rem;
}

.student-roll {
    color: #64748b;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.76rem;
}

.progress-track {
    width: 100%;
    height: 7px;
    border-radius: 999px;
    background: rgba(51, 65, 85, 0.6);
    overflow: hidden;
}

.progress-fill {
    height: 100%;
    border-radius: 999px;
    transition: width 0.5s ease;
}

/* Sidebar footer card */
.sidebar-footer {
    margin-top: 1.6rem;
    padding: 12px 14px;
    border-radius: 14px;
    background: rgba(15, 23, 42, 0.65);
    border: 1px solid rgba(148, 163, 184, 0.12);
    font-size: 0.76rem;
    color: #94a3b8;
    line-height: 1.55;
    font-family: 'JetBrains Mono', monospace;
}

/* Feature Chip */
.chip {
    display: inline-block;
    padding: 4px 10px;
    margin: 3px 4px 3px 0;
    border-radius: 8px;
    background: rgba(56, 189, 248, 0.1);
    border: 1px solid rgba(56, 189, 248, 0.25);
    color: #bae6fd;
    font-size: 0.76rem;
    font-weight: 600;
}

/* Metric override inside form/tabs */
div[data-testid="stTabs"] button[role="tab"] {
    font-weight: 600;
    color: #94a3b8;
}
div[data-testid="stTabs"] button[aria-selected="true"] {
    color: #38bdf8 !important;
}

@media (max-width: 768px) {
    .hero-inner { padding: 1.25rem; }
    .hero-status-box { text-align: left; width: 100%; }
}
</style>
"""

render_html(CUSTOM_CSS)


# ============================================================
# SCORING & DATABASE LAYER
# ============================================================
def compute_health_index(
    attendance: float,
    previous_marks: float,
    study_hours: float,
    assignments: float,
    participation: float,
    sleep_hours: float,
) -> float:
    study_norm = min((study_hours / 8.0) * 100.0, 100.0)
    sleep_score = 100.0 - min(abs(sleep_hours - 7.5) * 18.0, 60.0)
    score = (
        0.22 * attendance
        + 0.28 * previous_marks
        + 0.18 * study_norm
        + 0.16 * assignments
        + 0.10 * (participation * 10.0)
        + 0.06 * sleep_score
    )
    return round(float(np.clip(score, 0.0, 100.0)), 1)


def get_tier(health_index: float) -> str:
    if health_index < 48.0:
        return "Needs Support"
    if health_index < 66.0:
        return "Average"
    if health_index < 82.0:
        return "Good"
    return "Excellent"


def generate_study_tips(
    attendance: float,
    previous_marks: float,
    study_hours: float,
    assignments: float,
    participation: float,
    sleep_hours: float,
) -> list[str]:
    tips = []
    if attendance < 75:
        tips.append("Boost attendance above 80% — regular lectures prevent backlog gaps.")
    if previous_marks < 65:
        tips.append("Revise weak chapters weekly using active recall and past-paper drills.")
    if study_hours < 3.5:
        tips.append("Add two focused 45-minute Pomodoro study blocks daily (target 4–6 hrs).")
    if assignments < 75:
        tips.append("Prioritize on-time assignment submission; coursework gives reliable grade weight.")
    if participation < 6:
        tips.append("Ask at least one question or participate in lab discussions each week.")
    if sleep_hours < 6.0 or sleep_hours > 9.5:
        tips.append("Stabilize sleep around 7–8 hours to strengthen memory consolidation and focus.")
    if not tips:
        tips.append("Strong consistency across all indicators — shift focus to advanced mock tests and mentoring peers.")
    return tips


def init_db() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS students (
                roll_no TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                attendance REAL NOT NULL,
                previous_marks REAL NOT NULL,
                study_hours REAL NOT NULL,
                assignments REAL NOT NULL,
                participation REAL NOT NULL,
                sleep_hours REAL NOT NULL,
                health_index REAL NOT NULL,
                tier TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


def get_students_df() -> pd.DataFrame:
    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql_query("SELECT * FROM students ORDER BY created_at DESC", conn)
    return df


def upsert_student(
    roll_no: str,
    name: str,
    attendance: float,
    previous_marks: float,
    study_hours: float,
    assignments: float,
    participation: float,
    sleep_hours: float,
) -> tuple[float, str]:
    score = compute_health_index(
        attendance, previous_marks, study_hours, assignments, participation, sleep_hours
    )
    tier = get_tier(score)
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO students (
                roll_no, name, attendance, previous_marks, study_hours,
                assignments, participation, sleep_hours, health_index, tier, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(roll_no) DO UPDATE SET
                name=excluded.name,
                attendance=excluded.attendance,
                previous_marks=excluded.previous_marks,
                study_hours=excluded.study_hours,
                assignments=excluded.assignments,
                participation=excluded.participation,
                sleep_hours=excluded.sleep_hours,
                health_index=excluded.health_index,
                tier=excluded.tier,
                created_at=excluded.created_at
            """,
            (
                roll_no.strip(),
                name.strip(),
                float(attendance),
                float(previous_marks),
                float(study_hours),
                float(assignments),
                float(participation),
                float(sleep_hours),
                score,
                tier,
                now_str,
            ),
        )
        conn.commit()
    return score, tier


def delete_student(roll_no: str) -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("DELETE FROM students WHERE roll_no = ?", (roll_no,))
        conn.commit()


def seed_sample_students() -> None:
    samples = [
        ("1234", "Priyanshu Kumar", 80, 83, 5.5, 82, 7.5, 7.5),
        ("1235", "Ananya Verma", 94, 91, 7.0, 95, 9.0, 7.5),
        ("1236", "Rohan Singh", 62, 54, 2.5, 58, 5.0, 5.5),
        ("1237", "Mehak Sharma", 88, 79, 5.0, 86, 8.0, 7.0),
        ("1238", "Arjun Patel", 48, 41, 1.5, 42, 3.5, 5.0),
        ("1239", "Sneha Tiwari", 91, 88, 6.5, 92, 8.5, 8.0),
        ("1240", "Kabir Mishra", 72, 66, 3.5, 70, 6.0, 6.5),
        ("1241", "Diya Gupta", 54, 46, 2.0, 50, 4.0, 5.5),
    ]
    for rec in samples:
        upsert_student(*rec)


def clear_all_students() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("DELETE FROM students")
        conn.commit()


# ============================================================
# ML MODEL TRAINING (CACHED)
# ============================================================
@st.cache_resource
def train_ml_model():
    rng = np.random.default_rng(42)
    n = 900
    attendance = rng.uniform(35, 100, n)
    previous_marks = np.clip(0.55 * attendance + rng.normal(28, 16, n), 20, 100)
    study_hours = np.clip(0.055 * previous_marks + rng.normal(1.2, 1.8, n), 0.5, 11.0)
    assignments = np.clip(0.65 * attendance + rng.normal(24, 15, n), 20, 100)
    participation = np.clip(0.06 * attendance + rng.normal(2.2, 2.0, n), 1.0, 10.0)
    sleep_hours = np.clip(rng.normal(7.0, 1.3, n), 4.0, 10.0)

    df_syn = pd.DataFrame(
        {
            "attendance": attendance,
            "previous_marks": previous_marks,
            "study_hours": study_hours,
            "assignments": assignments,
            "participation": participation,
            "sleep_hours": sleep_hours,
        }
    )

    noisy_scores = [
        compute_health_index(a, m, s, asn, p, sl) + rng.normal(0, 3.6)
        for a, m, s, asn, p, sl in zip(
            attendance, previous_marks, study_hours, assignments, participation, sleep_hours
        )
    ]
    y = [get_tier(float(np.clip(sc, 0, 100))) for sc in noisy_scores]

    X_train, X_test, y_train, y_test = train_test_split(
        df_syn, y, test_size=0.22, random_state=42, stratify=y
    )
    model = RandomForestClassifier(
        n_estimators=220, max_depth=12, min_samples_leaf=2, random_state=42
    )
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    acc = round(accuracy_score(y_test, preds) * 100.0, 1)
    cm = confusion_matrix(y_test, preds, labels=TIERS)
    importances = (
        pd.Series(model.feature_importances_, index=[FEATURE_LABELS[c] for c in FEATURE_COLS])
        .sort_values(ascending=True)
    )
    return model, acc, cm, importances


def predict_student_tier(model, features: list[float]) -> tuple[str, dict[str, float]]:
    sample_df = pd.DataFrame([features], columns=FEATURE_COLS)
    pred = model.predict(sample_df)[0]
    raw_probs = model.predict_proba(sample_df)[0]
    prob_map = {tier: 0.0 for tier in TIERS}
    for cls, p in zip(model.classes_, raw_probs):
        prob_map[cls] = round(float(p) * 100.0, 1)
    return pred, prob_map


# ============================================================
# PDF REPORT GENERATOR
# ============================================================
def build_student_pdf(record: dict, pred_tier: str, prob_map: dict, tips: list[str]) -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    w, h = A4

    # Header banner
    c.setFillColor(colors.HexColor("#0f172a"))
    c.rect(0, h - 105, w, 105, fill=True, stroke=False)
    c.setFillColor(colors.HexColor("#38bdf8"))
    c.setFont("Helvetica-Bold", 20)
    c.drawString(42, h - 48, "EduPulse AI  |  Student Report")
    c.setFillColor(colors.HexColor("#cbd5e1"))
    c.setFont("Helvetica", 10)
    c.drawString(42, h - 70, f"GT Analytics  •  Generated: {datetime.now().strftime('%d %b %Y, %I:%M %p')}")

    # Student meta card
    y = h - 155
    c.setFillColor(colors.HexColor("#1e293b"))
    c.roundRect(42, y - 35, w - 84, 62, 8, fill=True, stroke=False)
    c.setFillColor(colors.white)
    c.setFont("Helvetica-Bold", 14)
    c.drawString(58, y + 6, f"Student: {record['name']}")
    c.setFont("Helvetica", 11)
    c.setFillColor(colors.HexColor("#94a3b8"))
    c.drawString(58, y - 16, f"Roll No: {record['roll_no']}    |    Health Index: {record['health_index']}/100")
    c.setFillColor(colors.HexColor(TIER_COLORS.get(pred_tier, "#38bdf8")))
    c.setFont("Helvetica-Bold", 13)
    c.drawRightString(w - 58, y - 4, f"Tier: {pred_tier}")

    # Indicators section
    y -= 78
    c.setFillColor(colors.HexColor("#0f172a"))
    c.setFont("Helvetica-Bold", 13)
    c.drawString(42, y, "Academic Indicators Breakdown")
    y -= 24
    c.setFont("Helvetica", 11)
    rows = [
        ("Attendance", f"{record['attendance']:.1f}%"),
        ("Previous Marks", f"{record['previous_marks']:.1f}%"),
        ("Study Hours / Day", f"{record['study_hours']:.1f} hrs"),
        ("Assignment Completion", f"{record['assignments']:.1f}%"),
        ("Class Participation", f"{record['participation']:.1f} / 10"),
        ("Sleep Hours / Day", f"{record['sleep_hours']:.1f} hrs"),
    ]
    for idx, (label, val) in enumerate(rows):
        bg = colors.HexColor("#f1f5f9") if idx % 2 == 0 else colors.white
        c.setFillColor(bg)
        c.rect(42, y - 6, w - 84, 24, fill=True, stroke=False)
        c.setFillColor(colors.HexColor("#1e293b"))
        c.drawString(56, y + 2, label)
        c.setFont("Helvetica-Bold", 11)
        c.drawRightString(w - 56, y + 2, val)
        c.setFont("Helvetica", 11)
        y -= 24

    # AI Probability Distribution
    y -= 26
    c.setFillColor(colors.HexColor("#0f172a"))
    c.setFont("Helvetica-Bold", 13)
    c.drawString(42, y, "AI Tier Confidence Probabilities")
    y -= 22
    c.setFont("Helvetica", 10.5)
    for tier in TIERS:
        pct = prob_map.get(tier, 0.0)
        c.setFillColor(colors.HexColor("#334155"))
        c.drawString(56, y, f"{tier}: {pct:.1f}%")
        c.setFillColor(colors.HexColor("#e2e8f0"))
        c.rect(220, y - 2, 290, 10, fill=True, stroke=False)
        c.setFillColor(colors.HexColor(TIER_COLORS[tier]))
        c.rect(220, y - 2, 290 * (pct / 100.0), 10, fill=True, stroke=False)
        y -= 22

    # Recommendations
    y -= 22
    c.setFillColor(colors.HexColor("#0f172a"))
    c.setFont("Helvetica-Bold", 13)
    c.drawString(42, y, "Personalized Action Plan")
    y -= 20
    c.setFont("Helvetica", 10.5)
    c.setFillColor(colors.HexColor("#334155"))
    for tip in tips:
        wrapped = textwrap.wrap(f"• {tip}", width=82)
        for line in wrapped:
            c.drawString(52, y, line)
            y -= 15
        y -= 4

    # Footer
    c.setFont("Helvetica", 9)
    c.setFillColor(colors.HexColor("#64748b"))
    c.drawCentredString(w / 2, 32, "EduPulse AI • GT Analytics Edition • Automated Student Performance Diagnostic")
    c.save()
    return buf.getvalue()


# ============================================================
# PLOTLY DARK THEME HELPERS
# ============================================================
def apply_dark_plotly(fig: go.Figure, height: int = 340) -> go.Figure:
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.32)",
        font=dict(color="#cbd5e1", family="Plus Jakarta Sans, sans-serif"),
        margin=dict(l=20, r=20, t=36, b=24),
        hoverlabel=dict(
            bgcolor="#0f172a",
            bordercolor="#38bdf8",
            font=dict(color="#f8fafc", family="Plus Jakarta Sans, sans-serif"),
        ),
    )
    return fig


def make_constellation_fig(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if not df.empty:
        marker_colors = [TIER_COLORS.get(t, "#38bdf8") for t in df["tier"]]
        fig.add_trace(
            go.Scatter3d(
                x=df["attendance"],
                y=df["previous_marks"],
                z=df["study_hours"],
                mode="markers+text",
                name="Students",
                text=df["name"].apply(lambda x: x.split()[0]),
                textposition="top center",
                textfont=dict(size=10, color="#e2e8f0"),
                marker=dict(
                    size=np.clip(df["health_index"] / 5.5, 9, 18),
                    color=marker_colors,
                    opacity=0.95,
                    line=dict(color="#f8fafc", width=1.2),
                ),
                customdata=np.stack(
                    [df["roll_no"], df["health_index"], df["tier"], df["assignments"]], axis=-1
                ),
                hovertemplate=(
                    "<b>%{text}</b> (Roll %{customdata[0]})<br>"
                    "Attendance: %{x:.1f}%<br>"
                    "Prev Marks: %{y:.1f}%<br>"
                    "Study Hrs: %{z:.1f}/day<br>"
                    "Health Index: %{customdata[1]:.1f}/100<br>"
                    "Tier: %{customdata[2]}<extra></extra>"
                ),
            )
        )

    # Subtle reference benchmarks so the 3D view looks rich even with 1 student
    bench = pd.DataFrame(
        {
            "label": ["Support Zone", "Class Target", "Honors Peak"],
            "att": [50, 78, 95],
            "marks": [45, 76, 94],
            "hrs": [2.0, 4.5, 7.5],
            "col": ["#f43f5e", "#f59e0b", "#10b981"],
        }
    )
    fig.add_trace(
        go.Scatter3d(
            x=bench["att"],
            y=bench["marks"],
            z=bench["hrs"],
            mode="markers+text",
            name="Benchmarks",
            text=bench["label"],
            textposition="bottom center",
            textfont=dict(size=9, color="#64748b"),
            marker=dict(size=6, color=bench["col"], symbol="diamond", opacity=0.55),
            hovertemplate="<b>%{text}</b><br>Att: %{x}% | Marks: %{y}% | Study: %{z}h<extra></extra>",
        )
    )

    fig.update_layout(
        height=390,
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=0, r=0, t=12, b=0),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=0.98,
            xanchor="right",
            x=1.0,
            font=dict(color="#cbd5e1", size=11),
        ),
        scene=dict(
            bgcolor="rgba(9,14,28,0.65)",
            xaxis=dict(title="Attendance %", range=[30, 102], gridcolor="#1e293b", color="#94a3b8"),
            yaxis=dict(title="Prev Marks %", range=[30, 102], gridcolor="#1e293b", color="#94a3b8"),
            zaxis=dict(title="Study Hrs", range=[0, 10], gridcolor="#1e293b", color="#94a3b8"),
        ),
    )
    return fig


def make_snapshot_bar(df: pd.DataFrame) -> go.Figure:
    subset = df.head(10).copy()
    subset["label"] = subset["name"].apply(lambda x: x.split()[0][:12]) + " (" + subset["roll_no"] + ")"
    fig = go.Figure(
        data=[
            go.Bar(
                x=subset["label"],
                y=subset["previous_marks"],
                text=[f"{v:.0f}%" for v in subset["previous_marks"]],
                textposition="outside",
                textfont=dict(color="#e2e8f0", size=11),
                width=0.42 if len(subset) <= 2 else None,
                marker=dict(
                    color=subset["attendance"],
                    cmin=40,
                    cmax=100,
                    colorscale=[
                        [0.0, "#f43f5e"],
                        [0.45, "#f59e0b"],
                        [0.72, "#38bdf8"],
                        [1.0, "#10b981"],
                    ],
                    colorbar=dict(title="Attendance %", thickness=12, outlinewidth=0),
                    line=dict(color="rgba(255,255,255,0.22)", width=1),
                ),
                customdata=np.stack([subset["attendance"], subset["health_index"], subset["tier"]], axis=-1),
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    "Prev Marks: %{y:.1f}%<br>"
                    "Attendance: %{customdata[0]:.1f}%<br>"
                    "Health Index: %{customdata[1]:.1f}/100<br>"
                    "Tier: %{customdata[2]}<extra></extra>"
                ),
            )
        ]
    )
    fig.update_yaxes(range=[0, 112], gridcolor="rgba(148,163,184,0.12)", title="Previous Marks (%)")
    fig.update_xaxes(showgrid=False, title="")
    if len(subset) == 1:
        fig.update_xaxes(range=[-0.8, 0.8])
    return apply_dark_plotly(fig, height=310)


def make_gauge(score: float, tier: str) -> go.Figure:
    col = TIER_COLORS.get(tier, "#38bdf8")
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"suffix": "/100", "font": {"size": 30, "color": "#f8fafc"}},
            title={"text": f"Health Index • {tier}", "font": {"size": 14, "color": col}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#64748b", "tickwidth": 1},
                "bar": {"color": col, "thickness": 0.3},
                "bgcolor": "rgba(15,23,42,0.7)",
                "borderwidth": 1,
                "bordercolor": "rgba(148,163,184,0.2)",
                "steps": [
                    {"range": [0, 48], "color": "rgba(244,63,94,0.16)"},
                    {"range": [48, 66], "color": "rgba(245,158,11,0.16)"},
                    {"range": [66, 82], "color": "rgba(56,189,248,0.16)"},
                    {"range": [82, 100], "color": "rgba(16,185,129,0.16)"},
                ],
            },
        )
    )
    return apply_dark_plotly(fig, height=270)


# ============================================================
# INITIALIZE APP STATE & DATA
# ============================================================
init_db()
model, model_acc, conf_matrix, feat_importances = train_ml_model()
df_students = get_students_df()


# ============================================================
# SIDEBAR NAVIGATION
# ============================================================
with st.sidebar:
    render_html(
        """
        <div class="gt-brand">
            <div class="gt-logo-badge">GT</div>
            <div>
                <div class="gt-brand-title">EduPulse AI</div>
                <div class="gt-brand-sub">BY GT • ANALYTICS</div>
            </div>
        </div>
        """
    )

    for page_key, icon, label in NAV_ITEMS:
        is_active = st.session_state["active_page"] == page_key
        st.button(
            f"{icon}  {label}",
            key=f"nav_{page_key}",
            type="primary" if is_active else "secondary",
            use_container_width=True,
            on_click=set_page,
            args=(page_key,),
        )

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    if st.button("⚡ Load Demo Batch (8)", use_container_width=True):
        seed_sample_students()
        st.toast("8 sample students added!", icon="✅")
        st.rerun()

    render_html(
        f"""
        <div class="sidebar-footer">
            <div><span style="color:#38bdf8;">●</span> GT Edition • Mini Project 2026</div>
            <div>Records: <strong style="color:#f8fafc;">{len(df_students)}</strong></div>
            <div>Model Acc: <strong style="color:#10b981;">{model_acc:.1f}%</strong></div>
            <div>PDF Engine: <strong style="color:{'#10b981' if REPORTLAB_OK else '#f59e0b'};">{'Active' if REPORTLAB_OK else 'Fallback'}</strong></div>
        </div>
        """
    )


# ============================================================
# HERO HEADER (SHARED ON DASHBOARD)
# ============================================================
page = st.session_state["active_page"]

if page == "Dashboard":
    render_html(
        f"""
        <div class="hero-shell">
            <div class="hero-inner">
                <div class="hero-left">
                    <div class="hero-emblem">GT</div>
                    <div>
                        <div class="hero-pill"><span class="live-dot"></span>3D CONSTELLATION • EXECUTIVE VIEW</div>
                        <h1 class="hero-title">Student Performance Prediction</h1>
                        <p class="hero-desc">Understand learning indicators, explore 3D patterns, and drive smarter academic decisions with Random Forest AI.</p>
                    </div>
                </div>
                <div class="hero-status-box">
                    <div class="hero-status-label">MODEL STATUS</div>
                    <div class="hero-status-val">{model_acc:.1f}% ACC</div>
                    <div style="font-size:0.74rem; color:#94a3b8; margin-top:2px;">220 Trees • 6 Indicators</div>
                </div>
            </div>
        </div>
        """
    )

    # KPI Calculations
    total = len(df_students)
    avg_att = float(df_students["attendance"].mean()) if total else 0.0
    avg_marks = float(df_students["previous_marks"].mean()) if total else 0.0
    at_risk = int((df_students["tier"] == "Needs Support").sum()) if total else 0

    risk_pill_cls = "pill-green" if at_risk == 0 else "pill-rose"
    risk_pill_txt = "✓ Optimal" if at_risk == 0 else f"⚠ {at_risk} Flagged"
    att_pill_cls = "pill-green" if avg_att >= 75 else "pill-amber"
    att_pill_txt = "On Track" if avg_att >= 75 else "Needs Boost"
    marks_pill_cls = "pill-blue" if avg_marks >= 65 else "pill-amber"
    marks_pill_txt = "Healthy Avg" if avg_marks >= 65 else "Watch Closely"
    acc_pill_cls = "pill-green" if model_acc >= 80 else "pill-amber"

    k1, k2, k3, k4, k5 = st.columns(5)
    kpis = [
        (k1, "Registered Students", f"{total}", "Live SQLite DB", "pill-blue", "linear-gradient(90deg,#38bdf8,#6366f1)"),
        (k2, "Avg Attendance", f"{avg_att:.1f}%", att_pill_txt, att_pill_cls, "linear-gradient(90deg,#10b981,#38bdf8)"),
        (k3, "Avg Previous Marks", f"{avg_marks:.1f}%", marks_pill_txt, marks_pill_cls, "linear-gradient(90deg,#818cf8,#a855f7)"),
        (k4, "At-Risk Watchlist", f"{at_risk}", risk_pill_txt, risk_pill_cls, "linear-gradient(90deg,#10b981,#14b8a6)" if at_risk == 0 else "linear-gradient(90deg,#f43f5e,#f59e0b)"),
        (k5, "Model Test Accuracy", f"{model_acc:.1f}%", "Random Forest", acc_pill_cls, "linear-gradient(90deg,#38bdf8,#10b981)"),
    ]
    for col, lbl, val, pill_txt, pill_cls, accent in kpis:
        with col:
            render_html(
                f"""
                <div class="kpi-card" style="--card-accent:{accent};">
                    <div class="kpi-label">{lbl}</div>
                    <div class="kpi-value">{val}</div>
                    <span class="kpi-pill {pill_cls}">{pill_txt}</span>
                </div>
                """
            )

    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)

    if total == 0:
        render_html(
            """
            <div class="glass-panel" style="text-align:center; padding:2.2rem;">
                <h3 style="margin:0 0 8px 0; color:#f8fafc;">Database abhi empty hai</h3>
                <p style="color:#94a3b8; max-width:520px; margin:0 auto 12px auto;">
                    Ek click me 8 realistic demo students load karo ya apna pehla student manually add karke live 3D constellation dekho.
                </p>
            </div>
            """
        )
        c_a, c_b, c_c = st.columns([1, 1.2, 1])
        with c_b:
            col_l, col_r = st.columns(2)
            with col_l:
                if st.button("⚡ Load 8 Demo Students", type="primary", use_container_width=True):
                    seed_sample_students()
                    st.rerun()
            with col_r:
                st.button("➕ Add First Student", use_container_width=True, on_click=set_page, args=("Add Student",))
    else:
        left_col, right_col = st.columns([1.65, 1.0], gap="large")

        with left_col:
            render_html('<div class="section-heading">📊 Learning Performance Snapshot</div>')
            tab_bar, tab_3d = st.tabs(["Latest Students Chart", "3D Constellation View"])
            with tab_bar:
                st.plotly_chart(make_snapshot_bar(df_students), use_container_width=True)
            with tab_3d:
                st.plotly_chart(make_constellation_fig(df_students), use_container_width=True)

        with right_col:
            render_html('<div class="section-heading">🏆 Top Performers & Watchlist</div>')
            ranked = df_students.sort_values("health_index", ascending=False).head(5)
            rows_html = ""
            for i, row in enumerate(ranked.itertuples(), start=1):
                safe_name = html.escape(str(row.name))
                safe_roll = html.escape(str(row.roll_no))
                tcol = TIER_COLORS.get(row.tier, "#38bdf8")
                rows_html += f"""
                <div class="student-row">
                    <div class="student-row-top">
                        <div>
                            <span class="student-name">#{i} {safe_name}</span>
                            <span class="student-roll">({safe_roll})</span>
                        </div>
                        <span class="kpi-pill" style="background:{tcol}22; color:{tcol}; border:1px solid {tcol}55;">{row.health_index:.1f}</span>
                    </div>
                    <div class="progress-track">
                        <div class="progress-fill" style="width:{min(max(row.health_index, 4), 100)}%; background:{tcol};"></div>
                    </div>
                </div>
                """
            render_html(rows_html)

            render_html(
                f"""
                <div class="section-heading" style="margin-top:16px;">🧠 Model Information</div>
                <div class="glass-panel">
                    <div style="font-weight:700; color:#f8fafc; margin-bottom:6px;">Random Forest Classifier</div>
                    <div style="font-size:0.86rem; color:#94a3b8; margin-bottom:10px;">
                        220 estimators trained on 900 balanced student samples across 6 weighted learning indicators.
                    </div>
                    <div>
                        <span class="chip">Needs Support</span>
                        <span class="chip">Average</span>
                        <span class="chip">Good</span>
                        <span class="chip">Excellent</span>
                    </div>
                </div>
                """
            )


# ============================================================
# PAGE 2: ADD STUDENT
# ============================================================
elif page == "Add Student":
    render_html(
        """
        <div class="hero-shell">
            <div class="hero-inner" style="padding:1.25rem 1.8rem;">
                <div>
                    <div class="hero-pill">STUDENT ONBOARDING</div>
                    <h1 class="hero-title" style="font-size:1.7rem;">Add or Update Student Record</h1>
                    <p class="hero-desc">Sliders adjust karte hi live Health Index aur Performance Tier preview update hota hai.</p>
                </div>
            </div>
        </div>
        """
    )

    c1, c2 = st.columns([1.45, 1.0], gap="large")
    with c1:
        render_html('<div class="section-heading">📝 Academic Profile</div>')
        id_col, name_col = st.columns([1, 2])
        with id_col:
            roll_no = st.text_input("Roll Number", placeholder="e.g. 1234")
        with name_col:
            full_name = st.text_input("Student Name", placeholder="e.g. Priyanshu Kumar")

        s1, s2 = st.columns(2)
        with s1:
            attendance = st.slider("Attendance (%)", 0.0, 100.0, 80.0, 1.0)
            study_hours = st.slider("Study Hours / Day", 0.0, 12.0, 5.0, 0.5)
            participation = st.slider("Class Participation (1–10)", 1.0, 10.0, 7.0, 0.5)
        with s2:
            previous_marks = st.slider("Previous Marks (%)", 0.0, 100.0, 83.0, 1.0)
            assignments = st.slider("Assignment Completion (%)", 0.0, 100.0, 82.0, 1.0)
            sleep_hours = st.slider("Sleep Hours / Day", 4.0, 10.0, 7.5, 0.5)

        b1, b2 = st.columns([1.3, 1])
        with b1:
            if st.button("💾 Save Student Record", type="primary", use_container_width=True):
                if not roll_no.strip() or not full_name.strip():
                    st.error("Roll Number aur Student Name dono enter karna zaroori hai.")
                else:
                    saved_score, saved_tier = upsert_student(
                        roll_no, full_name, attendance, previous_marks,
                        study_hours, assignments, participation, sleep_hours
                    )
                    st.success(f"Saved **{full_name}** ({roll_no}) — Health Index: **{saved_score}/100** | Tier: **{saved_tier}**")
                    st.balloons()
        with b2:
            if st.button("⚡ Load Sample Batch (8)", use_container_width=True):
                seed_sample_students()
                st.toast("Demo batch loaded!", icon="✅")

    with c2:
        live_score = compute_health_index(
            attendance, previous_marks, study_hours, assignments, participation, sleep_hours
        )
        live_tier = get_tier(live_score)
        st.plotly_chart(make_gauge(live_score, live_tier), use_container_width=True)
        tips = generate_study_tips(
            attendance, previous_marks, study_hours, assignments, participation, sleep_hours
        )
        tips_html = "".join(f"<li style='margin-bottom:6px; color:#cbd5e1;'>{html.escape(t)}</li>" for t in tips)
        render_html(
            f"""
            <div class="glass-panel">
                <div style="font-weight:700; color:#f8fafc; margin-bottom:8px;">Live Coaching Preview</div>
                <ul style="padding-left:18px; margin:0; font-size:0.88rem;">{tips_html}</ul>
            </div>
            """
        )


# ============================================================
# PAGE 3: AI PREDICTION & PDF REPORT
# ============================================================
elif page == "AI Prediction":
    render_html(
        """
        <div class="hero-shell">
            <div class="hero-inner" style="padding:1.25rem 1.8rem;">
                <div>
                    <div class="hero-pill"><span class="live-dot"></span>REAL-TIME WHAT-IF SIMULATOR</div>
                    <h1 class="hero-title" style="font-size:1.7rem;">AI Performance Predictor</h1>
                    <p class="hero-desc">Existing student load karo ya custom values daalkar confidence probability aur PDF diagnostic generate karo.</p>
                </div>
            </div>
        </div>
        """
    )

    preset_row = None
    if not df_students.empty:
        options = ["Custom Input"] + [f"{r.name} ({r.roll_no})" for r in df_students.itertuples()]
        chosen = st.selectbox("Quick-fill from saved students (Optional):", options)
        if chosen != "Custom Input":
            roll_pick = chosen.split("(")[-1].rstrip(")")
            preset_row = df_students[df_students["roll_no"] == roll_pick].iloc[0]

    left_p, right_p = st.columns([1.15, 1.35], gap="large")
    with left_p:
        render_html('<div class="section-heading">🎛️ Input Indicators</div>')
        p_name = st.text_input("Report Student Name", value=str(preset_row["name"]) if preset_row is not None else "Demo Student")
        p_roll = st.text_input("Report Roll No", value=str(preset_row["roll_no"]) if preset_row is not None else "GT-2026")
        p_att = st.slider("Attendance (%)", 0.0, 100.0, float(preset_row["attendance"]) if preset_row is not None else 82.0, 1.0, key="p_att")
        p_marks = st.slider("Previous Marks (%)", 0.0, 100.0, float(preset_row["previous_marks"]) if preset_row is not None else 78.0, 1.0, key="p_marks")
        p_study = st.slider("Study Hours / Day", 0.0, 12.0, float(preset_row["study_hours"]) if preset_row is not None else 5.0, 0.5, key="p_study")
        p_asn = st.slider("Assignments (%)", 0.0, 100.0, float(preset_row["assignments"]) if preset_row is not None else 80.0, 1.0, key="p_asn")
        p_part = st.slider("Class Participation (1–10)", 1.0, 10.0, float(preset_row["participation"]) if preset_row is not None else 7.0, 0.5, key="p_part")
        p_sleep = st.slider("Sleep Hours / Day", 4.0, 10.0, float(preset_row["sleep_hours"]) if preset_row is not None else 7.5, 0.5, key="p_sleep")

    feats = [p_att, p_marks, p_study, p_asn, p_part, p_sleep]
    pred_tier, prob_map = predict_student_tier(model, feats)
    hi_score = compute_health_index(*feats)
    tips = generate_study_tips(*feats)
    tcol = TIER_COLORS[pred_tier]

    with right_p:
        render_html(
            f"""
            <div class="glass-panel" style="border-color:{tcol}66; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px;">
                <div>
                    <div style="font-size:0.75rem; font-family:'JetBrains Mono',monospace; color:#94a3b8; letter-spacing:0.08em;">PREDICTED PERFORMANCE TIER</div>
                    <div style="font-size:1.75rem; font-weight:800; color:{tcol}; margin-top:2px;">{pred_tier}</div>
                </div>
                <div style="text-align:right;">
                    <div style="font-size:0.75rem; color:#94a3b8;">Model Confidence</div>
                    <div style="font-size:1.45rem; font-weight:800; color:#f8fafc;">{prob_map[pred_tier]:.1f}%</div>
                </div>
            </div>
            """
        )

        g_col, prob_col = st.columns([1, 1.15])
        with g_col:
            st.plotly_chart(make_gauge(hi_score, pred_tier), use_container_width=True)
        with prob_col:
            prob_fig = go.Figure(
                go.Bar(
                    y=TIERS,
                    x=[prob_map[t] for t in TIERS],
                    orientation="h",
                    text=[f"{prob_map[t]:.1f}%" for t in TIERS],
                    textposition="outside",
                    marker=dict(color=[TIER_COLORS[t] for t in TIERS]),
                )
            )
            prob_fig.update_xaxes(range=[0, 118], gridcolor="rgba(148,163,184,0.12)", title="Probability (%)")
            prob_fig.update_yaxes(showgrid=False)
            prob_fig.update_layout(title="Tier Probability Spread")
            st.plotly_chart(apply_dark_plotly(prob_fig, height=270), use_container_width=True)

        tips_html = "".join(f"<li style='margin-bottom:6px; color:#cbd5e1;'>{html.escape(t)}</li>" for t in tips)
        render_html(
            f"""
            <div class="glass-panel">
                <div style="font-weight:700; color:#f8fafc; margin-bottom:6px;">🎯 Recommended Action Plan</div>
                <ul style="padding-left:18px; margin:0; font-size:0.9rem;">{tips_html}</ul>
            </div>
            """
        )

        if REPORTLAB_OK:
            rec_dict = {
                "name": p_name,
                "roll_no": p_roll,
                "attendance": p_att,
                "previous_marks": p_marks,
                "study_hours": p_study,
                "assignments": p_asn,
                "participation": p_part,
                "sleep_hours": p_sleep,
                "health_index": hi_score,
            }
            pdf_bytes = build_student_pdf(rec_dict, pred_tier, prob_map, tips)
            st.download_button(
                "📄 Download PDF Diagnostic Report",
                data=pdf_bytes,
                file_name=f"EduPulse_{p_roll.replace(' ', '_')}_Report.pdf",
                mime="application/pdf",
                type="primary",
                use_container_width=True,
            )
        else:
            summary_txt = (
                f"EduPulse AI Report\nStudent: {p_name} ({p_roll})\n"
                f"Health Index: {hi_score}/100 | Predicted Tier: {pred_tier}\n\nTips:\n- "
                + "\n- ".join(tips)
            )
            st.download_button(
                "⬇️ Download Text Summary (install reportlab for PDF)",
                data=summary_txt.encode("utf-8"),
                file_name=f"EduPulse_{p_roll}_Report.txt",
                mime="text/plain",
                use_container_width=True,
            )


# ============================================================
# PAGE 4: ANALYTICS
# ============================================================
elif page == "Analytics":
    render_html(
        """
        <div class="hero-shell">
            <div class="hero-inner" style="padding:1.25rem 1.8rem;">
                <div>
                    <div class="hero-pill">DEEP INSIGHTS & DIAGNOSTICS</div>
                    <h1 class="hero-title" style="font-size:1.7rem;">Analytics & Model Intelligence</h1>
                    <p class="hero-desc">3D student clustering, correlation heatmaps, feature importance, and confusion matrix.</p>
                </div>
            </div>
        </div>
        """
    )

    t1, t2, t3 = st.tabs(["🌌 3D Constellation", "📊 Cohort Patterns", "🧠 Model Diagnostics"])

    with t1:
        st.plotly_chart(make_constellation_fig(df_students), use_container_width=True)
        if len(df_students) < 3:
            st.info("Tip: Sidebar se **Load Demo Batch (8)** click karo taaki 3D clusters aur rich dikhein.")

    with t2:
        if len(df_students) < 2:
            st.warning("Cohort distributions aur correlation heatmap ke liye kam se kam 2 student records chahiye.")
        else:
            a1, a2 = st.columns(2)
            with a1:
                tier_counts = df_students["tier"].value_counts().reindex(TIERS, fill_value=0)
                donut = go.Figure(
                    go.Pie(
                        labels=tier_counts.index,
                        values=tier_counts.values,
                        hole=0.58,
                        marker=dict(colors=[TIER_COLORS[t] for t in tier_counts.index]),
                        textinfo="label+percent",
                    )
                )
                donut.update_layout(title="Performance Tier Distribution")
                st.plotly_chart(apply_dark_plotly(donut, height=330), use_container_width=True)

            with a2:
                corr = df_students[FEATURE_COLS + ["health_index"]].corr().round(2)
                heat = px.imshow(
                    corr,
                    text_auto=True,
                    color_continuous_scale="RdBu",
                    zmin=-1,
                    zmax=1,
                    aspect="auto",
                    title="Indicator Correlation Matrix",
                )
                st.plotly_chart(apply_dark_plotly(heat, height=330), use_container_width=True)

    with t3:
        m1, m2 = st.columns(2)
        with m1:
            imp_fig = go.Figure(
                go.Bar(
                    x=feat_importances.values * 100,
                    y=feat_importances.index,
                    orientation="h",
                    text=[f"{v*100:.1f}%" for v in feat_importances.values],
                    textposition="outside",
                    marker=dict(color="#38bdf8"),
                )
            )
            imp_fig.update_layout(title="Random Forest Feature Importance")
            imp_fig.update_xaxes(range=[0, max(feat_importances.values * 100) + 12], title="Weight (%)")
            st.plotly_chart(apply_dark_plotly(imp_fig, height=330), use_container_width=True)

        with m2:
            cm_fig = px.imshow(
                conf_matrix,
                x=TIERS,
                y=TIERS,
                text_auto=True,
                color_continuous_scale="Blues",
                labels=dict(x="Predicted Tier", y="Actual Tier"),
                title=f"Confusion Matrix (Test Acc: {model_acc:.1f}%)",
            )
            st.plotly_chart(apply_dark_plotly(cm_fig, height=330), use_container_width=True)


# ============================================================
# PAGE 5: STUDENT RECORDS
# ============================================================
elif page == "Student Records":
    render_html(
        """
        <div class="hero-shell">
            <div class="hero-inner" style="padding:1.25rem 1.8rem;">
                <div>
                    <div class="hero-pill">SQLITE RECORD MANAGER</div>
                    <h1 class="hero-title" style="font-size:1.7rem;">Student Records</h1>
                    <p class="hero-desc">Search, filter, sort, export CSV, ya individual records ko safely delete karo.</p>
                </div>
            </div>
        </div>
        """
    )

    if df_students.empty:
        st.info("Koi record nahi mila. Add Student page se record add karo ya Demo Batch load karo.")
    else:
        f1, f2, f3 = st.columns([1.6, 1.2, 1])
        with f1:
            q = st.text_input("Search by Name or Roll No:", placeholder="Type name or roll...")
        with f2:
            selected_tiers = st.multiselect("Filter by Tier:", TIERS, default=TIERS)
        with f3:
            sort_opt = st.selectbox("Sort by:", ["Newest", "Health Index ↓", "Marks ↓", "Attendance ↓"])

        filtered = df_students[df_students["tier"].isin(selected_tiers)].copy()
        if q.strip():
            mask = filtered["name"].str.contains(q, case=False, na=False) | filtered["roll_no"].str.contains(q, case=False, na=False)
            filtered = filtered[mask]

        if sort_opt == "Health Index ↓":
            filtered = filtered.sort_values("health_index", ascending=False)
        elif sort_opt == "Marks ↓":
            filtered = filtered.sort_values("previous_marks", ascending=False)
        elif sort_opt == "Attendance ↓":
            filtered = filtered.sort_values("attendance", ascending=False)

        display_cols = [
            "roll_no", "name", "attendance", "previous_marks", "study_hours",
            "assignments", "participation", "sleep_hours", "health_index", "tier", "created_at",
        ]
        st.dataframe(filtered[display_cols], use_container_width=True, hide_index=True)

        d1, d2, d3 = st.columns([1.1, 1.2, 1])
        with d1:
            csv_data = filtered.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Export Filtered CSV",
                data=csv_data,
                file_name="edupulse_students.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with d2:
            del_roll = st.selectbox(
                "Delete student by Roll No:",
                ["Select..."] + df_students["roll_no"].tolist(),
                label_visibility="collapsed",
            )
        with d3:
            if st.button("🗑️ Delete Selected", use_container_width=True) and del_roll != "Select...":
                delete_student(del_roll)
                st.toast(f"Deleted roll {del_roll}", icon="🗑️")
                st.rerun()

        with st.expander("Danger Zone"):
            if st.button("Clear Entire Database", type="secondary"):
                clear_all_students()
                st.toast("All records cleared.", icon="⚠️")
                st.rerun()


# ============================================================
# PAGE 6: ABOUT PROJECT
# ============================================================
else:
    render_html(
        """
        <div class="hero-shell">
            <div class="hero-inner" style="padding:1.4rem 2rem;">
                <div>
                    <div class="hero-pill">PROJECT DOCUMENTATION • GT EDITION 2026</div>
                    <h1 class="hero-title" style="font-size:1.85rem;">EduPulse AI — Architecture & Features</h1>
                    <p class="hero-desc">Full-stack Machine Learning academic analytics platform designed for institutions, faculty mentors, and students.</p>
                </div>
            </div>
        </div>
        """
    )

    c1, c2 = st.columns(2, gap="large")
    with c1:
        render_html(
            """
            <div class="glass-panel">
                <h3 style="margin-top:0; color:#f8fafc;">🚀 Key Capabilities</h3>
                <ul style="color:#cbd5e1; line-height:1.75; padding-left:18px;">
                    <li><strong>Glassmorphic Executive Dashboard:</strong> Animated aurora borders, real-time KPI cards, status badges, and Top Performers progress bars.</li>
                    <li><strong>3D Constellation Explorer:</strong> Interactive Plotly 3D scatter mapping attendance, marks, study hours, and tier benchmarks.</li>
                    <li><strong>Random Forest Predictor:</strong> 220-tree classifier across 6 behavioral/academic indicators with probability spread charts.</li>
                    <li><strong>Automated PDF Diagnostics:</strong> One-click downloadable ReportLab progress report with tailored action plans.</li>
                    <li><strong>SQLite CRUD & CSV Export:</strong> Searchable, sortable records with upsert validation and instant backups.</li>
                </ul>
            </div>
            """
        )
    with c2:
        render_html(
            """
            <div class="glass-panel">
                <h3 style="margin-top:0; color:#f8fafc;">🛠️ Technology Stack</h3>
                <div style="margin-bottom:14px;">
                    <span class="chip">Python 3</span>
                    <span class="chip">Streamlit</span>
                    <span class="chip">Scikit-learn</span>
                    <span class="chip">Plotly 3D</span>
                    <span class="chip">Pandas & NumPy</span>
                    <span class="chip">SQLite3</span>
                    <span class="chip">ReportLab PDF</span>
                    <span class="chip">Glassmorphism CSS3</span>
                </div>
                <div style="color:#94a3b8; font-size:0.88rem; line-height:1.6;">
                    Designed by <strong style="color:#f8fafc;">GT Analytics</strong> as an end-to-end ML Mini Project (2026). All scoring uses weighted behavioral indicators combined with a cached Random Forest classifier for low-latency web deployment.
                </div>
            </div>
            """
        )
