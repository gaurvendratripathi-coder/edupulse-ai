import html
import io
import sqlite3
import textwrap
from datetime import datetime

import numpy as np
import pandas as pd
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
    initial_sidebar_state="auto",
)

DB_PATH = "edupulse_gt.db"
TIERS = ["Needs Support", "Average", "Good", "Excellent"]
TIER_SHORT = ["Support", "Average", "Good", "Excel."]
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
    "participation": "Participation",
    "sleep_hours": "Sleep Hours / Day",
}
CORR_LABELS = ["Att", "Marks", "Study", "Asgn", "Part", "Sleep", "Score"]
NAV_ITEMS = [
    ("Dashboard", "📊", "Dashboard"),
    ("Add Student", "➕", "Add Student"),
    ("AI Prediction", "✨", "AI Prediction"),
    ("Analytics", "📈", "Analytics"),
    ("Student Records", "🗂️", "Student Records"),
    ("About Project", "ℹ️", "About Project"),
]
NAV_KEYS = [item[0] for item in NAV_ITEMS]
NAV_DISPLAY = {item[0]: f"{item[1]}  {item[2]}" for item in NAV_ITEMS}

CHART_CFG_2D = {"displayModeBar": False, "responsive": True, "scrollZoom": False}
CHART_CFG_3D = {"displayModeBar": False, "responsive": True}


# ============================================================
# STATE & HTML HELPERS
# ============================================================
def render_html(raw: str) -> None:
    cleaned = "\n".join(line.strip() for line in raw.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def set_page(page_name: str) -> None:
    st.session_state["active_page"] = page_name
    st.session_state["mobile_page_select"] = page_name


def on_mobile_nav_change() -> None:
    st.session_state["active_page"] = st.session_state["mobile_page_select"]


if "active_page" not in st.session_state:
    st.session_state["active_page"] = "Dashboard"
if "mobile_page_select" not in st.session_state:
    st.session_state["mobile_page_select"] = st.session_state["active_page"]


# ============================================================
# RESPONSIVE CSS (LAPTOP + TABLET + PHONE)
# ============================================================
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

:root {
    --bg-deep: #060913;
    --bg-card: rgba(15, 23, 42, 0.64);
    --bg-card-hover: rgba(20, 30, 56, 0.82);
    --border-subtle: rgba(148, 163, 184, 0.16);
    --accent-cyan: #38bdf8;
    --accent-indigo: #818cf8;
    --accent-emerald: #10b981;
    --accent-amber: #f59e0b;
    --accent-rose: #f43f5e;
    --text-primary: #f8fafc;
    --text-muted: #94a3b8;
}

html, body, [class*="css"], .stApp {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
    color: var(--text-primary);
}

.stApp {
    background:
        radial-gradient(circle at 12% 18%, rgba(56, 189, 248, 0.13) 0%, transparent 38%),
        radial-gradient(circle at 88% 12%, rgba(99, 102, 241, 0.14) 0%, transparent 40%),
        radial-gradient(circle at 50% 90%, rgba(16, 185, 129, 0.08) 0%, transparent 44%),
        linear-gradient(160deg, #050811 0%, #090f20 55%, #060a16 100%) !important;
    background-attachment: fixed !important;
    overflow-x: clip !important;
}

header[data-testid="stHeader"] {
    background: rgba(6, 9, 19, 0.82) !important;
}
footer { visibility: hidden; }

.block-container {
    padding-top: 2rem !important;
    padding-bottom: 3rem !important;
    max-width: 1400px;
    overflow-x: clip !important;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, rgba(10, 15, 30, 0.98) 0%, rgba(7, 11, 22, 0.99) 100%) !important;
    border-right: 1px solid rgba(148, 163, 184, 0.12) !important;
    box-shadow: 4px 0 32px rgba(0, 0, 0, 0.35);
}

section[data-testid="stSidebar"] .block-container {
    padding-top: 1.4rem !important;
}

section[data-testid="stSidebar"] div.stButton > button {
    border-radius: 12px !important;
    padding: 0.62rem 1rem !important;
    min-height: 42px !important;
    font-weight: 600 !important;
    font-size: 0.92rem !important;
    text-align: left !important;
    justify-content: flex-start !important;
    transition: all 0.22s ease !important;
    margin-bottom: 0.15rem !important;
}

section[data-testid="stSidebar"] div.stButton > button[kind="secondary"],
section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"] {
    background: rgba(30, 41, 59, 0.48) !important;
    border: 1px solid rgba(148, 163, 184, 0.14) !important;
    color: #cbd5e1 !important;
}

section[data-testid="stSidebar"] div.stButton > button[kind="secondary"]:hover,
section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"]:hover {
    background: rgba(56, 189, 248, 0.14) !important;
    border-color: rgba(56, 189, 248, 0.42) !important;
    color: #f8fafc !important;
    transform: translateX(3px);
}

section[data-testid="stSidebar"] div.stButton > button[kind="primary"],
section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] {
    background: linear-gradient(135deg, #0ea5e9 0%, #6366f1 100%) !important;
    border: 1px solid rgba(125, 211, 252, 0.55) !important;
    color: #ffffff !important;
    box-shadow: 0 8px 24px -6px rgba(14, 165, 233, 0.5) !important;
}

div.stButton > button,
div.stDownloadButton > button {
    border-radius: 11px !important;
    min-height: 44px !important;
    font-weight: 600 !important;
}

div.stButton > button[kind="primary"],
button[data-testid="stBaseButton-primary"] {
    background: linear-gradient(135deg, #0ea5e9 0%, #6366f1 100%) !important;
    border: 1px solid rgba(125, 211, 252, 0.4) !important;
    color: #ffffff !important;
    box-shadow: 0 8px 20px -6px rgba(14, 165, 233, 0.45) !important;
    transition: all 0.2s ease !important;
}

div.stButton > button[kind="primary"]:hover,
button[data-testid="stBaseButton-primary"]:hover {
    transform: translateY(-1px);
    box-shadow: 0 12px 26px -6px rgba(56, 189, 248, 0.6) !important;
}

.gt-brand {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 12px 14px;
    border-radius: 16px;
    background: linear-gradient(145deg, rgba(30, 41, 59, 0.65), rgba(15, 23, 42, 0.85));
    border: 1px solid rgba(99, 102, 241, 0.3);
    margin-bottom: 14px;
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
    box-shadow: 0 0 18px rgba(56, 189, 248, 0.38);
    flex-shrink: 0;
}

.gt-brand-title { font-size: 1.08rem; font-weight: 800; color: #f8fafc; line-height: 1.15; }
.gt-brand-sub { font-size: 0.68rem; font-family: 'JetBrains Mono', monospace; letter-spacing: 0.12em; color: #38bdf8; margin-top: 2px; }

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
    padding: 1.5px;
    border-radius: 20px;
    background: linear-gradient(120deg, #38bdf8, #6366f1, #a855f7, #10b981, #38bdf8);
    background-size: 300% 300%;
    animation: borderGlow 10s ease infinite;
    box-shadow: 0 16px 40px -18px rgba(56, 189, 248, 0.32);
    margin-bottom: 1.25rem;
    max-width: 100%;
    box-sizing: border-box;
}

.hero-inner {
    background: radial-gradient(circle at 85% 20%, rgba(99, 102, 241, 0.2), transparent 50%),
                linear-gradient(135deg, rgba(9, 14, 28, 0.97), rgba(14, 21, 42, 0.95));
    border-radius: 18.5px;
    padding: 1.5rem 1.8rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 18px;
    flex-wrap: wrap;
    box-sizing: border-box;
}

.hero-left {
    display: flex;
    align-items: center;
    gap: 18px;
    flex: 1 1 280px;
    min-width: 0;
}

.hero-emblem {
    width: 62px;
    height: 62px;
    border-radius: 16px;
    background: linear-gradient(145deg, rgba(56, 189, 248, 0.16), rgba(99, 102, 241, 0.24));
    border: 1.5px solid rgba(56, 189, 248, 0.52);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.4rem;
    font-weight: 800;
    color: #e0f2fe;
    flex-shrink: 0;
}

.hero-pill {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 4px 11px;
    border-radius: 999px;
    background: rgba(56, 189, 248, 0.12);
    border: 1px solid rgba(56, 189, 248, 0.34);
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    letter-spacing: 0.08em;
    color: #7dd3fc;
    margin-bottom: 8px;
    max-width: 100%;
    box-sizing: border-box;
}

.live-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #10b981;
    box-shadow: 0 0 8px #10b981;
    animation: pulseDot 2s infinite;
    flex-shrink: 0;
}

.hero-title {
    font-size: clamp(1.38rem, 2.5vw, 2.15rem);
    font-weight: 800;
    letter-spacing: -0.02em;
    line-height: 1.18;
    background: linear-gradient(95deg, #ffffff 0%, #bae6fd 52%, #a5b4fc 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0 0 6px 0;
    overflow-wrap: break-word;
}

.hero-desc {
    color: #94a3b8;
    font-size: 0.94rem;
    margin: 0;
    line-height: 1.48;
    overflow-wrap: break-word;
}

.hero-status-box {
    text-align: right;
    padding: 12px 16px;
    border-radius: 14px;
    background: rgba(15, 23, 42, 0.78);
    border: 1px solid rgba(148, 163, 184, 0.18);
    box-sizing: border-box;
    flex-shrink: 0;
}
.hero-status-label { font-size: 0.68rem; font-family: 'JetBrains Mono', monospace; color: #64748b; letter-spacing: 0.08em; }
.hero-status-val { font-size: 1.18rem; font-weight: 800; color: #10b981; margin-top: 2px; }

.kpi-grid {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 12px;
    width: 100%;
    margin-bottom: 1rem;
    box-sizing: border-box;
}

.kpi-card {
    background: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 16px;
    padding: 1rem 1.1rem;
    position: relative;
    overflow: hidden;
    transition: transform 0.22s ease, border-color 0.22s ease, background 0.22s ease;
    box-sizing: border-box;
    min-width: 0;
}
.kpi-card::before {
    content: "";
    position: absolute;
    top: 0; left: 0; right: 0; height: 2.5px;
    background: var(--card-accent, linear-gradient(90deg, #38bdf8, #6366f1));
}
.kpi-card:hover {
    transform: translateY(-3px);
    background: var(--bg-card-hover);
    border-color: rgba(56, 189, 248, 0.36);
}
.kpi-label {
    font-size: 0.74rem;
    font-weight: 600;
    color: #94a3b8;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    overflow-wrap: break-word;
}
.kpi-value {
    font-size: 1.75rem;
    font-weight: 800;
    color: #f8fafc;
    margin: 7px 0;
    letter-spacing: -0.02em;
    line-height: 1.15;
}

.kpi-pill {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    padding: 3px 9px;
    border-radius: 999px;
    font-size: 0.71rem;
    font-weight: 600;
    max-width: 100%;
    white-space: nowrap;
}
.pill-green { background: rgba(16, 185, 129, 0.16); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.32); }
.pill-blue  { background: rgba(56, 189, 248, 0.16); color: #7dd3fc; border: 1px solid rgba(56, 189, 248, 0.32); }
.pill-amber { background: rgba(245, 158, 11, 0.16); color: #fbbf24; border: 1px solid rgba(245, 158, 11, 0.32); }
.pill-rose  { background: rgba(244, 63, 94, 0.16);  color: #fb7185; border: 1px solid rgba(244, 63, 94, 0.32); }

.glass-panel {
    background: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: 16px;
    padding: 1.2rem 1.35rem;
    margin-bottom: 1rem;
    box-sizing: border-box;
    max-width: 100%;
    overflow-wrap: break-word;
}

.section-heading {
    font-size: 1.12rem;
    font-weight: 700;
    color: #f8fafc;
    margin: 0.35rem 0 0.7rem 0;
}

.student-row {
    background: rgba(15, 23, 42, 0.76);
    border: 1px solid rgba(148, 163, 184, 0.14);
    border-radius: 13px;
    padding: 11px 13px;
    margin-bottom: 9px;
    transition: border-color 0.2s ease, transform 0.2s ease;
    box-sizing: border-box;
}
.student-row:hover { border-color: rgba(56, 189, 248, 0.4); transform: translateX(2px); }
.student-row-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    margin-bottom: 7px;
}
.student-info { min-width: 0; overflow-wrap: break-word; }
.student-name { font-weight: 700; color: #f1f5f9; font-size: 0.92rem; }
.student-roll { color: #64748b; font-family: 'JetBrains Mono', monospace; font-size: 0.74rem; margin-left: 4px; }
.progress-track { width: 100%; height: 7px; border-radius: 999px; background: rgba(51, 65, 85, 0.65); overflow: hidden; }
.progress-fill { height: 100%; border-radius: 999px; }

.sidebar-footer {
    margin-top: 1.1rem;
    padding: 12px 14px;
    border-radius: 14px;
    background: rgba(15, 23, 42, 0.72);
    border: 1px solid rgba(148, 163, 184, 0.14);
    font-size: 0.75rem;
    color: #94a3b8;
    line-height: 1.6;
    font-family: 'JetBrains Mono', monospace;
}

.chip {
    display: inline-block;
    padding: 4px 10px;
    margin: 3px 4px 3px 0;
    border-radius: 8px;
    background: rgba(56, 189, 248, 0.1);
    border: 1px solid rgba(56, 189, 248, 0.26);
    color: #bae6fd;
    font-size: 0.76rem;
    font-weight: 600;
}

.mobile-hint {
    font-size: 0.78rem;
    color: #94a3b8;
    margin-top: 2px;
}

div[data-testid="stTabs"] [role="tablist"] {
    overflow-x: auto !important;
    flex-wrap: nowrap !important;
    -webkit-overflow-scrolling: touch;
    scrollbar-width: none;
}
div[data-testid="stTabs"] [role="tablist"]::-webkit-scrollbar {
    display: none;
}
div[data-testid="stTabs"] button[role="tab"] {
    font-weight: 600;
    color: #94a3b8;
    white-space: nowrap !important;
    flex-shrink: 0 !important;
}
div[data-testid="stTabs"] button[aria-selected="true"] {
    color: #38bdf8 !important;
}

/* Desktop: hide mobile-only quick page switcher */
@media (min-width: 769px) {
    [data-testid="stElementContainer"]:has(#mobile-nav-anchor),
    [data-testid="stElementContainer"]:has(#mobile-nav-anchor) + [data-testid="stElementContainer"],
    .element-container:has(#mobile-nav-anchor),
    .element-container:has(#mobile-nav-anchor) + .element-container {
        display: none !important;
    }
}

/* Tablet / compact laptop */
@media (max-width: 1120px) {
    .kpi-grid {
        grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
    }
}

/* Phone / small tablet */
@media (max-width: 768px) {
    .stApp {
        background-attachment: scroll !important;
    }
    .block-container {
        padding-top: max(1rem, env(safe-area-inset-top)) !important;
        padding-bottom: max(2.2rem, env(safe-area-inset-bottom)) !important;
        padding-left: 0.85rem !important;
        padding-right: 0.85rem !important;
    }
    .hero-shell {
        animation: none !important;
        box-shadow: none !important;
        border-radius: 16px;
        margin-bottom: 1rem;
    }
    .hero-inner {
        padding: 1.05rem 1.05rem;
        gap: 12px;
        border-radius: 14.5px;
    }
    .hero-left {
        flex: 1 1 100%;
        flex-direction: column;
        align-items: flex-start;
        gap: 10px;
    }
    .hero-emblem {
        width: 46px;
        height: 46px;
        font-size: 1.1rem;
        border-radius: 12px;
    }
    .hero-title { font-size: 1.35rem; }
    .hero-desc { font-size: 0.84rem; }
    .hero-status-box {
        text-align: left;
        width: 100%;
        padding: 9px 12px;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 8px;
    }
    .hero-status-val { font-size: 1.05rem; margin-top: 0; }
    .glass-panel { padding: 1rem; }
    .section-heading { font-size: 1.04rem; }
    /* Prevent iOS Safari auto-zoom on input focus */
    input, textarea, select,
    div[data-baseweb="input"] input,
    div[data-baseweb="select"] * {
        font-size: 16px !important;
    }
    div[data-testid="stSlider"] {
        padding-left: 4px;
        padding-right: 4px;
    }
}

/* Narrow phones: crisp 2-column KPI grid */
@media (max-width: 640px) {
    .kpi-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 9px;
    }
    .kpi-grid .kpi-card {
        padding: 0.82rem 0.88rem;
        border-radius: 14px;
    }
    .kpi-grid .kpi-card:last-child {
        grid-column: 1 / -1;
    }
    .kpi-value { font-size: 1.45rem; margin: 5px 0; }
    .kpi-label { font-size: 0.68rem; }
}

@media (hover: none) {
    .kpi-card:hover,
    .student-row:hover,
    div.stButton > button:hover {
        transform: none !important;
        box-shadow: none !important;
    }
}

@media (prefers-reduced-motion: reduce) {
    .hero-shell,
    .live-dot {
        animation: none !important;
    }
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
        tips.append("Add two focused 45-minute Pomodoro study blocks daily (target 4-6 hrs).")
    if assignments < 75:
        tips.append("Prioritize on-time assignment submission; coursework adds reliable grade weight.")
    if participation < 6:
        tips.append("Ask at least one question or participate in lab discussions each week.")
    if sleep_hours < 6.0 or sleep_hours > 9.5:
        tips.append("Stabilize sleep around 7-8 hours to strengthen memory consolidation and focus.")
    if not tips:
        tips.append("Strong consistency across all indicators — focus on advanced mock tests and mentoring peers.")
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
        return pd.read_sql_query("SELECT * FROM students ORDER BY created_at DESC", conn)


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
# PDF REPORT GENERATOR (MOBILE-VIEWER SAFE)
# ============================================================
def build_student_pdf(record: dict, pred_tier: str, prob_map: dict, tips: list[str]) -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    w, h = A4

    safe_name = str(record["name"]).strip()[:34] or "Student"
    safe_roll = str(record["roll_no"]).strip()[:20] or "N/A"

    c.setFillColor(colors.HexColor("#0f172a"))
    c.rect(0, h - 105, w, 105, fill=True, stroke=False)
    c.setFillColor(colors.HexColor("#38bdf8"))
    c.setFont("Helvetica-Bold", 20)
    c.drawString(42, h - 48, "EduPulse AI  |  Student Report")
    c.setFillColor(colors.HexColor("#cbd5e1"))
    c.setFont("Helvetica", 10)
    c.drawString(42, h - 70, f"GT Analytics  -  Generated: {datetime.now().strftime('%d %b %Y, %I:%M %p')}")

    y = h - 155
    c.setFillColor(colors.HexColor("#1e293b"))
    c.roundRect(42, y - 35, w - 84, 62, 8, fill=True, stroke=False)
    c.setFillColor(colors.white)
    c.setFont("Helvetica-Bold", 13)
    c.drawString(58, y + 6, f"Student: {safe_name}")
    c.setFont("Helvetica", 10.5)
    c.setFillColor(colors.HexColor("#94a3b8"))
    c.drawString(58, y - 16, f"Roll No: {safe_roll}   |   Health Index: {record['health_index']}/100")
    c.setFillColor(colors.HexColor(TIER_COLORS.get(pred_tier, "#38bdf8")))
    c.setFont("Helvetica-Bold", 12)
    c.drawRightString(w - 58, y - 4, f"Tier: {pred_tier}")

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

    y -= 22
    c.setFillColor(colors.HexColor("#0f172a"))
    c.setFont("Helvetica-Bold", 13)
    c.drawString(42, y, "Personalized Action Plan")
    y -= 20
    c.setFont("Helvetica", 10.5)
    c.setFillColor(colors.HexColor("#334155"))
    for tip in tips:
        clean_tip = tip.replace("—", "-")
        for line in textwrap.wrap(f"- {clean_tip}", width=82):
            if y < 58:
                break
            c.drawString(52, y, line)
            y -= 15
        y -= 4

    c.setFont("Helvetica", 9)
    c.setFillColor(colors.HexColor("#64748b"))
    c.drawCentredString(w / 2, 32, "EduPulse AI - GT Analytics Edition - Automated Student Performance Diagnostic")
    c.save()
    return buf.getvalue()


# ============================================================
# RESPONSIVE PLOTLY CHARTS
# ============================================================
def apply_dark_plotly(fig: go.Figure, height: int = 330) -> go.Figure:
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.34)",
        font=dict(color="#cbd5e1", family="Plus Jakarta Sans, sans-serif", size=11),
        margin=dict(l=14, r=14, t=44, b=28),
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
        first_names = df["name"].apply(
            lambda x: str(x).strip().split()[0][:10] if str(x).strip() else "Student"
        )
        fig.add_trace(
            go.Scatter3d(
                x=df["attendance"],
                y=df["previous_marks"],
                z=df["study_hours"],
                mode="markers+text",
                name="Students",
                text=first_names,
                textposition="top center",
                textfont=dict(size=10, color="#e2e8f0"),
                marker=dict(
                    size=np.clip(df["health_index"] / 5.5, 8, 16),
                    color=marker_colors,
                    opacity=0.95,
                    line=dict(color="#f8fafc", width=1.1),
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

    bench = pd.DataFrame(
        {
            "label": ["Support", "Target", "Honors"],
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
            marker=dict(size=6, color=bench["col"], symbol="diamond", opacity=0.6),
            hovertemplate="<b>%{text}</b><br>Att: %{x}% | Marks: %{y}% | Study: %{z}h<extra></extra>",
        )
    )

    fig.update_layout(
        height=370,
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=0, r=0, t=10, b=0),
        dragmode="orbit",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=0.96,
            xanchor="center",
            x=0.5,
            font=dict(color="#cbd5e1", size=11),
        ),
        scene=dict(
            bgcolor="rgba(9,14,28,0.65)",
            xaxis=dict(title="Att %", range=[30, 102], gridcolor="#1e293b", color="#94a3b8"),
            yaxis=dict(title="Marks %", range=[30, 102], gridcolor="#1e293b", color="#94a3b8"),
            zaxis=dict(title="Study h", range=[0, 10], gridcolor="#1e293b", color="#94a3b8"),
        ),
    )
    return fig


def make_snapshot_bar(df: pd.DataFrame) -> go.Figure:
    subset = df.head(10).copy()
    subset["label"] = (
        subset["name"].apply(
            lambda x: str(x).strip().split()[0][:9] if str(x).strip() else "Student"
        )
        + " ("
        + subset["roll_no"].astype(str)
        + ")"
    )
    fig = go.Figure(
        data=[
            go.Bar(
                x=subset["label"],
                y=subset["previous_marks"],
                text=[f"{v:.0f}%" for v in subset["previous_marks"]],
                textposition="outside",
                textfont=dict(color="#e2e8f0", size=10),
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
                    colorbar=dict(
                        title=dict(text="Attendance %", side="top", font=dict(size=10, color="#94a3b8")),
                        orientation="h",
                        y=1.16,
                        yanchor="bottom",
                        x=0.5,
                        xanchor="center",
                        thickness=8,
                        len=0.82,
                        outlinewidth=0,
                    ),
                    line=dict(color="rgba(255,255,255,0.22)", width=1),
                ),
                customdata=np.stack(
                    [subset["attendance"], subset["health_index"], subset["tier"]], axis=-1
                ),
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
    fig.update_yaxes(
        range=[0, 114],
        gridcolor="rgba(148,163,184,0.12)",
        title="Marks (%)",
        automargin=True,
    )
    fig.update_xaxes(showgrid=False, title="", tickangle=-28, automargin=True)
    if len(subset) == 1:
        fig.update_xaxes(range=[-0.8, 0.8])
    fig = apply_dark_plotly(fig, height=330)
    fig.update_layout(margin=dict(l=14, r=14, t=78, b=46))
    return fig


def make_gauge(score: float, tier: str) -> go.Figure:
    col = TIER_COLORS.get(tier, "#38bdf8")
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"suffix": "/100", "font": {"size": 26, "color": "#f8fafc"}},
            title={"text": f"Health Index • {tier}", "font": {"size": 13, "color": col}},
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
    fig = apply_dark_plotly(fig, height=255)
    fig.update_layout(margin=dict(l=16, r=16, t=42, b=16))
    return fig


def make_tier_donut(df: pd.DataFrame) -> go.Figure:
    tier_counts = df["tier"].value_counts().reindex(TIERS, fill_value=0)
    fig = go.Figure(
        go.Pie(
            labels=tier_counts.index,
            values=tier_counts.values,
            hole=0.58,
            marker=dict(colors=[TIER_COLORS[t] for t in tier_counts.index]),
            textinfo="percent",
            textfont=dict(size=12, color="#f8fafc"),
            hovertemplate="<b>%{label}</b><br>Students: %{value}<br>Share: %{percent}<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(text="Performance Tier Distribution", x=0.02, font=dict(size=14)),
        legend=dict(
            orientation="h",
            y=-0.12,
            yanchor="top",
            x=0.5,
            xanchor="center",
            font=dict(size=11, color="#cbd5e1"),
        ),
    )
    fig = apply_dark_plotly(fig, height=340)
    fig.update_layout(margin=dict(l=12, r=12, t=44, b=56))
    return fig


def make_corr_heatmap(df: pd.DataFrame) -> go.Figure:
    corr = df[FEATURE_COLS + ["health_index"]].corr().round(2).fillna(0)
    fig = go.Figure(
        go.Heatmap(
            z=corr.values,
            x=CORR_LABELS,
            y=CORR_LABELS,
            zmin=-1,
            zmax=1,
            colorscale="RdBu",
            texttemplate="%{z:.2f}",
            textfont=dict(size=9),
            colorbar=dict(thickness=10, outlinewidth=0),
            hovertemplate="%{y} vs %{x}: <b>%{z:.2f}</b><extra></extra>",
        )
    )
    fig.update_layout(title=dict(text="Indicator Correlation Matrix", x=0.02, font=dict(size=14)))
    fig.update_xaxes(side="bottom", automargin=True)
    fig.update_yaxes(autorange="reversed", automargin=True)
    fig = apply_dark_plotly(fig, height=340)
    fig.update_layout(margin=dict(l=14, r=14, t=44, b=36))
    return fig


def make_conf_matrix_fig(cm: np.ndarray, acc: float) -> go.Figure:
    fig = go.Figure(
        go.Heatmap(
            z=cm,
            x=TIER_SHORT,
            y=TIER_SHORT,
            colorscale="Blues",
            texttemplate="%{z}",
            textfont=dict(size=11),
            colorbar=dict(thickness=10, outlinewidth=0),
            hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Count: <b>%{z}</b><extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(text=f"Confusion Matrix (Acc: {acc:.1f}%)", x=0.02, font=dict(size=14)),
        xaxis_title="Predicted Tier",
        yaxis_title="Actual Tier",
    )
    fig.update_xaxes(automargin=True)
    fig.update_yaxes(autorange="reversed", automargin=True)
    fig = apply_dark_plotly(fig, height=330)
    fig.update_layout(margin=dict(l=14, r=14, t=44, b=40))
    return fig


# ============================================================
# INITIALIZE DATA & ML MODEL
# ============================================================
init_db()
model, model_acc, conf_matrix, feat_importances = train_ml_model()
df_students = get_students_df()


# ============================================================
# SIDEBAR NAVIGATION (DESKTOP + OPTIONAL ON MOBILE)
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

    st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
    if st.button("⚡ Load Demo Batch (8)", use_container_width=True):
        seed_sample_students()
        st.toast("8 demo students loaded!", icon="✅")
        st.rerun()

    render_html(
        f"""
        <div class="sidebar-footer">
            <div><span style="color:#38bdf8;">●</span> GT Edition • 2026</div>
            <div>Students: <strong style="color:#f8fafc;">{len(df_students)}</strong></div>
            <div>Model Acc: <strong style="color:#10b981;">{model_acc:.1f}%</strong></div>
            <div>PDF Engine: <strong style="color:{'#10b981' if REPORTLAB_OK else '#f59e0b'};">{'Active' if REPORTLAB_OK else 'Fallback'}</strong></div>
        </div>
        """
    )


# ============================================================
# MOBILE QUICK NAVIGATION (AUTO-HIDDEN ON DESKTOP >= 769px)
# ============================================================
st.markdown('<div id="mobile-nav-anchor"></div>', unsafe_allow_html=True)
st.selectbox(
    "Navigate EduPulse AI",
    options=NAV_KEYS,
    format_func=lambda k: NAV_DISPLAY[k],
    key="mobile_page_select",
    on_change=on_mobile_nav_change,
    label_visibility="collapsed",
)

page = st.session_state["active_page"]


# ============================================================
# PAGE 1: DASHBOARD
# ============================================================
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
                    <div>
                        <div class="hero-status-label">MODEL STATUS</div>
                        <div class="hero-status-val">{model_acc:.1f}% ACC</div>
                    </div>
                    <div style="font-size:0.74rem; color:#94a3b8;">220 Trees • 6 Indicators</div>
                </div>
            </div>
        </div>
        """
    )

    total = len(df_students)
    avg_att = float(df_students["attendance"].mean()) if total else 0.0
    avg_marks = float(df_students["previous_marks"].mean()) if total else 0.0
    at_risk = int((df_students["tier"] == "Needs Support").sum()) if total else 0

    kpi_items = [
        ("Total Students", f"{total}", "Live Records" if total else "Add First", "pill-blue", "linear-gradient(90deg,#38bdf8,#6366f1)"),
        ("Avg Attendance", f"{avg_att:.1f}%", "On Track" if avg_att >= 75 else "Needs Boost", "pill-green" if avg_att >= 75 else "pill-amber", "linear-gradient(90deg,#10b981,#38bdf8)"),
        ("Avg Marks", f"{avg_marks:.1f}%", "Healthy Avg" if avg_marks >= 65 else "Watch Closely", "pill-blue" if avg_marks >= 65 else "pill-amber", "linear-gradient(90deg,#818cf8,#a855f7)"),
        ("At-Risk Students", f"{at_risk}", "Optimal" if at_risk == 0 else f"{at_risk} Flagged", "pill-green" if at_risk == 0 else "pill-rose", "linear-gradient(90deg,#10b981,#14b8a6)" if at_risk == 0 else "linear-gradient(90deg,#f43f5e,#f59e0b)"),
        ("Model Accuracy", f"{model_acc:.1f}%", "Random Forest", "pill-green" if model_acc >= 80 else "pill-amber", "linear-gradient(90deg,#38bdf8,#10b981)"),
    ]
    cards_html = "".join(
        f'<div class="kpi-card" style="--card-accent:{accent};">'
        f'<div class="kpi-label">{html.escape(lbl)}</div>'
        f'<div class="kpi-value">{html.escape(val)}</div>'
        f'<span class="kpi-pill {pill_cls}">{html.escape(pill_txt)}</span>'
        f"</div>"
        for lbl, val, pill_txt, pill_cls, accent in kpi_items
    )
    render_html(f'<div class="kpi-grid">{cards_html}</div>')

    if total == 0:
        render_html(
            """
            <div class="glass-panel" style="text-align:center; padding:1.8rem 1.2rem;">
                <h3 style="margin:0 0 8px 0; color:#f8fafc;">Start your demo in one tap</h3>
                <p style="color:#94a3b8; max-width:520px; margin:0 auto;">
                    Add a student manually or load 8 sample students to unlock the 3D Constellation, rankings, and analytics charts.
                </p>
            </div>
            """
        )
        c_l, c_r = st.columns(2)
        with c_l:
            if st.button("⚡ Load 8 Demo Students", type="primary", use_container_width=True):
                seed_sample_students()
                st.rerun()
        with c_r:
            st.button(
                "➕ Add First Student",
                use_container_width=True,
                on_click=set_page,
                args=("Add Student",),
            )
    else:
        left_col, right_col = st.columns([1.6, 1.0], gap="medium")
        with left_col:
            render_html('<div class="section-heading">📊 Performance Snapshot</div>')
            tab_bar, tab_3d = st.tabs(["Latest Students", "3D Constellation"])
            with tab_bar:
                st.plotly_chart(
                    make_snapshot_bar(df_students),
                    use_container_width=True,
                    config=CHART_CFG_2D,
                )
            with tab_3d:
                st.plotly_chart(
                    make_constellation_fig(df_students),
                    use_container_width=True,
                    config=CHART_CFG_3D,
                )
                render_html(
                    '<div class="mobile-hint">Tip: Drag to rotate 3D view. On phones, swipe outside the chart to scroll the page.</div>'
                )

        with right_col:
            render_html('<div class="section-heading">🏆 Top Performers</div>')
            ranked = df_students.sort_values("health_index", ascending=False).head(5)
            rows_html = ""
            for i, row in enumerate(ranked.itertuples(), start=1):
                safe_name = html.escape(str(row.name))
                safe_roll = html.escape(str(row.roll_no))
                tcol = TIER_COLORS.get(row.tier, "#38bdf8")
                rows_html += (
                    f'<div class="student-row">'
                    f'<div class="student-row-top">'
                    f'<div class="student-info"><span class="student-name">#{i} {safe_name}</span>'
                    f'<span class="student-roll">({safe_roll})</span></div>'
                    f'<span class="kpi-pill" style="background:{tcol}22; color:{tcol}; border:1px solid {tcol}55;">{row.health_index:.1f}</span>'
                    f"</div>"
                    f'<div class="progress-track"><div class="progress-fill" style="width:{min(max(row.health_index, 4), 100)}%; background:{tcol};"></div></div>'
                    f"</div>"
                )
            render_html(rows_html)
            render_html(
                """
                <div class="section-heading" style="margin-top:14px;">🧠 Model Information</div>
                <div class="glass-panel">
                    <div style="font-weight:700; color:#f8fafc; margin-bottom:6px;">Random Forest Classifier</div>
                    <div style="font-size:0.86rem; color:#94a3b8; margin-bottom:10px;">
                        220 estimators trained on 900 balanced samples across 6 weighted learning indicators.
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
            <div class="hero-inner" style="padding:1.25rem 1.6rem;">
                <div>
                    <div class="hero-pill">STUDENT ONBOARDING</div>
                    <h1 class="hero-title" style="font-size:1.65rem;">Add or Update Student Record</h1>
                    <p class="hero-desc">Adjust the sliders to preview the live Health Index and recommended coaching plan.</p>
                </div>
            </div>
        </div>
        """
    )

    c1, c2 = st.columns([1.4, 1.0], gap="medium")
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
            participation = st.slider("Participation (1-10)", 1.0, 10.0, 7.0, 0.5)
        with s2:
            previous_marks = st.slider("Previous Marks (%)", 0.0, 100.0, 83.0, 1.0)
            assignments = st.slider("Assignments (%)", 0.0, 100.0, 82.0, 1.0)
            sleep_hours = st.slider("Sleep Hours / Day", 4.0, 10.0, 7.5, 0.5)

        b1, b2 = st.columns([1.25, 1])
        with b1:
            if st.button("💾 Save Student Record", type="primary", use_container_width=True):
                if not roll_no.strip() or not full_name.strip():
                    st.error("Please enter both Roll Number and Student Name.")
                else:
                    saved_score, saved_tier = upsert_student(
                        roll_no,
                        full_name,
                        attendance,
                        previous_marks,
                        study_hours,
                        assignments,
                        participation,
                        sleep_hours,
                    )
                    st.success(
                        f"Saved **{full_name}** ({roll_no}) — Health Index: **{saved_score}/100** | Tier: **{saved_tier}**"
                    )
                    st.balloons()
        with b2:
            if st.button("⚡ Load Demo Batch (8)", use_container_width=True):
                seed_sample_students()
                st.toast("Demo batch loaded!", icon="✅")
                st.rerun()

    with c2:
        live_score = compute_health_index(
            attendance, previous_marks, study_hours, assignments, participation, sleep_hours
        )
        live_tier = get_tier(live_score)
        st.plotly_chart(make_gauge(live_score, live_tier), use_container_width=True, config=CHART_CFG_2D)
        tips = generate_study_tips(
            attendance, previous_marks, study_hours, assignments, participation, sleep_hours
        )
        tips_html = "".join(f'<li style="margin-bottom:6px; color:#cbd5e1;">{html.escape(t)}</li>' for t in tips)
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
            <div class="hero-inner" style="padding:1.25rem 1.6rem;">
                <div>
                    <div class="hero-pill"><span class="live-dot"></span>WHAT-IF AI SIMULATOR</div>
                    <h1 class="hero-title" style="font-size:1.65rem;">AI Performance Predictor</h1>
                    <p class="hero-desc">Load an existing student or adjust indicators to check tier probabilities and download a PDF report.</p>
                </div>
            </div>
        </div>
        """
    )

    preset_row = None
    if not df_students.empty:
        preset_map = {
            f"{r.name} ({r.roll_no})": r.roll_no for r in df_students.itertuples()
        }
        chosen = st.selectbox(
            "Quick-fill from saved students (Optional):",
            ["Custom Input"] + list(preset_map.keys()),
        )
        if chosen != "Custom Input":
            roll_pick = preset_map[chosen]
            preset_row = df_students[df_students["roll_no"] == roll_pick].iloc[0]

    left_p, right_p = st.columns([1.1, 1.35], gap="medium")
    with left_p:
        render_html('<div class="section-heading">🎛️ Input Indicators</div>')
        p_name = st.text_input(
            "Report Student Name",
            value=str(preset_row["name"]) if preset_row is not None else "Demo Student",
        )
        p_roll = st.text_input(
            "Report Roll No",
            value=str(preset_row["roll_no"]) if preset_row is not None else "GT-2026",
        )
        p_att = st.slider("Attendance (%)", 0.0, 100.0, float(preset_row["attendance"]) if preset_row is not None else 82.0, 1.0, key="p_att")
        p_marks = st.slider("Previous Marks (%)", 0.0, 100.0, float(preset_row["previous_marks"]) if preset_row is not None else 78.0, 1.0, key="p_marks")
        p_study = st.slider("Study Hours / Day", 0.0, 12.0, float(preset_row["study_hours"]) if preset_row is not None else 5.0, 0.5, key="p_study")
        p_asn = st.slider("Assignments (%)", 0.0, 100.0, float(preset_row["assignments"]) if preset_row is not None else 80.0, 1.0, key="p_asn")
        p_part = st.slider("Participation (1-10)", 1.0, 10.0, float(preset_row["participation"]) if preset_row is not None else 7.0, 0.5, key="p_part")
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
                    <div style="font-size:0.72rem; font-family:'JetBrains Mono',monospace; color:#94a3b8; letter-spacing:0.08em;">PREDICTED PERFORMANCE TIER</div>
                    <div style="font-size:1.65rem; font-weight:800; color:{tcol}; margin-top:2px;">{pred_tier}</div>
                </div>
                <div style="text-align:right;">
                    <div style="font-size:0.74rem; color:#94a3b8;">Model Confidence</div>
                    <div style="font-size:1.4rem; font-weight:800; color:#f8fafc;">{prob_map[pred_tier]:.1f}%</div>
                </div>
            </div>
            """
        )

        g_col, prob_col = st.columns([1, 1.15])
        with g_col:
            st.plotly_chart(make_gauge(hi_score, pred_tier), use_container_width=True, config=CHART_CFG_2D)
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
            prob_fig.update_xaxes(range=[0, 122], gridcolor="rgba(148,163,184,0.12)", title="Probability (%)")
            prob_fig.update_yaxes(showgrid=False, automargin=True)
            prob_fig.update_layout(title=dict(text="Tier Probability Spread", x=0.02, font=dict(size=14)))
            st.plotly_chart(apply_dark_plotly(prob_fig, height=255), use_container_width=True, config=CHART_CFG_2D)

        tips_html = "".join(f'<li style="margin-bottom:6px; color:#cbd5e1;">{html.escape(t)}</li>' for t in tips)
        render_html(
            f"""
            <div class="glass-panel">
                <div style="font-weight:700; color:#f8fafc; margin-bottom:6px;">🎯 Recommended Action Plan</div>
                <ul style="padding-left:18px; margin:0; font-size:0.9rem;">{tips_html}</ul>
            </div>
            """
        )

        safe_file_roll = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in p_roll.strip()) or "student"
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
                file_name=f"EduPulse_{safe_file_roll}_Report.pdf",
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
                "⬇️ Download Text Summary",
                data=summary_txt.encode("utf-8"),
                file_name=f"EduPulse_{safe_file_roll}_Report.txt",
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
            <div class="hero-inner" style="padding:1.25rem 1.6rem;">
                <div>
                    <div class="hero-pill">DEEP INSIGHTS & DIAGNOSTICS</div>
                    <h1 class="hero-title" style="font-size:1.65rem;">Analytics & Model Intelligence</h1>
                    <p class="hero-desc">3D clustering, cohort correlations, feature importance, and confusion matrix diagnostics.</p>
                </div>
            </div>
        </div>
        """
    )

    t1, t2, t3 = st.tabs(["📊 Cohort Patterns", "🌌 3D Constellation", "🧠 Model Diagnostics"])
    with t1:
        if len(df_students) < 2:
            st.warning("Add at least 2 students (or click Load Demo Batch in sidebar) to render distributions and correlation heatmaps.")
            if st.button("⚡ Load 8 Demo Students", type="primary"):
                seed_sample_students()
                st.rerun()
        else:
            a1, a2 = st.columns(2, gap="medium")
            with a1:
                st.plotly_chart(make_tier_donut(df_students), use_container_width=True, config=CHART_CFG_2D)
            with a2:
                st.plotly_chart(make_corr_heatmap(df_students), use_container_width=True, config=CHART_CFG_2D)

    with t2:
        st.plotly_chart(make_constellation_fig(df_students), use_container_width=True, config=CHART_CFG_3D)
        render_html(
            '<div class="mobile-hint">Tip: Drag to rotate 3D view. On phones, swipe outside the chart to scroll the page.</div>'
        )
        if len(df_students) < 3:
            st.info("Load the 8-student Demo Batch from the sidebar for richer 3D clusters.")

    with t3:
        m1, m2 = st.columns(2, gap="medium")
        with m1:
            imp_fig = go.Figure(
                go.Bar(
                    x=feat_importances.values * 100,
                    y=feat_importances.index,
                    orientation="h",
                    text=[f"{v * 100:.1f}%" for v in feat_importances.values],
                    textposition="outside",
                    marker=dict(color="#38bdf8"),
                )
            )
            imp_fig.update_layout(title=dict(text="Feature Importance", x=0.02, font=dict(size=14)))
            imp_fig.update_xaxes(range=[0, max(feat_importances.values * 100) + 14], title="Weight (%)")
            imp_fig.update_yaxes(automargin=True)
            st.plotly_chart(apply_dark_plotly(imp_fig, height=330), use_container_width=True, config=CHART_CFG_2D)
        with m2:
            st.plotly_chart(make_conf_matrix_fig(conf_matrix, model_acc), use_container_width=True, config=CHART_CFG_2D)


# ============================================================
# PAGE 5: STUDENT RECORDS
# ============================================================
elif page == "Student Records":
    render_html(
        """
        <div class="hero-shell">
            <div class="hero-inner" style="padding:1.25rem 1.6rem;">
                <div>
                    <div class="hero-pill">SQLITE DATABASE MANAGER</div>
                    <h1 class="hero-title" style="font-size:1.65rem;">Student Records</h1>
                    <p class="hero-desc">Search, filter, sort, export CSV, or manage saved student records (swipe table left/right on phone).</p>
                </div>
            </div>
        </div>
        """
    )

    if df_students.empty:
        st.info("No records yet. Add a student or load the 8-student demo batch.")
        if st.button("⚡ Load 8 Demo Students", type="primary"):
            seed_sample_students()
            st.rerun()
    else:
        f1, f2, f3 = st.columns([1.5, 1.2, 1])
        with f1:
            q = st.text_input("Search Name or Roll No:", placeholder="Type name or roll...")
        with f2:
            selected_tiers = st.multiselect("Filter Tier:", TIERS, default=TIERS)
        with f3:
            sort_opt = st.selectbox("Sort by:", ["Newest", "Health Index ↓", "Marks ↓", "Attendance ↓"])

        filtered = df_students[df_students["tier"].isin(selected_tiers)].copy()
        if q.strip():
            mask = filtered["name"].str.contains(q.strip(), case=False, na=False, regex=False) | filtered[
                "roll_no"
            ].str.contains(q.strip(), case=False, na=False, regex=False)
            filtered = filtered[mask]

        if sort_opt == "Health Index ↓":
            filtered = filtered.sort_values("health_index", ascending=False)
        elif sort_opt == "Marks ↓":
            filtered = filtered.sort_values("previous_marks", ascending=False)
        elif sort_opt == "Attendance ↓":
            filtered = filtered.sort_values("attendance", ascending=False)

        display_cols = [
            "roll_no",
            "name",
            "attendance",
            "previous_marks",
            "study_hours",
            "assignments",
            "participation",
            "sleep_hours",
            "health_index",
            "tier",
            "created_at",
        ]
        st.dataframe(
            filtered[display_cols],
            use_container_width=True,
            hide_index=True,
            column_config={
                "roll_no": "Roll",
                "name": "Student",
                "attendance": st.column_config.NumberColumn("Att %", format="%.0f%%"),
                "previous_marks": st.column_config.NumberColumn("Marks %", format="%.0f%%"),
                "study_hours": st.column_config.NumberColumn("Study h", format="%.1f"),
                "assignments": st.column_config.NumberColumn("Asgn %", format="%.0f%%"),
                "participation": st.column_config.NumberColumn("Part /10", format="%.1f"),
                "sleep_hours": st.column_config.NumberColumn("Sleep h", format="%.1f"),
                "health_index": st.column_config.NumberColumn("Score", format="%.1f"),
                "tier": "Tier",
                "created_at": "Updated",
            },
        )

        d1, d2, d3 = st.columns([1.1, 1.2, 1])
        with d1:
            csv_data = filtered[display_cols].to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Export CSV",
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
            if st.button("Clear All Records", type="secondary"):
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
            <div class="hero-inner" style="padding:1.35rem 1.8rem;">
                <div>
                    <div class="hero-pill">PROJECT DOCUMENTATION • GT EDITION 2026</div>
                    <h1 class="hero-title" style="font-size:1.75rem;">EduPulse AI — Architecture & Features</h1>
                    <p class="hero-desc">Responsive AI/ML academic analytics platform engineered to run smoothly across phones, tablets, and laptops.</p>
                </div>
            </div>
        </div>
        """
    )

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        render_html(
            """
            <div class="glass-panel">
                <h3 style="margin-top:0; color:#f8fafc;">🚀 Key Capabilities</h3>
                <ul style="color:#cbd5e1; line-height:1.72; padding-left:18px; font-size:0.92rem;">
                    <li><strong>Cross-Device UI:</strong> Adaptive desktop sidebar + mobile quick switcher, 2-column mobile KPI grid, and touch-safe charts.</li>
                    <li><strong>3D Constellation Explorer:</strong> Interactive Plotly 3D scatter mapping attendance, marks, study hours, and benchmarks.</li>
                    <li><strong>Random Forest Predictor:</strong> 220-tree classifier across 6 indicators with probability spread charts.</li>
                    <li><strong>Automated PDF Diagnostics:</strong> One-click downloadable ReportLab report with tailored action plans.</li>
                    <li><strong>SQLite CRUD & CSV Export:</strong> Searchable, filterable student records with one-click 8-student demo batch.</li>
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
                </div>
                <div style="color:#94a3b8; font-size:0.88rem; line-height:1.6;">
                    Built by <strong style="color:#f8fafc;">Gaurvendra Tripathi (GT Analytics)</strong> as an end-to-end AI/ML project (2026). Uses 900 balanced synthetic samples for live demonstration; swap in real institutional CSVs seamlessly.
                    <br/><br/>
                    <strong>Viewing tip:</strong> For PDF downloads on mobile, open the link directly in Chrome or Safari rather than an in-app browser.
                </div>
            </div>
            """
        )
