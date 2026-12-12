import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Airfare Intelligence",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Data" / "airfare_data.csv"

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {
    --glass-surface: rgba(255, 255, 255, 0.06);
    --glass-border: rgba(255, 255, 255, 0.14);
    --glass-specular: rgba(255, 255, 255, 0.28);
    --text-primary: #F8FAFC;
    --text-secondary: #A1A8B3;
    --text-muted: #6E7684;
}

/* Rich Layered Graphite Mesh Canvas so blur visibly refracts light */
.stApp {
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Inter", sans-serif;
    color: var(--text-primary);
    background-color: #080A0D;
    background-image:
        radial-gradient(circle at 14% 12%, rgba(190, 210, 235, 0.20) 0%, transparent 34%),
        radial-gradient(circle at 86% 16%, rgba(120, 165, 215, 0.16) 0%, transparent 36%),
        radial-gradient(circle at 46% 54%, rgba(155, 170, 190, 0.12) 0%, transparent 40%),
        radial-gradient(circle at 82% 86%, rgba(205, 215, 230, 0.15) 0%, transparent 34%),
        linear-gradient(145deg, #06080A 0%, #10141B 50%, #07090D 100%);
    background-attachment: fixed;
}

/* Hide Default Streamlit Toolbar, Deploy Button & Collapse Arrow */
#MainMenu,
footer,
[data-testid="stHeader"],
[data-testid="stToolbar"],
[data-testid="stDecoration"],
[data-testid="stStatusWidget"],
[data-testid="stSidebarCollapsedControl"],
[data-testid="stSidebarCollapseButton"],
button[kind="header"] {
    display: none !important;
    visibility: hidden !important;
}

.block-container {
    max-width: 1480px;
    padding-top: 1.75rem;
    padding-bottom: 3rem;
    padding-left: 2.2rem;
    padding-right: 2.2rem;
}

/* ==================== LOCKED TRANSLUCENT SIDEBAR ==================== */
section[data-testid="stSidebar"] {
    background: rgba(18, 21, 28, 0.54) !important;
    backdrop-filter: blur(38px) saturate(185%) !important;
    -webkit-backdrop-filter: blur(38px) saturate(185%) !important;
    border-right: 1px solid var(--glass-border) !important;
    box-shadow: inset -1px 0 0 rgba(255, 255, 255, 0.08), 14px 0 42px rgba(0, 0, 0, 0.38) !important;
    min-width: 270px !important;
    max-width: 270px !important;
    transform: none !important;
    visibility: visible !important;
}

section[data-testid="stSidebar"] > div:first-child {
    background: transparent !important;
    padding-top: 1.65rem;
    padding-left: 1rem;
    padding-right: 1rem;
}

/* Sidebar Navigation Pills */
[data-testid="stSidebar"] [data-testid="stRadio"] > label {
    display: none !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] {
    gap: 8px;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"] {
    background: rgba(255, 255, 255, 0.03);
    border: 1px solid rgba(255, 255, 255, 0.06);
    border-radius: 14px;
    padding: 11px 14px;
    margin: 0;
    backdrop-filter: blur(18px);
    -webkit-backdrop-filter: blur(18px);
    transition: all 0.2s cubic-bezier(0.25, 0.8, 0.25, 1);
    cursor: pointer;
    display: flex;
    align-items: center;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:hover {
    background: rgba(255, 255, 255, 0.08);
    border-color: rgba(255, 255, 255, 0.16);
}

[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) {
    background: linear-gradient(135deg, rgba(255, 255, 255, 0.18), rgba(255, 255, 255, 0.07));
    border: 1px solid rgba(255, 255, 255, 0.30);
    box-shadow:
        inset 0 1px 0 rgba(255, 255, 255, 0.35),
        0 8px 22px rgba(0, 0, 0, 0.28);
}

[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"] > div:first-child {
    display: none !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"] p {
    font-size: 0.9rem !important;
    font-weight: 500 !important;
    color: var(--text-secondary) !important;
    display: flex;
    align-items: center;
    gap: 11px;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) p {
    color: #FFFFFF !important;
    font-weight: 600 !important;
}

/* Crisp SVG Icons per Nav Item */
[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:nth-of-type(1) p::before {
    content: "";
    width: 16px;
    height: 16px;
    display: inline-block;
    background: currentColor;
    -webkit-mask: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Crect x='3' y='3' width='7' height='7' rx='1.5'/%3E%3Crect x='14' y='3' width='7' height='7' rx='1.5'/%3E%3Crect x='14' y='14' width='7' height='7' rx='1.5'/%3E%3Crect x='3' y='14' width='7' height='7' rx='1.5'/%3E%3C/svg%3E") no-repeat center / contain;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:nth-of-type(2) p::before {
    content: "";
    width: 16px;
    height: 16px;
    display: inline-block;
    background: currentColor;
    -webkit-mask: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Ccircle cx='11' cy='11' r='8'/%3E%3Cpath d='m21 21-4.3-4.3'/%3E%3C/svg%3E") no-repeat center / contain;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:nth-of-type(3) p::before {
    content: "";
    width: 16px;
    height: 16px;
    display: inline-block;
    background: currentColor;
    -webkit-mask: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M3 17l6-6 4 4 8-8'/%3E%3Cpath d='M17 7h4v4'/%3E%3C/svg%3E") no-repeat center / contain;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:nth-of-type(4) p::before {
    content: "";
    width: 16px;
    height: 16px;
    display: inline-block;
    background: currentColor;
    -webkit-mask: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cellipse cx='12' cy='5' rx='9' ry='3'/%3E%3Cpath d='M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5'/%3E%3Cpath d='M3 12c0 1.66 4 3 9 3s9-1.34 9-3'/%3E%3C/svg%3E") no-repeat center / contain;
}

/* ==================== LIQUID GLASS CONTAINERS & CARDS ==================== */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: linear-gradient(145deg, rgba(255, 255, 255, 0.085) 0%, rgba(255, 255, 255, 0.025) 100%) !important;
    border: 1px solid var(--glass-border) !important;
    border-radius: 22px !important;
    padding: 18px 20px !important;
    backdrop-filter: blur(34px) saturate(170%) !important;
    -webkit-backdrop-filter: blur(34px) saturate(170%) !important;
    box-shadow:
        inset 0 1px 0 0 var(--glass-specular),
        inset 0 0 24px rgba(255, 255, 255, 0.02),
        0 16px 38px -10px rgba(0, 0, 0, 0.45) !important;
    transition: border-color 0.25s ease;
}

[data-testid="stVerticalBlockBorderWrapper"]:hover {
    border-color: rgba(255, 255, 255, 0.22) !important;
}

/* KPI Metric Cards */
div[data-testid="stMetric"] {
    background: linear-gradient(145deg, rgba(255, 255, 255, 0.085) 0%, rgba(255, 255, 255, 0.025) 100%) !important;
    border: 1px solid var(--glass-border) !important;
    border-radius: 20px !important;
    padding: 16px 19px !important;
    backdrop-filter: blur(32px) saturate(165%) !important;
    -webkit-backdrop-filter: blur(32px) saturate(165%) !important;
    box-shadow:
        inset 0 1px 0 0 var(--glass-specular),
        0 12px 30px rgba(0, 0, 0, 0.35) !important;
}

div[data-testid="stMetricLabel"] p {
    color: var(--text-secondary) !important;
    font-size: 0.74rem !important;
    font-weight: 600 !important;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}

div[data-testid="stMetricValue"] {
    color: #FFFFFF !important;
    font-size: 1.7rem !important;
    font-weight: 700 !important;
    letter-spacing: -0.03em;
}

/* ==================== TRUE TRANSLUCENT DROPDOWNS & POPOVERS ==================== */
div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    background: rgba(255, 255, 255, 0.06) !important;
    backdrop-filter: blur(24px) saturate(165%) !important;
    -webkit-backdrop-filter: blur(24px) saturate(165%) !important;
    border: 1px solid rgba(255, 255, 255, 0.16) !important;
    border-radius: 13px !important;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.20) !important;
    outline: none !important;
    transition: all 0.2s ease !important;
}

div[data-baseweb="select"] > div:hover,
div[data-baseweb="select"] > div:focus-within,
div[data-baseweb="input"] > div:hover,
div[data-baseweb="input"] > div:focus-within {
    background: rgba(255, 255, 255, 0.11) !important;
    border-color: rgba(255, 255, 255, 0.34) !important;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.28), 0 0 0 2px rgba(255, 255, 255, 0.08) !important;
}

div[data-baseweb="select"] *,
div[data-baseweb="input"] input {
    color: #F8FAFC !important;
    font-size: 0.86rem !important;
    background-color: transparent !important;
}

/* Force Translucent Frosted Glass on Open Dropdown Portal & All Nested Containers */
[data-baseweb="popover"],
[data-baseweb="popover"] > div,
[data-baseweb="popover"] > div > div,
[data-baseweb="menu"],
ul[role="listbox"],
div[role="listbox"] {
    background: rgba(24, 28, 36, 0.44) !important;
    background-color: rgba(24, 28, 36, 0.44) !important;
    backdrop-filter: blur(32px) saturate(190%) !important;
    -webkit-backdrop-filter: blur(32px) saturate(190%) !important;
    border: 1px solid rgba(255, 255, 255, 0.20) !important;
    border-radius: 16px !important;
    box-shadow:
        inset 0 1px 0 rgba(255, 255, 255, 0.26),
        0 22px 50px rgba(0, 0, 0, 0.55) !important;
}

/* Remove double borders inside nested popover divs */
[data-baseweb="popover"] > div,
[data-baseweb="popover"] > div > div,
ul[role="listbox"] {
    border: none !important;
    box-shadow: none !important;
}

li[role="option"] {
    background: transparent !important;
    background-color: transparent !important;
    color: #E2E8F0 !important;
    border-radius: 10px !important;
    margin: 3px 6px !important;
    padding: 8px 12px !important;
    transition: background 0.15s ease !important;
}

li[role="option"]:hover,
li[role="option"][aria-selected="true"] {
    background: rgba(255, 255, 255, 0.16) !important;
    background-color: rgba(255, 255, 255, 0.16) !important;
    color: #FFFFFF !important;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.22) !important;
}

/* Sliders (Silver Glass instead of Red) */
[data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"] {
    background-color: #FFFFFF !important;
    border: 2px solid rgba(255, 255, 255, 0.65) !important;
    box-shadow: 0 2px 10px rgba(0, 0, 0, 0.5) !important;
}

[data-testid="stSlider"] [data-baseweb="slider"] > div > div:nth-child(2) {
    background: linear-gradient(90deg, rgba(255, 255, 255, 0.45), rgba(255, 255, 255, 0.92)) !important;
}

[data-testid="stSlider"] [data-testid="stThumbValue"] {
    color: #E2E8F0 !important;
}

/* Glass Buttons */
.stButton > button,
.stDownloadButton > button {
    background: linear-gradient(135deg, rgba(255, 255, 255, 0.14), rgba(255, 255, 255, 0.05)) !important;
    color: #F8FAFC !important;
    border: 1px solid rgba(255, 255, 255, 0.18) !important;
    border-radius: 13px !important;
    font-size: 0.84rem !important;
    font-weight: 600 !important;
    padding: 0.48rem 1rem !important;
    backdrop-filter: blur(22px) !important;
    -webkit-backdrop-filter: blur(22px) !important;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.25), 0 6px 18px rgba(0, 0, 0, 0.25) !important;
    transition: all 0.2s ease !important;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background: linear-gradient(135deg, rgba(255, 255, 255, 0.24), rgba(255, 255, 255, 0.10)) !important;
    border-color: rgba(255, 255, 255, 0.34) !important;
    color: #FFFFFF !important;
}

/* Header & Typography */
.page-header {
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    padding-bottom: 1.1rem;
    margin-bottom: 1.35rem;
    border-bottom: 1px solid rgba(255, 255, 255, 0.09);
}

.page-title {
    font-size: 1.85rem;
    font-weight: 700;
    letter-spacing: -0.03em;
    color: #F8FAFC;
    margin: 0;
    line-height: 1.15;
}

.page-subtitle {
    font-size: 0.88rem;
    color: var(--text-secondary);
    margin: 4px 0 0 0;
}

.card-title {
    font-size: 1rem;
    font-weight: 600;
    color: #F1F5F9;
    margin: 0 0 2px 0;
}

.card-subtitle {
    font-size: 0.78rem;
    color: var(--text-secondary);
    margin: 0 0 12px 0;
}

.status-chip {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 6px 13px;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.07);
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
    border: 1px solid rgba(255, 255, 255, 0.15);
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.20);
    font-size: 0.75rem;
    font-weight: 500;
    color: #E2E8F0;
}

.status-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #34D399;
    box-shadow: 0 0 8px rgba(52, 211, 153, 0.75);
}

/* Dataframe */
[data-testid="stDataFrame"] {
    border: 1px solid var(--glass-border);
    border-radius: 14px;
    overflow: hidden;
}

.app-footer {
    margin-top: 2.5rem;
    padding-top: 1.2rem;
    border-top: 1px solid rgba(255, 255, 255, 0.08);
    color: var(--text-muted);
    font-size: 0.78rem;
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
}
</style>
""", unsafe_allow_html=True)

# ==================== LOAD & CACHE DATA ====================
@st.cache_data(show_spinner=False)
def load_data(path: str) -> pd.DataFrame:
    data = pd.read_csv(path)
    data.columns = [str(c).strip().lower().replace(" ", "_") for c in data.columns]
    for col in ["price", "duration", "days_left"]:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna(subset=["price", "duration", "days_left"]).copy()
    data["route"] = (
        data["source_city"].astype(str) + " → " + data["destination_city"].astype(str)
    )
    return data


if not DATA_PATH.exists():
    st.error("Dataset file `Data/airfare_data.csv` not found.")
    st.stop()

try:
    df = load_data(str(DATA_PATH))
except Exception as exc:
    st.error(f"Dataset load error: {exc}")
    st.stop()

required = {
    "airline", "source_city", "departure_time", "stops",
    "arrival_time", "destination_city", "class",
    "duration", "days_left", "price"
}
missing = required - set(df.columns)
if missing:
    st.error("Missing columns: " + ", ".join(sorted(missing)))
    st.stop()


def rupees(value) -> str:
    return f"₹{value:,.0f}" if pd.notna(value) else "—"


def style_chart(fig, height=300):
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family='-apple-system, BlinkMacSystemFont, "Inter", sans-serif',
            color="#CBD5E1",
            size=12,
        ),
        margin=dict(l=6, r=6, t=10, b=6),
        height=height,
        xaxis=dict(
            gridcolor="rgba(255,255,255,0.06)",
            zerolinecolor="rgba(255,255,255,0.06)",
            tickfont=dict(color="#94A3B8"),
        ),
        yaxis=dict(
            gridcolor="rgba(255,255,255,0.06)",
            zerolinecolor="rgba(255,255,255,0.06)",
            tickfont=dict(color="#94A3B8"),
        ),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            font=dict(color="#CBD5E1"),
        ),
        hoverlabel=dict(
            bgcolor="rgba(22, 26, 33, 0.85)",
            bordercolor="rgba(255,255,255,0.22)",
            font=dict(color="#F8FAFC", size=12),
        ),
    )
    return fig


def render_header(title: str, subtitle: str):
    st.markdown(
        f"""
        <div class="page-header">
            <div>
                <h1 class="page-title">{title}</h1>
                <p class="page-subtitle">{subtitle}</p>
            </div>
            <div class="status-chip">
                <span class="status-dot"></span>
                <span>{len(df):,} Records Indexed</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ==================== LOCKED SIDEBAR NAVIGATION ====================
with st.sidebar:
    st.markdown(
        """
        <div style="display: flex; align-items: center; gap: 11px; padding: 0 4px 18px 4px; border-bottom: 1px solid rgba(255,255,255,0.08); margin-bottom: 16px;">
            <div style="
                width: 38px; height: 38px; border-radius: 12px;
                background: linear-gradient(135deg, rgba(255,255,255,0.24), rgba(255,255,255,0.06));
                border: 1px solid rgba(255,255,255,0.28);
                box-shadow: inset 0 1px 0 rgba(255,255,255,0.38);
                display: flex; align-items: center; justify-content: center;
            ">
                <svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="#F8FAFC" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                    <path d="M17.8 19.2 16 11l3.5-3.5C21 6 21.5 4 21 3c-1-.5-3 0-4.5 1.5L13 8 4.8 6.2c-.5-.1-.9.1-1.1.5l-.3.5c-.2.5-.1 1 .3 1.3L9 12l-2 3H4l-1 1 3 2 2 3 1-1v-3l3-2 3.5 5.3c.3.4.8.5 1.3.3l.5-.2c.4-.3.6-.7.5-1.2z"/>
                </svg>
            </div>
            <div>
                <div style="font-size: 1.06rem; font-weight: 700; color: #F8FAFC; letter-spacing: -0.02em; line-height: 1.15;">
                    Airfare Intelligence
                </div>
                <div style="font-size: 0.72rem; color: #8B93A1; margin-top: 2px;">
                    Domestic Flight Analytics
                </div>
            </div>
        </div>
        <div style="font-size: 0.68rem; font-weight: 600; color: #6E7684; letter-spacing: 0.08em; text-transform: uppercase; padding: 0 6px 8px 6px;">
            Workspace
        </div>
        """,
        unsafe_allow_html=True,
    )

    page = st.radio(
        "Workspace",
        [
            "Fare Analytics",
            "Fare Explorer",
            "Route Intelligence",
            "Dataset Explorer",
        ],
        label_visibility="collapsed",
    )

    st.markdown("<div style='height: 22px;'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown(
            f"""
            <div style="font-size: 0.68rem; color: #9CA3AF; text-transform: uppercase; letter-spacing: 0.06em;">
                Dataset Snapshot
            </div>
            <div style="font-size: 1rem; font-weight: 600; color: #F8FAFC; margin-top: 4px;">
                {df['source_city'].nunique()} Cities · {df['airline'].nunique()} Carriers
            </div>
            <div style="font-size: 0.75rem; color: #8B93A1; margin-top: 4px;">
                Lead window: {int(df['days_left'].min())}–{int(df['days_left'].max())} days
            </div>
            """,
            unsafe_allow_html=True,
        )


# ==================== 1. FARE ANALYTICS (DASHBOARD) ====================
if page == "Fare Analytics":
    render_header(
        "Fare Analytics",
        "Historical ticket pricing across Indian domestic carriers, cabin classes, and booking windows.",
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Flight Records", f"{len(df):,}")
    c2.metric("Carriers", f"{df['airline'].nunique()}")
    c3.metric("Active Routes", f"{df['route'].nunique()}")
    c4.metric("Mean Fare", rupees(df["price"].mean()))

    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

    # Modern Asymmetric Bento Grid Row 1
    col_left, col_right = st.columns([1.45, 1], gap="medium")

    with col_left:
        with st.container(border=True):
            st.markdown(
                '<div class="card-title">Median Fare by Carrier</div>'
                '<div class="card-subtitle">Typical historical ticket price across airlines</div>',
                unsafe_allow_html=True,
            )
            chart_data = (
                df.groupby("airline", as_index=False)["price"]
                .median()
                .sort_values("price", ascending=False)
            )
            fig = px.bar(
                chart_data,
                x="airline",
                y="price",
                color="price",
                color_continuous_scale=["#64748B", "#94A3B8", "#E2E8F0"],
                labels={"price": "Median Fare (₹)", "airline": ""},
            )
            fig.update_coloraxes(showscale=False)
            fig.update_traces(marker_line_width=0)
            st.plotly_chart(style_chart(fig, 295), use_container_width=True, config={"displayModeBar": False})

    with col_right:
        with st.container(border=True):
            st.markdown(
                '<div class="card-title">Cabin Class Share</div>'
                '<div class="card-subtitle">Economy vs Business inventory split</div>',
                unsafe_allow_html=True,
            )
            class_data = (
                df["class"]
                .value_counts()
                .rename_axis("class")
                .reset_index(name="records")
            )
            fig = px.pie(
                class_data,
                names="class",
                values="records",
                hole=0.72,
                color_discrete_sequence=["#E2E8F0", "#64748B", "#334155"],
            )
            fig.update_traces(
                textposition="inside",
                textinfo="percent",
                marker=dict(line=dict(color="rgba(15,18,24,0.8)", width=2)),
            )
            st.plotly_chart(style_chart(fig, 295), use_container_width=True, config={"displayModeBar": False})

    st.markdown("<div style='height: 6px;'></div>", unsafe_allow_html=True)

    # Modern Asymmetric Bento Grid Row 2
    col_left, col_right = st.columns([1.45, 1], gap="medium")

    with col_left:
        with st.container(border=True):
            st.markdown(
                '<div class="card-title">Booking Lead Time Curve</div>'
                '<div class="card-subtitle">Average fare movement by days remaining before departure</div>',
                unsafe_allow_html=True,
            )
            trend = (
                df.groupby("days_left", as_index=False)["price"]
                .mean()
                .sort_values("days_left")
            )
            fig = px.area(
                trend,
                x="days_left",
                y="price",
                labels={"days_left": "Days Before Departure", "price": "Average Fare (₹)"},
            )
            fig.update_traces(
                line=dict(color="#E2E8F0", width=2.5),
                fillcolor="rgba(226, 232, 240, 0.10)",
            )
            st.plotly_chart(style_chart(fig, 285), use_container_width=True, config={"displayModeBar": False})

    with col_right:
        with st.container(border=True):
            st.markdown(
                '<div class="card-title">Highest Average-Fare Routes</div>'
                '<div class="card-subtitle">Top 8 city pairs ranked by mean fare</div>',
                unsafe_allow_html=True,
            )
            routes = (
                df.groupby("route", as_index=False)["price"]
                .mean()
                .nlargest(8, "price")
                .sort_values("price")
            )
            fig = px.bar(
                routes,
                x="price",
                y="route",
                orientation="h",
                color="price",
                color_continuous_scale=["#64748B", "#94A3B8", "#E2E8F0"],
                labels={"price": "Average Fare (₹)", "route": ""},
            )
            fig.update_coloraxes(showscale=False)
            st.plotly_chart(style_chart(fig, 285), use_container_width=True, config={"displayModeBar": False})


# ==================== 2. FARE EXPLORER ====================
elif page == "Fare Explorer":
    render_header(
        "Fare Explorer",
        "Filter historical schedules, inspect lowest fares, and export matching flights.",
    )

    min_days, max_days = int(df["days_left"].min()), int(df["days_left"].max())
    low_price, high_price = float(df["price"].min()), float(df["price"].max())

    def reset_filters():
        st.session_state["fx_origin"] = "Any"
        st.session_state["fx_destination"] = "Any"
        st.session_state["fx_airline"] = "Any"
        st.session_state["fx_class"] = "Any"
        st.session_state["fx_dep"] = "Any"
        st.session_state["fx_stops"] = "Any"
        st.session_state["fx_days"] = (min_days, max_days)
        st.session_state["fx_price"] = (low_price, high_price)

    with st.container(border=True):
        top_bar_l, top_bar_r = st.columns([4.5, 1])
        with top_bar_l:
            st.markdown(
                '<div class="card-title">Search Parameters</div>'
                '<div class="card-subtitle">Filter by corridor, carrier, cabin, and booking window</div>',
                unsafe_allow_html=True,
            )
        with top_bar_r:
            st.button("Reset All", on_click=reset_filters, use_container_width=True)

        # Compact 6-Column Filter Dock for Zero Excessive Scrolling
        f1, f2, f3, f4, f5, f6 = st.columns(6)
        with f1:
            origin = st.selectbox(
                "Origin",
                ["Any"] + sorted(df["source_city"].dropna().astype(str).unique()),
                key="fx_origin",
            )
        with f2:
            destination = st.selectbox(
                "Destination",
                ["Any"] + sorted(df["destination_city"].dropna().astype(str).unique()),
                key="fx_destination",
            )
        with f3:
            airline_pick = st.selectbox(
                "Airline",
                ["Any"] + sorted(df["airline"].dropna().astype(str).unique()),
                key="fx_airline",
            )
        with f4:
            class_pick = st.selectbox(
                "Cabin",
                ["Any"] + sorted(df["class"].dropna().astype(str).unique()),
                key="fx_class",
            )
        with f5:
            dep_pick = st.selectbox(
                "Departure",
                ["Any"] + sorted(df["departure_time"].dropna().astype(str).unique()),
                key="fx_dep",
            )
        with f6:
            stop_pick = st.selectbox(
                "Stops",
                ["Any"] + sorted(df["stops"].dropna().astype(str).unique()),
                key="fx_stops",
            )

        s1, s2 = st.columns(2, gap="large")
        with s1:
            day_range = st.slider(
                "Days Before Departure",
                min_days,
                max_days,
                (min_days, max_days),
                key="fx_days",
            )
        with s2:
            if low_price < high_price:
                step_price = max(1.0, float(round((high_price - low_price) / 100)))
                price_range = st.slider(
                    "Fare Range (₹)",
                    low_price,
                    high_price,
                    (low_price, high_price),
                    step=step_price,
                    key="fx_price",
                )
            else:
                price_range = (low_price, high_price)

    result = df.copy()
    if origin != "Any":
        result = result[result["source_city"].astype(str) == origin]
    if destination != "Any":
        result = result[result["destination_city"].astype(str) == destination]
    if airline_pick != "Any":
        result = result[result["airline"].astype(str) == airline_pick]
    if class_pick != "Any":
        result = result[result["class"].astype(str) == class_pick]
    if dep_pick != "Any":
        result = result[result["departure_time"].astype(str) == dep_pick]
    if stop_pick != "Any":
        result = result[result["stops"].astype(str) == stop_pick]

    result = result[
        result["days_left"].between(day_range[0], day_range[1])
        & result["price"].between(price_range[0], price_range[1])
    ]

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Matching Flights", f"{len(result):,}")
    m2.metric("Average Fare", rupees(result["price"].mean()) if len(result) else "—")
    m3.metric("Lowest Fare", rupees(result["price"].min()) if len(result) else "—")
    m4.metric("Median Fare", rupees(result["price"].median()) if len(result) else "—")

    if result.empty:
        st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown(
                '<div class="card-title">No Matching Flights</div>'
                '<div class="card-subtitle">Broaden your origin, destination, cabin, or fare range to view records.</div>',
                unsafe_allow_html=True,
            )
    else:
        best = result.loc[result["price"].idxmin()]
        st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)

        with st.container(border=True):
            b_left, b_right = st.columns([2, 1])
            with b_left:
                st.markdown(
                    f"""
                    <div style="font-size: 0.7rem; color: #9CA3AF; text-transform: uppercase; letter-spacing: 0.08em;">
                        Lowest Recorded Fare in Selection
                    </div>
                    <div style="font-size: 2.1rem; font-weight: 700; color: #FFFFFF; letter-spacing: -0.03em; margin: 2px 0;">
                        {rupees(best['price'])}
                    </div>
                    <div style="font-size: 0.9rem; color: #D1D5DB;">
                        {best['airline']} · {best['source_city']} → {best['destination_city']}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with b_right:
                st.markdown(
                    f"""
                    <div style="text-align: right; font-size: 0.82rem; color: #9CA3AF; line-height: 1.7; padding-top: 4px;">
                        <div>Cabin: <strong style="color:#E5E7EB">{best['class']}</strong></div>
                        <div>Stops: <strong style="color:#E5E7EB">{best['stops']}</strong></div>
                        <div>Duration: <strong style="color:#E5E7EB">{best['duration']:g} hrs</strong> · {int(best['days_left'])}d prior</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.markdown("<div style='height: 6px;'></div>", unsafe_allow_html=True)
        left, right = st.columns(2, gap="medium")

        with left:
            with st.container(border=True):
                st.markdown(
                    '<div class="card-title">Carrier Comparison</div>'
                    '<div class="card-subtitle">Mean fare across matching airlines</div>',
                    unsafe_allow_html=True,
                )
                airline_fares = (
                    result.groupby("airline", as_index=False)["price"]
                    .mean()
                    .sort_values("price")
                )
                fig = px.bar(
                    airline_fares,
                    x="airline",
                    y="price",
                    color="price",
                    color_continuous_scale=["#64748B", "#94A3B8", "#E2E8F0"],
                    labels={"price": "Average Fare (₹)", "airline": ""},
                )
                fig.update_coloraxes(showscale=False)
                st.plotly_chart(style_chart(fig, 280), use_container_width=True, config={"displayModeBar": False})

        with right:
            with st.container(border=True):
                st.markdown(
                    '<div class="card-title">Impact of Stops</div>'
                    '<div class="card-subtitle">Average fare by layover count</div>',
                    unsafe_allow_html=True,
                )
                stops_fares = (
                    result.groupby("stops", as_index=False)["price"]
                    .mean()
                    .sort_values("price")
                )
                fig = px.bar(
                    stops_fares,
                    x="stops",
                    y="price",
                    color="price",
                    color_continuous_scale=["#64748B", "#94A3B8", "#E2E8F0"],
                    labels={"price": "Average Fare (₹)", "stops": ""},
                )
                fig.update_coloraxes(showscale=False)
                st.plotly_chart(style_chart(fig, 280), use_container_width=True, config={"displayModeBar": False})

        st.markdown("<div style='height: 6px;'></div>", unsafe_allow_html=True)
        with st.container(border=True):
            t_col1, t_col2, t_col3 = st.columns([2.2, 1.3, 1])
            with t_col1:
                st.markdown(
                    '<div class="card-title">Matching Flight Records</div>'
                    '<div class="card-subtitle">Showing up to 500 sorted entries</div>',
                    unsafe_allow_html=True,
                )
            with t_col2:
                sort_by = st.selectbox(
                    "Sort by",
                    ["Lowest fare", "Highest fare", "Shortest duration", "Most advance booking"],
                    label_visibility="collapsed",
                )

            if sort_by == "Lowest fare":
                result = result.sort_values("price")
            elif sort_by == "Highest fare":
                result = result.sort_values("price", ascending=False)
            elif sort_by == "Shortest duration":
                result = result.sort_values("duration")
            else:
                result = result.sort_values("days_left", ascending=False)

            visible_cols = [
                c for c in [
                    "airline", "flight", "source_city", "destination_city",
                    "departure_time", "arrival_time", "stops", "class",
                    "duration", "days_left", "price"
                ]
                if c in result.columns
            ]

            with t_col3:
                st.download_button(
                    "Export CSV",
                    result[visible_cols].to_csv(index=False).encode("utf-8"),
                    "airfare_search_results.csv",
                    "text/csv",
                    use_container_width=True,
                )

            st.dataframe(
                result[visible_cols].head(500),
                use_container_width=True,
                hide_index=True,
            )


# ==================== 3. ROUTE INTELLIGENCE ====================
elif page == "Route Intelligence":
    render_header(
        "Route Intelligence",
        "Corridor-level pricing dispersion, carrier competition, and fare spreads.",
    )

    with st.container(border=True):
        a, b, c = st.columns(3)
        with a:
            source = st.selectbox(
                "Origin City",
                ["All"] + sorted(df["source_city"].dropna().astype(str).unique()),
                key="ri_src",
            )
        with b:
            dest = st.selectbox(
                "Destination City",
                ["All"] + sorted(df["destination_city"].dropna().astype(str).unique()),
                key="ri_dst",
            )
        with c:
            airline = st.selectbox(
                "Carrier",
                ["All"] + sorted(df["airline"].dropna().astype(str).unique()),
                key="ri_air",
            )

    view = df.copy()
    if source != "All":
        view = view[view["source_city"].astype(str) == source]
    if dest != "All":
        view = view[view["destination_city"].astype(str) == dest]
    if airline != "All":
        view = view[view["airline"].astype(str) == airline]

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Records", f"{len(view):,}")
    m2.metric("Average Fare", rupees(view["price"].mean()) if len(view) else "—")
    m3.metric("Median Fare", rupees(view["price"].median()) if len(view) else "—")
    m4.metric("Fare Spread", rupees(view["price"].max() - view["price"].min()) if len(view) else "—")

    if not view.empty:
        st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown(
                '<div class="card-title">Fare Distribution by Carrier</div>'
                '<div class="card-subtitle">Price quartiles and outliers for selected corridor</div>',
                unsafe_allow_html=True,
            )
            fig = px.box(
                view,
                x="airline",
                y="price",
                color="class",
                color_discrete_sequence=["#E2E8F0", "#64748B"],
                labels={"airline": "", "price": "Fare (₹)", "class": "Cabin"},
            )
            st.plotly_chart(style_chart(fig, 300), use_container_width=True, config={"displayModeBar": False})

        st.markdown("<div style='height: 6px;'></div>", unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown(
                '<div class="card-title">Corridor Breakdown</div>'
                '<div class="card-subtitle">Aggregated pricing metrics per origin-destination-carrier combination</div>',
                unsafe_allow_html=True,
            )
            summary = (
                view.groupby(["source_city", "destination_city", "airline"], as_index=False)
                .agg(
                    flights=("price", "size"),
                    average_fare=("price", "mean"),
                    median_fare=("price", "median"),
                    minimum_fare=("price", "min"),
                    maximum_fare=("price", "max"),
                )
                .sort_values("average_fare", ascending=False)
            )
            st.dataframe(summary.round(0), use_container_width=True, hide_index=True)


# ==================== 4. DATASET EXPLORER ====================
elif page == "Dataset Explorer":
    render_header(
        "Dataset Explorer",
        "Direct inspection and full-text search across the underlying historical records.",
    )

    with st.container(border=True):
        s_col, d_col = st.columns([3.8, 1])
        with s_col:
            search = st.text_input(
                "Search",
                placeholder="Filter by city, airline, flight number, or cabin class...",
                label_visibility="collapsed",
            )

        view = df.copy()
        if search.strip():
            mask = view.astype(str).apply(
                lambda col: col.str.contains(search.strip(), case=False, na=False)
            )
            view = view[mask.any(axis=1)]

        export_df = view.drop(columns=["route"], errors="ignore")
        with d_col:
            st.download_button(
                "Download CSV",
                export_df.to_csv(index=False).encode("utf-8"),
                "airfare_filtered_data.csv",
                "text/csv",
                use_container_width=True,
            )

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
    m1, m2, m3 = st.columns(3)
    m1.metric("Filtered Rows", f"{len(view):,}")
    m2.metric("Columns", f"{len(export_df.columns)}")
    m3.metric("Missing Cells", f"{int(export_df.isna().sum().sum()):,}")

    st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        st.dataframe(
            export_df.head(1000),
            use_container_width=True,
            hide_index=True,
        )


# ==================== FOOTER ====================
st.markdown(
    """
    <div class="app-footer">
        <span>Airfare Intelligence · Historical Flight Pricing Analytics</span>
        <span>Developed by Nasimuddin Ansari</span>
    </div>
    """,
    unsafe_allow_html=True,
)
