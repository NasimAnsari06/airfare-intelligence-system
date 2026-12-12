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
    --bg-canvas: #08090B;
    --glass-surface: rgba(24, 26, 31, 0.58);
    --glass-surface-hover: rgba(32, 35, 42, 0.68);
    --glass-border: rgba(255, 255, 255, 0.09);
    --glass-specular: rgba(255, 255, 255, 0.16);
    --text-primary: #F5F6F8;
    --text-secondary: #9CA3AF;
    --text-muted: #6B7280;
    --accent-ice: #E2E8F0;
    --accent-sky: #93C5FD;
}

/* Base Canvas */
.stApp {
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Inter", sans-serif;
    color: var(--text-primary);
    background-color: var(--bg-canvas);
    background-image:
        radial-gradient(circle at 15% 10%, rgba(148, 163, 184, 0.09) 0%, transparent 38%),
        radial-gradient(circle at 85% 18%, rgba(56, 189, 248, 0.05) 0%, transparent 35%),
        radial-gradient(circle at 50% 95%, rgba(203, 213, 225, 0.05) 0%, transparent 40%),
        linear-gradient(180deg, #07080A 0%, #0D0F12 52%, #07080A 100%);
    background-attachment: fixed;
}

/* Hide Default Streamlit Chrome for Native Web-App Feel */
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"], [data-testid="stStatusWidget"] {
    visibility: hidden !important;
    display: none !important;
}

[data-testid="stHeader"] {
    background: transparent !important;
    height: 1rem;
}

.block-container {
    max-width: 1440px;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
}

/* Sidebar Glass */
[data-testid="stSidebar"] {
    background: rgba(14, 15, 18, 0.78) !important;
    backdrop-filter: blur(32px) saturate(160%);
    -webkit-backdrop-filter: blur(32px) saturate(160%);
    border-right: 1px solid var(--glass-border);
}

[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.75rem;
}

/* Sidebar Pill Navigation (Replacing Default Red Radios) */
[data-testid="stSidebar"] [data-testid="stRadio"] > label {
    display: none;
}

[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] {
    gap: 6px;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"] {
    background: transparent;
    border-radius: 12px;
    padding: 10px 14px;
    margin: 0;
    border: 1px solid transparent;
    transition: all 0.2s cubic-bezier(0.25, 0.8, 0.25, 1);
    cursor: pointer;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:hover {
    background: rgba(255, 255, 255, 0.05);
}

[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) {
    background: rgba(255, 255, 255, 0.11);
    border: 1px solid rgba(255, 255, 255, 0.15);
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.18), 0 4px 16px rgba(0, 0, 0, 0.25);
}

/* Hide radio circle dot for clean Apple list look */
[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"] > div:first-child {
    display: none !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"] p {
    font-size: 0.92rem !important;
    font-weight: 500 !important;
    color: var(--text-secondary) !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) p {
    color: #FFFFFF !important;
    font-weight: 600 !important;
}

/* Typography */
h1, h2, h3, h4 {
    color: var(--text-primary);
    letter-spacing: -0.025em;
}

.page-header {
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    padding-bottom: 1.25rem;
    margin-bottom: 1.5rem;
    border-bottom: 1px solid rgba(255, 255, 255, 0.07);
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
    font-size: 0.9rem;
    color: var(--text-secondary);
    margin: 4px 0 0 0;
}

.card-title {
    font-size: 1.02rem;
    font-weight: 600;
    color: #F1F5F9;
    margin: 0 0 2px 0;
}

.card-subtitle {
    font-size: 0.8rem;
    color: var(--text-secondary);
    margin: 0 0 12px 0;
}

/* Native Bordered Containers -> True Liquid Glass Cards */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: linear-gradient(145deg, rgba(255, 255, 255, 0.065) 0%, rgba(255, 255, 255, 0.02) 100%) !important;
    border: 1px solid var(--glass-border) !important;
    border-radius: 22px !important;
    padding: 18px 20px !important;
    backdrop-filter: blur(28px) saturate(140%);
    -webkit-backdrop-filter: blur(28px) saturate(140%);
    box-shadow:
        inset 0 1px 0 0 var(--glass-specular),
        0 14px 36px -8px rgba(0, 0, 0, 0.45);
    transition: border-color 0.25s ease, transform 0.25s ease;
}

[data-testid="stVerticalBlockBorderWrapper"]:hover {
    border-color: rgba(255, 255, 255, 0.15) !important;
}

/* KPI Metric Cards */
div[data-testid="stMetric"] {
    background: linear-gradient(145deg, rgba(255, 255, 255, 0.065) 0%, rgba(255, 255, 255, 0.02) 100%);
    border: 1px solid var(--glass-border);
    border-radius: 20px;
    padding: 18px 20px;
    backdrop-filter: blur(24px);
    box-shadow: inset 0 1px 0 0 var(--glass-specular), 0 10px 28px rgba(0, 0, 0, 0.35);
}

div[data-testid="stMetricLabel"] p {
    color: var(--text-secondary) !important;
    font-size: 0.8rem !important;
    font-weight: 500 !important;
    text-transform: uppercase;
    letter-spacing: 0.04em;
}

div[data-testid="stMetricValue"] {
    color: #FFFFFF !important;
    font-size: 1.75rem !important;
    font-weight: 700 !important;
    letter-spacing: -0.03em;
}

/* Inputs, Selectboxes & Sliders (Titanium / Silver Accent instead of Red) */
div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    background: rgba(15, 17, 21, 0.85) !important;
    border: 1px solid rgba(255, 255, 255, 0.12) !important;
    border-radius: 12px !important;
    transition: border-color 0.2s ease;
}

div[data-baseweb="select"] > div:hover,
div[data-baseweb="input"] > div:hover {
    border-color: rgba(255, 255, 255, 0.26) !important;
}

div[data-baseweb="select"] *,
div[data-baseweb="input"] input {
    color: #F3F4F6 !important;
    font-size: 0.88rem !important;
}

[data-baseweb="popover"],
[data-baseweb="menu"],
ul[role="listbox"],
li[role="option"] {
    background: #14161B !important;
    color: #F3F4F6 !important;
    border-radius: 12px !important;
}

li[role="option"]:hover {
    background: rgba(255, 255, 255, 0.09) !important;
}

/* Slider Overrides */
[data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"] {
    background-color: #F8FAFC !important;
    border: 2px solid #94A3B8 !important;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.5) !important;
}

[data-testid="stSlider"] [data-baseweb="slider"] > div > div:nth-child(2) {
    background: linear-gradient(90deg, #94A3B8, #E2E8F0) !important;
}

/* Buttons */
.stButton > button,
.stDownloadButton > button {
    background: rgba(255, 255, 255, 0.10) !important;
    color: #F8FAFC !important;
    border: 1px solid rgba(255, 255, 255, 0.16) !important;
    border-radius: 12px !important;
    font-size: 0.85rem !important;
    font-weight: 600 !important;
    padding: 0.5rem 1.1rem !important;
    backdrop-filter: blur(16px);
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.15);
    transition: all 0.2s ease;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background: rgba(255, 255, 255, 0.18) !important;
    border-color: rgba(255, 255, 255, 0.28) !important;
    color: #FFFFFF !important;
}

/* Dataframe */
[data-testid="stDataFrame"] {
    border: 1px solid var(--glass-border);
    border-radius: 14px;
    overflow: hidden;
}

/* Status Badge */
.status-chip {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 5px 11px;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.05);
    border: 1px solid rgba(255, 255, 255, 0.10);
    font-size: 0.74rem;
    font-weight: 500;
    color: #D1D5DB;
}

.status-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #34D399;
    box-shadow: 0 0 8px rgba(52, 211, 153, 0.6);
}

/* Custom Scrollbar */
::-webkit-scrollbar {
    width: 8px;
    height: 8px;
}

::-webkit-scrollbar-track {
    background: transparent;
}

::-webkit-scrollbar-thumb {
    background: rgba(255, 255, 255, 0.16);
    border-radius: 999px;
}

::-webkit-scrollbar-thumb:hover {
    background: rgba(255, 255, 255, 0.28);
}

.app-footer {
    margin-top: 2.5rem;
    padding-top: 1.25rem;
    border-top: 1px solid rgba(255, 255, 255, 0.07);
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


def style_chart(fig, height=320):
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family='-apple-system, BlinkMacSystemFont, "Inter", sans-serif',
            color="#CBD5E1",
            size=12,
        ),
        margin=dict(l=6, r=6, t=12, b=6),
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
            bgcolor="#16181D",
            bordercolor="rgba(255,255,255,0.18)",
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


# ==================== SIDEBAR NAVIGATION ====================
with st.sidebar:
    st.markdown(
        """
        <div style="padding: 0 6px 18px 6px;">
            <div style="font-size: 1.15rem; font-weight: 700; color: #F8FAFC; letter-spacing: -0.02em;">
                Airfare Intel
            </div>
            <div style="font-size: 0.76rem; color: #6B7280; margin-top: 2px;">
                Flight Pricing Analytics
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Fare Explorer",
            "Route Intelligence",
            "Dataset Explorer",
        ],
        label_visibility="collapsed",
    )

    st.markdown("<div style='height: 24px;'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown(
            f"""
            <div style="font-size: 0.74rem; color: #9CA3AF; text-transform: uppercase; letter-spacing: 0.05em;">
                Dataset Coverage
            </div>
            <div style="font-size: 1.05rem; font-weight: 600; color: #F3F4F6; margin-top: 4px;">
                {df['source_city'].nunique()} Cities · {df['airline'].nunique()} Airlines
            </div>
            <div style="font-size: 0.76rem; color: #6B7280; margin-top: 4px;">
                Booking window: {int(df['days_left'].min())}–{int(df['days_left'].max())} days
            </div>
            """,
            unsafe_allow_html=True,
        )


# ==================== 1. DASHBOARD ====================
if page == "Dashboard":
    render_header(
        "Overview",
        "Historical fare benchmarks across carriers, cabin classes, and booking windows.",
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Flight Records", f"{len(df):,}")
    c2.metric("Carriers", f"{df['airline'].nunique()}")
    c3.metric("Active Routes", f"{df['route'].nunique()}")
    c4.metric("Mean Fare", rupees(df["price"].mean()))

    st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

    col_left, col_right = st.columns([1.35, 1], gap="medium")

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
            st.plotly_chart(style_chart(fig, 310), use_container_width=True, config={"displayModeBar": False})

    with col_right:
        with st.container(border=True):
            st.markdown(
                '<div class="card-title">Cabin Class Share</div>'
                '<div class="card-subtitle">Proportion of Economy vs Business listings</div>',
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
                hole=0.70,
                color_discrete_sequence=["#E2E8F0", "#64748B", "#334155"],
            )
            fig.update_traces(
                textposition="inside",
                textinfo="percent",
                marker=dict(line=dict(color="#0D0F12", width=2)),
            )
            st.plotly_chart(style_chart(fig, 310), use_container_width=True, config={"displayModeBar": False})

    st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)
    col_left, col_right = st.columns([1.35, 1], gap="medium")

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
                fillcolor="rgba(226, 232, 240, 0.08)",
            )
            st.plotly_chart(style_chart(fig, 300), use_container_width=True, config={"displayModeBar": False})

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
            st.plotly_chart(style_chart(fig, 300), use_container_width=True, config={"displayModeBar": False})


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
        top_bar_l, top_bar_r = st.columns([4, 1])
        with top_bar_l:
            st.markdown(
                '<div class="card-title">Search Parameters</div>'
                '<div class="card-subtitle">Narrow down historical listings by route, carrier, and cabin</div>',
                unsafe_allow_html=True,
            )
        with top_bar_r:
            st.button("Reset Filters", on_click=reset_filters, use_container_width=True)

        f1, f2, f3 = st.columns(3)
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

        f4, f5, f6 = st.columns(3)
        with f4:
            class_pick = st.selectbox(
                "Cabin Class",
                ["Any"] + sorted(df["class"].dropna().astype(str).unique()),
                key="fx_class",
            )
        with f5:
            dep_pick = st.selectbox(
                "Departure Window",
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

    # Filter Execution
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

    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Matching Flights", f"{len(result):,}")
    m2.metric("Average Fare", rupees(result["price"].mean()) if len(result) else "—")
    m3.metric("Lowest Fare", rupees(result["price"].min()) if len(result) else "—")
    m4.metric("Median Fare", rupees(result["price"].median()) if len(result) else "—")

    if result.empty:
        st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown(
                '<div class="card-title">No Matching Flights</div>'
                '<div class="card-subtitle">Try broadening your city pair, cabin class, or price range.</div>',
                unsafe_allow_html=True,
            )
    else:
        best = result.loc[result["price"].idxmin()]
        st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

        with st.container(border=True):
            b_left, b_right = st.columns([2, 1])
            with b_left:
                st.markdown(
                    f"""
                    <div style="font-size: 0.72rem; color: #9CA3AF; text-transform: uppercase; letter-spacing: 0.08em;">
                        Lowest Recorded Fare in Selection
                    </div>
                    <div style="font-size: 2.2rem; font-weight: 700; color: #FFFFFF; letter-spacing: -0.03em; margin: 2px 0;">
                        {rupees(best['price'])}
                    </div>
                    <div style="font-size: 0.92rem; color: #D1D5DB;">
                        {best['airline']} · {best['source_city']} → {best['destination_city']}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with b_right:
                st.markdown(
                    f"""
                    <div style="text-align: right; font-size: 0.82rem; color: #9CA3AF; line-height: 1.7; padding-top: 6px;">
                        <div>Cabin: <strong style="color:#E5E7EB">{best['class']}</strong></div>
                        <div>Stops: <strong style="color:#E5E7EB">{best['stops']}</strong></div>
                        <div>Duration: <strong style="color:#E5E7EB">{best['duration']:g} hrs</strong> · {int(best['days_left'])}d prior</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)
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
                st.plotly_chart(style_chart(fig, 290), use_container_width=True, config={"displayModeBar": False})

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
                st.plotly_chart(style_chart(fig, 290), use_container_width=True, config={"displayModeBar": False})

        st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)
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

    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Records", f"{len(view):,}")
    m2.metric("Average Fare", rupees(view["price"].mean()) if len(view) else "—")
    m3.metric("Median Fare", rupees(view["price"].median()) if len(view) else "—")
    m4.metric("Fare Spread", rupees(view["price"].max() - view["price"].min()) if len(view) else "—")

    if not view.empty:
        st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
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
            st.plotly_chart(style_chart(fig, 310), use_container_width=True, config={"displayModeBar": False})

        st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)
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
        s_col, d_col = st.columns([3.5, 1])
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

    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
    m1, m2, m3 = st.columns(3)
    m1.metric("Filtered Rows", f"{len(view):,}")
    m2.metric("Columns", f"{len(export_df.columns)}")
    m3.metric("Missing Cells", f"{int(export_df.isna().sum().sum()):,}")

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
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
