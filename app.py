import html
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

try:
    from groq import Groq
except ImportError:
    Groq = None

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
    --glass-bg: rgba(255, 255, 255, 0.055);
    --glass-bg-strong: rgba(255, 255, 255, 0.11);
    --glass-border: rgba(255, 255, 255, 0.16);
    --glass-border-strong: rgba(255, 255, 255, 0.34);
    --glass-specular: rgba(255, 255, 255, 0.42);
    --text-primary: #F8FAFC;
    --text-secondary: #B4BCC8;
    --text-muted: #7C8594;
}

/* ==================== LIQUID GRAPHITE AURORA CANVAS ==================== */
.stApp {
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Inter", sans-serif;
    color: var(--text-primary);
    background-color: #06080B;
    background-image:
        radial-gradient(circle at 12% 14%, rgba(165, 200, 245, 0.22) 0%, transparent 32%),
        radial-gradient(circle at 86% 12%, rgba(168, 120, 235, 0.16) 0%, transparent 34%),
        radial-gradient(circle at 48% 48%, rgba(190, 205, 225, 0.09) 0%, transparent 38%),
        radial-gradient(circle at 80% 88%, rgba(236, 130, 185, 0.13) 0%, transparent 34%),
        radial-gradient(circle at 16% 85%, rgba(210, 220, 235, 0.12) 0%, transparent 30%),
        linear-gradient(145deg, #06070B 0%, #0F111A 50%, #07080D 100%);
    background-attachment: fixed;
}

/* Hide Default Streamlit Chrome */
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
    max-width: 1520px;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
    padding-left: 2rem;
    padding-right: 2.2rem;
}

/* ==================== FLOATING LIQUID GLASS SIDEBAR ==================== */
section[data-testid="stSidebar"] {
    background: linear-gradient(165deg, rgba(255, 255, 255, 0.08) 0%, rgba(16, 18, 26, 0.52) 100%) !important;
    backdrop-filter: blur(42px) saturate(210%) !important;
    -webkit-backdrop-filter: blur(42px) saturate(210%) !important;
    border: 1px solid var(--glass-border) !important;
    border-radius: 26px !important;
    margin: 14px 0 14px 14px !important;
    height: calc(100vh - 28px) !important;
    box-shadow:
        inset 0 1px 0 0 var(--glass-specular),
        inset 0 0 28px rgba(255, 255, 255, 0.04),
        0 20px 50px rgba(0, 0, 0, 0.52) !important;
    min-width: 274px !important;
    max-width: 274px !important;
    transform: none !important;
    visibility: visible !important;
}

section[data-testid="stSidebar"] > div:first-child {
    background: transparent !important;
    padding: 1.35rem 1rem 1.2rem 1rem;
}

/* Sidebar Navigation Pills */
[data-testid="stSidebar"] [data-testid="stRadio"] > label {
    display: none !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] {
    gap: 9px;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"] {
    background: rgba(255, 255, 255, 0.035);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 18px;
    padding: 9px 12px;
    margin: 0;
    backdrop-filter: blur(22px) saturate(180%);
    -webkit-backdrop-filter: blur(22px) saturate(180%);
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.08);
    transition: all 0.25s cubic-bezier(0.22, 1, 0.36, 1);
    cursor: pointer;
    display: flex;
    align-items: center;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:hover {
    background: rgba(255, 255, 255, 0.09);
    border-color: rgba(255, 255, 255, 0.22);
    transform: translateY(-2px);
    box-shadow:
        inset 0 1px 0 rgba(255, 255, 255, 0.28),
        0 10px 24px rgba(0, 0, 0, 0.32);
}

[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) {
    background: linear-gradient(135deg, rgba(255, 255, 255, 0.20) 0%, rgba(255, 255, 255, 0.07) 100%);
    border: 1px solid var(--glass-border-strong);
    box-shadow:
        inset 0 1px 0 var(--glass-specular),
        0 12px 28px rgba(0, 0, 0, 0.38);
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
    gap: 12px;
    margin: 0 !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) p {
    color: #FFFFFF !important;
    font-weight: 600 !important;
}

/* ==================== TRANSLUCENT FLOATING LIQUID ICONS ==================== */
[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"] p::before {
    content: "";
    width: 32px;
    height: 32px;
    min-width: 32px;
    border-radius: 11px;
    display: inline-block;
    background-color: rgba(255, 255, 255, 0.09);
    background-repeat: no-repeat;
    background-position: center;
    background-size: 16px 16px;
    border: 1px solid rgba(255, 255, 255, 0.22);
    backdrop-filter: blur(18px) saturate(200%);
    -webkit-backdrop-filter: blur(18px) saturate(200%);
    box-shadow:
        inset 0 1px 0 rgba(255, 255, 255, 0.42),
        0 6px 14px rgba(0, 0, 0, 0.28);
    transition: all 0.25s cubic-bezier(0.22, 1, 0.36, 1);
}

[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:nth-of-type(1) p::before {
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23F8FAFC' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Crect x='3' y='3' width='7' height='7' rx='2'/%3E%3Crect x='14' y='3' width='7' height='7' rx='2'/%3E%3Crect x='14' y='14' width='7' height='7' rx='2'/%3E%3Crect x='3' y='14' width='7' height='7' rx='2'/%3E%3C/svg%3E");
}

[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:nth-of-type(2) p::before {
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23F8FAFC' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Ccircle cx='11' cy='11' r='7'/%3E%3Cpath d='m20 20-3.5-3.5'/%3E%3C/svg%3E");
}

[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:nth-of-type(3) p::before {
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23F8FAFC' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M3 17l6-6 4 4 8-8'/%3E%3Cpath d='M17 7h4v4'/%3E%3C/svg%3E");
}

[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:nth-of-type(4) p::before {
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23F8FAFC' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cellipse cx='12' cy='5' rx='8' ry='3'/%3E%3Cpath d='M4 5v14c0 1.66 3.58 3 8 3s8-1.34 8-3V5'/%3E%3Cpath d='M4 12c0 1.66 3.58 3 8 3s8-1.34 8-3'/%3E%3C/svg%3E");
}

/* Colorful Iridescent Translucent AI Assistant Sidebar Icon */
[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:nth-of-type(5) p::before {
    background:
        url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='%23FFFFFF' fill-opacity='0.92' stroke='%23FFFFFF' stroke-width='1.5' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M12 2.5l2.2 6.3 6.3 2.2-6.3 2.2L12 19.5l-2.2-6.3L3.5 11l6.3-2.2L12 2.5z'/%3E%3C/svg%3E") center / 16px 16px no-repeat,
        linear-gradient(135deg, rgba(168, 85, 247, 0.72), rgba(236, 72, 153, 0.65) 52%, rgba(56, 189, 248, 0.68));
    border: 1px solid rgba(255, 255, 255, 0.48);
    box-shadow:
        inset 0 1px 0 rgba(255, 255, 255, 0.65),
        0 0 14px rgba(192, 132, 252, 0.45),
        0 6px 14px rgba(0, 0, 0, 0.30);
}

[data-testid="stSidebar"] [data-testid="stRadio"] label[data-baseweb="radio"]:nth-of-type(5):has(input:checked) {
    background: linear-gradient(135deg, rgba(168, 85, 247, 0.22) 0%, rgba(236, 72, 153, 0.14) 55%, rgba(56, 189, 248, 0.16) 100%);
    border-color: rgba(216, 180, 254, 0.46);
    box-shadow:
        inset 0 1px 0 rgba(255, 255, 255, 0.42),
        0 10px 26px rgba(168, 85, 247, 0.22);
}

/* ==================== FLEXIBLE FLOATING LIQUID GLASS CARDS ==================== */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: linear-gradient(145deg, rgba(255, 255, 255, 0.085) 0%, rgba(255, 255, 255, 0.028) 100%) !important;
    border: 1px solid var(--glass-border) !important;
    border-radius: 26px !important;
    padding: 20px 22px !important;
    backdrop-filter: blur(38px) saturate(195%) !important;
    -webkit-backdrop-filter: blur(38px) saturate(195%) !important;
    box-shadow:
        inset 0 1px 0 0 var(--glass-specular),
        inset 0 0 32px rgba(255, 255, 255, 0.03),
        0 20px 44px -12px rgba(0, 0, 0, 0.52) !important;
    transition: transform 0.28s cubic-bezier(0.22, 1, 0.36, 1), border-color 0.28s ease, box-shadow 0.28s ease !important;
}

[data-testid="stVerticalBlockBorderWrapper"]:hover {
    transform: translateY(-3px);
    border-color: rgba(255, 255, 255, 0.28) !important;
}

/* Floating KPI Metric Cards */
div[data-testid="stMetric"] {
    background: linear-gradient(145deg, rgba(255, 255, 255, 0.105) 0%, rgba(255, 255, 255, 0.032) 100%) !important;
    border: 1px solid var(--glass-border) !important;
    border-radius: 24px !important;
    padding: 18px 20px !important;
    backdrop-filter: blur(36px) saturate(195%) !important;
    -webkit-backdrop-filter: blur(36px) saturate(195%) !important;
    box-shadow:
        inset 0 1px 0 0 var(--glass-specular),
        0 16px 36px -8px rgba(0, 0, 0, 0.44) !important;
    transition: transform 0.25s cubic-bezier(0.22, 1, 0.36, 1), border-color 0.25s ease !important;
}

div[data-testid="stMetric"]:hover {
    transform: translateY(-3px);
    border-color: rgba(255, 255, 255, 0.28) !important;
}

div[data-testid="stMetricLabel"] p {
    color: var(--text-secondary) !important;
    font-size: 0.72rem !important;
    font-weight: 600 !important;
    text-transform: uppercase;
    letter-spacing: 0.06em;
}

div[data-testid="stMetricValue"] {
    color: #FFFFFF !important;
    font-size: 1.75rem !important;
    font-weight: 700 !important;
    letter-spacing: -0.03em;
}

/* ==================== AESTHETIC AI ASSISTANT (OBSIDIAN + AURORA GLASS) ==================== */
.ai-insight-card {
    background: linear-gradient(135deg, rgba(168, 85, 247, 0.10) 0%, rgba(236, 72, 153, 0.05) 55%, rgba(255, 255, 255, 0.03) 100%);
    border: 1px solid rgba(216, 180, 254, 0.26);
    border-radius: 24px;
    padding: 18px 22px;
    backdrop-filter: blur(34px) saturate(200%);
    -webkit-backdrop-filter: blur(34px) saturate(200%);
    box-shadow:
        inset 0 1px 0 rgba(255, 255, 255, 0.38),
        0 16px 38px rgba(0, 0, 0, 0.38);
    margin-bottom: 14px;
}

.ai-insight-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 10px;
}

.ai-badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    font-size: 0.76rem;
    font-weight: 600;
    color: #F3E8FF;
    letter-spacing: 0.05em;
    text-transform: uppercase;
}

.ai-source-pill {
    font-size: 0.7rem;
    color: #F5D0FE;
    background: rgba(192, 132, 252, 0.14);
    border: 1px solid rgba(216, 180, 254, 0.30);
    border-radius: 999px;
    padding: 3px 10px;
}

.ai-insight-body {
    color: #F3F0F8;
    font-size: 0.9rem;
    line-height: 1.65;
}

.ai-insight-body ul {
    margin: 0;
    padding-left: 1.2rem;
}

.ai-insight-body li {
    margin-bottom: 6px;
}

/* AI Assistant Screen Chat Bubbles */
.chat-row-user {
    display: flex;
    justify-content: flex-end;
    margin: 12px 0;
}

.chat-bubble-user {
    max-width: 72%;
    padding: 12px 18px;
    border-radius: 22px 22px 6px 22px;
    background: linear-gradient(135deg, rgba(255, 255, 255, 0.18), rgba(255, 255, 255, 0.08));
    border: 1px solid rgba(255, 255, 255, 0.28);
    backdrop-filter: blur(28px) saturate(190%);
    -webkit-backdrop-filter: blur(28px) saturate(190%);
    box-shadow:
        inset 0 1px 0 rgba(255, 255, 255, 0.42),
        0 10px 26px rgba(0, 0, 0, 0.32);
    color: #FFFFFF;
    font-size: 0.92rem;
    font-weight: 500;
    line-height: 1.5;
}

.chat-row-ai {
    display: flex;
    align-items: flex-start;
    gap: 13px;
    margin: 14px 0;
}

.ai-avatar-orb {
    width: 38px;
    height: 38px;
    min-width: 38px;
    border-radius: 14px;
    background: linear-gradient(135deg, rgba(168, 85, 247, 0.85), rgba(236, 72, 153, 0.78) 52%, rgba(56, 189, 248, 0.82));
    border: 1px solid rgba(255, 255, 255, 0.50);
    backdrop-filter: blur(20px) saturate(210%);
    -webkit-backdrop-filter: blur(20px) saturate(210%);
    box-shadow:
        inset 0 1px 0 rgba(255, 255, 255, 0.70),
        0 0 18px rgba(192, 132, 252, 0.38),
        0 10px 22px rgba(0, 0, 0, 0.36);
    display: flex;
    align-items: center;
    justify-content: center;
    margin-top: 2px;
}

.chat-bubble-ai {
    max-width: 82%;
    padding: 15px 20px;
    border-radius: 22px 22px 22px 6px;
    background: linear-gradient(145deg, rgba(28, 22, 42, 0.72) 0%, rgba(18, 16, 28, 0.62) 100%);
    border: 1px solid rgba(216, 180, 254, 0.24);
    backdrop-filter: blur(36px) saturate(210%);
    -webkit-backdrop-filter: blur(36px) saturate(210%);
    box-shadow:
        inset 0 1px 0 rgba(255, 255, 255, 0.20),
        0 16px 36px rgba(0, 0, 0, 0.42);
    color: #F5F3F9;
    font-size: 0.92rem;
    line-height: 1.66;
}

.chat-bubble-ai strong {
    color: #FFFFFF;
    font-weight: 600;
}

.chat-bubble-ai code {
    background: rgba(216, 180, 254, 0.14);
    border: 1px solid rgba(216, 180, 254, 0.24);
    color: #F5D0FE;
    padding: 1px 6px;
    border-radius: 6px;
    font-size: 0.84rem;
}

/* ==================== TRANSLUCENT DROPDOWNS, INPUTS & POPOVERS ==================== */
div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    background: rgba(255, 255, 255, 0.075) !important;
    backdrop-filter: blur(26px) saturate(185%) !important;
    -webkit-backdrop-filter: blur(26px) saturate(185%) !important;
    border: 1px solid rgba(255, 255, 255, 0.18) !important;
    border-radius: 16px !important;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.26) !important;
    outline: none !important;
    transition: all 0.2s ease !important;
}

div[data-baseweb="select"] > div:hover,
div[data-baseweb="select"] > div:focus-within,
div[data-baseweb="input"] > div:hover,
div[data-baseweb="input"] > div:focus-within {
    background: rgba(255, 255, 255, 0.13) !important;
    border-color: rgba(255, 255, 255, 0.38) !important;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.38), 0 0 0 2px rgba(255, 255, 255, 0.09) !important;
}

div[data-baseweb="select"] *,
div[data-baseweb="input"] input {
    color: #F8FAFC !important;
    font-size: 0.86rem !important;
    background-color: transparent !important;
}

[data-baseweb="popover"],
[data-baseweb="popover"] > div,
[data-baseweb="popover"] > div > div,
[data-baseweb="menu"],
ul[role="listbox"],
div[role="listbox"] {
    background: rgba(20, 18, 30, 0.56) !important;
    background-color: rgba(20, 18, 30, 0.56) !important;
    backdrop-filter: blur(36px) saturate(210%) !important;
    -webkit-backdrop-filter: blur(36px) saturate(210%) !important;
    border: 1px solid rgba(255, 255, 255, 0.22) !important;
    border-radius: 18px !important;
    box-shadow:
        inset 0 1px 0 rgba(255, 255, 255, 0.30),
        0 24px 54px rgba(0, 0, 0, 0.58) !important;
}

[data-baseweb="popover"] > div,
[data-baseweb="popover"] > div > div,
ul[role="listbox"] {
    border: none !important;
    box-shadow: none !important;
}

li[role="option"] {
    background: transparent !important;
    color: #E2E8F0 !important;
    border-radius: 12px !important;
    margin: 3px 6px !important;
    padding: 8px 12px !important;
    transition: background 0.16s ease !important;
}

li[role="option"]:hover,
li[role="option"][aria-selected="true"] {
    background: rgba(255, 255, 255, 0.18) !important;
    color: #FFFFFF !important;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.26) !important;
}

/* Liquid Glass Sliders */
[data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"] {
    background: rgba(255, 255, 255, 0.92) !important;
    border: 2px solid rgba(255, 255, 255, 0.85) !important;
    box-shadow: 0 2px 12px rgba(0, 0, 0, 0.55) !important;
}

[data-testid="stSlider"] [data-baseweb="slider"] > div > div:nth-child(2) {
    background: linear-gradient(90deg, rgba(168, 85, 247, 0.72), rgba(236, 72, 153, 0.82)) !important;
}

[data-testid="stSlider"] [data-testid="stThumbValue"] {
    color: #F1F5F9 !important;
}

/* Liquid Glass Buttons */
.stButton > button,
.stDownloadButton > button {
    background: linear-gradient(135deg, rgba(255, 255, 255, 0.12), rgba(255, 255, 255, 0.05)) !important;
    color: #F8FAFC !important;
    border: 1px solid rgba(255, 255, 255, 0.18) !important;
    border-radius: 16px !important;
    font-size: 0.83rem !important;
    font-weight: 500 !important;
    padding: 0.52rem 1rem !important;
    backdrop-filter: blur(24px) saturate(185%) !important;
    -webkit-backdrop-filter: blur(24px) saturate(185%) !important;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.28), 0 8px 20px rgba(0, 0, 0, 0.28) !important;
    transition: all 0.22s ease !important;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background: linear-gradient(135deg, rgba(168, 85, 247, 0.26), rgba(236, 72, 153, 0.18)) !important;
    border-color: rgba(216, 180, 254, 0.45) !important;
    transform: translateY(-2px);
    color: #FFFFFF !important;
}

/* Header & Floating Status Chip */
.page-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
    padding: 16px 22px;
    margin-bottom: 1.2rem;
    border-radius: 24px;
    background: linear-gradient(145deg, rgba(255, 255, 255, 0.085) 0%, rgba(255, 255, 255, 0.025) 100%);
    border: 1px solid var(--glass-border);
    backdrop-filter: blur(36px) saturate(195%);
    -webkit-backdrop-filter: blur(36px) saturate(195%);
    box-shadow:
        inset 0 1px 0 var(--glass-specular),
        0 14px 34px rgba(0, 0, 0, 0.36);
}

.page-title {
    font-size: 1.75rem;
    font-weight: 700;
    letter-spacing: -0.03em;
    color: #F8FAFC;
    margin: 0;
    line-height: 1.15;
}

.page-subtitle {
    font-size: 0.86rem;
    color: var(--text-secondary);
    margin: 4px 0 0 0;
}

.card-title {
    font-size: 1.02rem;
    font-weight: 600;
    color: #F8FAFC;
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
    gap: 8px;
    padding: 7px 14px;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.09);
    backdrop-filter: blur(22px) saturate(190%);
    -webkit-backdrop-filter: blur(22px) saturate(190%);
    border: 1px solid rgba(255, 255, 255, 0.22);
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.34);
    font-size: 0.76rem;
    font-weight: 500;
    color: #F1F5F9;
}

.status-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #34D399;
    box-shadow: 0 0 10px rgba(52, 211, 153, 0.85);
}

/* Floating Brand Icon */
.liquid-brand-icon {
    width: 42px;
    height: 42px;
    min-width: 42px;
    border-radius: 14px;
    background: linear-gradient(145deg, rgba(255, 255, 255, 0.28), rgba(255, 255, 255, 0.07));
    border: 1px solid rgba(255, 255, 255, 0.34);
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
    box-shadow:
        inset 0 1px 0 rgba(255, 255, 255, 0.55),
        0 10px 22px rgba(0, 0, 0, 0.34);
    display: flex;
    align-items: center;
    justify-content: center;
}

/* Styled Chat Input Bar */
[data-testid="stChatInput"] {
    background: linear-gradient(145deg, rgba(30, 24, 44, 0.78), rgba(18, 16, 28, 0.72)) !important;
    border: 1px solid rgba(216, 180, 254, 0.32) !important;
    border-radius: 20px !important;
    backdrop-filter: blur(30px) saturate(200%) !important;
    -webkit-backdrop-filter: blur(30px) saturate(200%) !important;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.24), 0 12px 30px rgba(0, 0, 0, 0.45) !important;
}

[data-testid="stChatInput"] textarea {
    color: #F8FAFC !important;
}

/* Dataframe */
[data-testid="stDataFrame"] {
    border: 1px solid var(--glass-border);
    border-radius: 18px;
    overflow: hidden;
}

.app-footer {
    margin-top: 2.2rem;
    padding: 14px 20px;
    border-radius: 20px;
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid rgba(255, 255, 255, 0.10);
    backdrop-filter: blur(24px);
    color: var(--text-muted);
    font-size: 0.78rem;
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
}

@media (max-width: 900px) {
    .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
    }
    section[data-testid="stSidebar"] {
        margin: 8px !important;
        border-radius: 20px !important;
    }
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


def format_chat_html(text: str) -> str:
    """Safely converts simple markdown (**bold**, `code`, newlines) to crisp HTML."""
    escaped = html.escape(text)
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped)
    escaped = re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped)
    return escaped.replace("\n", "<br>")


def get_groq_client():
    api_key = st.secrets.get("GROQ_API_KEY", "")
    if not api_key or Groq is None:
        return None
    return Groq(api_key=api_key)


@st.cache_data(show_spinner=False, ttl=3600)
def get_active_groq_models() -> list[str]:
    client = get_groq_client()
    if client is None:
        return []
    try:
        all_models = [m.id for m in client.models.list().data]
        skip_words = ("whisper", "tts", "guard", "embed", "playai", "orpheus")
        chat_models = [
            m for m in all_models if not any(w in m.lower() for w in skip_words)
        ]
        priority = ("llama", "qwen", "deepseek", "mixtral", "gemma", "kimi")
        chat_models.sort(
            key=lambda x: (
                0 if any(p in x.lower() for p in priority) else 1,
                x.lower(),
            )
        )
        return chat_models
    except Exception:
        return []


def build_stats_summary(frame: pd.DataFrame, scope_label: str) -> tuple[str, dict]:
    by_airline = frame.groupby("airline")["price"].median().sort_values()
    cheapest_carrier = by_airline.index[0]
    cheapest_median = by_airline.iloc[0]
    priciest_carrier = by_airline.index[-1]
    priciest_median = by_airline.iloc[-1]

    lead_means = frame.groupby("days_left")["price"].mean().sort_values()
    best_lead_day = int(lead_means.index[0])
    best_lead_fare = float(lead_means.iloc[0])

    stop_means = frame.groupby("stops")["price"].mean().sort_values()
    best_stop = str(stop_means.index[0])
    best_stop_fare = float(stop_means.iloc[0])

    stats = {
        "scope": scope_label,
        "records": len(frame),
        "mean_fare": float(frame["price"].mean()),
        "median_fare": float(frame["price"].median()),
        "min_fare": float(frame["price"].min()),
        "max_fare": float(frame["price"].max()),
        "cheapest_carrier": cheapest_carrier,
        "cheapest_median": float(cheapest_median),
        "priciest_carrier": priciest_carrier,
        "priciest_median": float(priciest_median),
        "best_lead_day": best_lead_day,
        "best_lead_fare": best_lead_fare,
        "best_stop": best_stop,
        "best_stop_fare": best_stop_fare,
    }

    prompt_text = (
        f"Scope: {stats['scope']}\n"
        f"Total flights: {stats['records']:,}\n"
        f"Mean fare: {rupees(stats['mean_fare'])}, Median fare: {rupees(stats['median_fare'])}\n"
        f"Fare range: {rupees(stats['min_fare'])} to {rupees(stats['max_fare'])}\n"
        f"Lowest median carrier: {stats['cheapest_carrier']} ({rupees(stats['cheapest_median'])})\n"
        f"Highest median carrier: {stats['priciest_carrier']} ({rupees(stats['priciest_median'])})\n"
        f"Cheapest average booking lead time: {stats['best_lead_day']} days before departure ({rupees(stats['best_lead_fare'])})\n"
        f"Lowest average fare stop option: {stats['best_stop']} ({rupees(stats['best_stop_fare'])})"
    )
    return prompt_text, stats


def fallback_insights(stats: dict) -> str:
    return (
        f"<ul>"
        f"<li><strong>Best Value Carrier:</strong> {stats['cheapest_carrier']} offers the lowest median fare at {rupees(stats['cheapest_median'])}, compared to {stats['priciest_carrier']} at {rupees(stats['priciest_median'])}.</li>"
        f"<li><strong>Booking Window:</strong> Historically, average fares dip lowest around <strong>{stats['best_lead_day']} days</strong> before departure ({rupees(stats['best_lead_fare'])}).</li>"
        f"<li><strong>Stopover Impact:</strong> <strong>{stats['best_stop']}</strong> flights average the lowest fare at {rupees(stats['best_stop_fare'])} across {stats['records']:,} records.</li>"
        f"</ul>"
    )


@st.cache_data(show_spinner=False, ttl=3600)
def generate_groq_insights(prompt_text: str) -> str:
    client = get_groq_client()
    if client is None:
        return ""

    for model_name in get_active_groq_models():
        try:
            completion = client.chat.completions.create(
                model=model_name,
                temperature=0.25,
                max_tokens=220,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a concise aviation pricing analyst. Reply strictly in clear English. "
                            "Given verified flight statistics, return exactly 3 crisp HTML <li> bullet points "
                            "wrapped inside a single <ul>...</ul> tag. No markdown, no intro, no outro. "
                            "Use only the exact numbers provided. Highlight key terms with <strong> tags."
                        ),
                    },
                    {"role": "user", "content": prompt_text},
                ],
            )
            return completion.choices[0].message.content.strip()
        except Exception:
            continue
    return ""


@st.cache_data(show_spinner=False)
def build_project_brain(data: pd.DataFrame) -> str:
    cities = sorted(data["source_city"].dropna().unique().tolist())
    airlines = sorted(data["airline"].dropna().unique().tolist())
    cabins = sorted(data["class"].dropna().unique().tolist())
    stops = sorted(data["stops"].dropna().unique().tolist())
    dep_times = sorted(data["departure_time"].dropna().unique().tolist())

    route_means = data.groupby("route")["price"].mean().sort_values()
    cheapest_route, cheapest_route_fare = route_means.index[0], route_means.iloc[0]
    priciest_route, priciest_route_fare = route_means.index[-1], route_means.iloc[-1]

    air_med = data.groupby("airline")["price"].median().sort_values()
    airline_overview = ", ".join([f"{k} (median {rupees(v)})" for k, v in air_med.items()])

    stop_avg = data.groupby("stops")["price"].mean().sort_values()
    stop_overview = ", ".join([f"{k} ({rupees(v)})" for k, v in stop_avg.items()])

    dep_avg = data.groupby("departure_time")["price"].mean().sort_values()
    dep_overview = ", ".join([f"{k} ({rupees(v)})" for k, v in dep_avg.items()])

    return f"""
=== PROJECT & REPOSITORY KNOWLEDGE ===
Project Name: Airfare Intelligence System
Developer: Nasimuddin Ansari
Purpose: Interactive data science web application that transforms historical Indian domestic flight data into actionable airfare analytics, route intelligence, and AI-assisted pricing insights.
Tech Stack: Python, Streamlit, Pandas, NumPy, Plotly, Groq API (auto-selected active model).
Repository Structure:
- Data/airfare_data.csv (Historical flight dataset)
- Model/best_model.joblib (Trained ML model artifact for fare prediction)
- Notebook/ (EDA & modeling Jupyter notebooks)
- Airfare_Intelligence_System_Project_Report.pdf (Project report)
- README.md (Project documentation & live demo link)
- app.py (Complete Streamlit app with translucent Liquid Glass UI & Groq AI Assistant)
- requirements.txt (Python dependencies including groq)

App Pages & Features:
1. Fare Analytics: KPIs, AI Market Insights, Median Fare by Carrier, Cabin Class Share, Booking Lead Time Curve, Top 8 Highest Average-Fare Routes.
2. Fare Explorer: 6-column filter dock (Origin, Destination, Airline, Cabin, Departure, Stops), Days Left & Fare Range sliders, Reset All, lowest recorded fare highlight, carrier/stops charts, sortable table (up to 500 rows), and Export CSV.
3. Route Intelligence: Corridor-level dispersion, fare spread, AI Insights, quartile box plot by carrier & cabin, and Corridor Breakdown summary table.
4. Dataset Explorer: Full-text search across records, filtered row/column/missing cell metrics, table preview (up to 1,000 rows), and Download CSV.
5. AI Assistant: Conversational Groq AI assistant grounded in verified Pandas calculations.

=== FULL DATASET OVERVIEW ===
Total Records: {len(data):,} | Columns ({len(data.columns)}): {', '.join(data.columns.tolist())}
Missing Values: {int(data.isna().sum().sum())}
Cities ({len(cities)}): {', '.join(cities)}
Active Routes: {data['route'].nunique()}
Airlines ({len(airlines)}): {', '.join(airlines)}
Cabin Classes: {', '.join(cabins)}
Stops Options: {', '.join(stops)}
Departure Slots: {', '.join(dep_times)}
Booking Lead Window: {int(data['days_left'].min())} to {int(data['days_left'].max())} days before departure
Duration Range: {data['duration'].min():.2f} hrs to {data['duration'].max():.2f} hrs (avg {data['duration'].mean():.2f} hrs)
Overall Fare Stats: Min {rupees(data['price'].min())} | Median {rupees(data['price'].median())} | Mean {rupees(data['price'].mean())} | Max {rupees(data['price'].max())}
Cheapest Route (avg): {cheapest_route} ({rupees(cheapest_route_fare)})
Most Expensive Route (avg): {priciest_route} ({rupees(priciest_route_fare)})
Median Fare by Airline: {airline_overview}
Average Fare by Stops: {stop_overview}
Average Fare by Departure Time: {dep_overview}
"""


def build_query_context(question: str, data: pd.DataFrame) -> str:
    q_lower = question.lower()
    cities = sorted(data["source_city"].dropna().unique().tolist())
    airlines = sorted(data["airline"].dropna().unique().tolist())
    cabins = sorted(data["class"].dropna().unique().tolist())
    stops = sorted(data["stops"].dropna().unique().tolist())
    dep_times = sorted(data["departure_time"].dropna().unique().tolist())

    city_hits = []
    for city in cities:
        match = re.search(rf"\b{re.escape(city.lower())}\b", q_lower)
        if match:
            city_hits.append((match.start(), city))
    city_hits.sort(key=lambda x: x[0])
    ordered_cities = [c for _, c in city_hits]

    matched_airlines = [a for a in airlines if a.lower().replace("_", " ") in q_lower.replace("_", " ")]
    matched_cabins = [c for c in cabins if c.lower() in q_lower]
    matched_stops = [s for s in stops if s.lower().replace("_", " ") in q_lower.replace("_", " ")]
    matched_deps = [d for d in dep_times if d.lower().replace("_", " ") in q_lower.replace("_", " ")]

    subset = data.copy()
    filter_notes = []

    if len(ordered_cities) >= 2:
        src, dst = ordered_cities[0], ordered_cities[1]
        route_sub = subset[(subset["source_city"] == src) & (subset["destination_city"] == dst)]
        if not route_sub.empty:
            subset = route_sub
            filter_notes.append(f"Route: {src} → {dst}")
        else:
            subset = subset[subset["source_city"].isin(ordered_cities) & subset["destination_city"].isin(ordered_cities)]
            filter_notes.append(f"Cities: {', '.join(ordered_cities)}")
    elif len(ordered_cities) == 1:
        c = ordered_cities[0]
        subset = subset[(subset["source_city"] == c) | (subset["destination_city"] == c)]
        filter_notes.append(f"City involved: {c}")

    if matched_airlines:
        subset = subset[subset["airline"].isin(matched_airlines)]
        filter_notes.append(f"Airlines: {', '.join(matched_airlines)}")
    if matched_cabins:
        subset = subset[subset["class"].isin(matched_cabins)]
        filter_notes.append(f"Cabin: {', '.join(matched_cabins)}")
    if matched_stops:
        subset = subset[subset["stops"].isin(matched_stops)]
        filter_notes.append(f"Stops: {', '.join(matched_stops)}")
    if matched_deps:
        subset = subset[subset["departure_time"].isin(matched_deps)]
        filter_notes.append(f"Departure: {', '.join(matched_deps)}")

    if subset.empty:
        subset = data
        filter_notes = ["Full Dataset Fallback (exact filter had 0 rows)"]

    by_air = (
        subset.groupby("airline")["price"]
        .agg(count="size", min="min", median="median", mean="mean", max="max")
        .sort_values("median")
    )
    air_lines = [
        f"  - {idx}: {int(r['count']):,} flights | Min {rupees(r['min'])} | Median {rupees(r['median'])} | Mean {rupees(r['mean'])} | Max {rupees(r['max'])}"
        for idx, r in by_air.iterrows()
    ]

    by_class = subset.groupby("class")["price"].agg(count="size", min="min", median="median", mean="mean")
    class_lines = [
        f"  - {idx}: {int(r['count']):,} flights | Min {rupees(r['min'])} | Median {rupees(r['median'])} | Mean {rupees(r['mean'])}"
        for idx, r in by_class.iterrows()
    ]

    lead_means = subset.groupby("days_left")["price"].mean().sort_values()
    best_day, best_day_price = int(lead_means.index[0]), float(lead_means.iloc[0])
    worst_day, worst_day_price = int(lead_means.index[-1]), float(lead_means.iloc[-1])

    cheapest_row = subset.loc[subset["price"].idxmin()]

    slice_summary = (
        f"\n=== SPECIFIC DATA SLICE FOR THIS QUESTION ({' | '.join(filter_notes) if filter_notes else 'All India'}) ===\n"
        f"- Matching records: {len(subset):,}\n"
        f"- Min Fare: {rupees(subset['price'].min())} | Median Fare: {rupees(subset['price'].median())} | Mean Fare: {rupees(subset['price'].mean())} | Max Fare: {rupees(subset['price'].max())}\n"
        f"- Cheapest recorded flight: {cheapest_row['airline']} ({cheapest_row['source_city']} → {cheapest_row['destination_city']}), {cheapest_row['class']}, {cheapest_row['stops']} stops, {cheapest_row['departure_time']} dep, {cheapest_row['duration']:g} hrs, {int(cheapest_row['days_left'])}d prior at {rupees(cheapest_row['price'])}\n"
        f"- Best average booking lead time: {best_day} days prior ({rupees(best_day_price)}) vs highest at {worst_day} days prior ({rupees(worst_day_price)})\n"
        f"- Breakdown by Airline:\n" + "\n".join(air_lines) + "\n"
        f"- Breakdown by Cabin Class:\n" + "\n".join(class_lines)
    )
    return build_project_brain(data) + slice_summary


def ask_groq_assistant(question: str, chat_history: list[dict], context_data: str) -> str:
    client = get_groq_client()
    if client is None:
        return (
            "Groq API is not connected yet. Please verify that `groq` is listed in `requirements.txt`, "
            "`GROQ_API_KEY` is saved in Streamlit Secrets, and the app has been rebooted."
        )

    active_models = get_active_groq_models()
    if not active_models:
        return "Unable to fetch active models from the Groq API right now. Please check your API key and try again."

    messages = [
        {
            "role": "system",
            "content": (
                "You are the built-in AI Flight & Model Assistant for the 'Airfare Intelligence System'. "
                "ALWAYS reply strictly in clear, polished, professional English, regardless of the user's phrasing. "
                "Use ONLY the verified statistics provided below. "
                "Format all prices in ₹ with commas, use crisp bullet points when helpful, and never invent numbers.\n\n"
                f"{context_data}"
            ),
        }
    ]
    for msg in chat_history[-6:]:
        messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({"role": "user", "content": question})

    last_error = ""
    for model_name in active_models:
        try:
            completion = client.chat.completions.create(
                model=model_name,
                temperature=0.3,
                max_tokens=450,
                messages=messages,
            )
            return completion.choices[0].message.content.strip()
        except Exception as exc:
            last_error = str(exc)
            continue

    return (
        "No active Groq chat model responded to the request. "
        f"Latest error: `{last_error[:160]}`"
    )


def render_ai_insights(frame: pd.DataFrame, scope_label: str):
    if frame.empty or len(frame) < 5:
        return

    prompt_text, stats = build_stats_summary(frame, scope_label)
    source_label = "Groq AI"
    try:
        html_bullets = generate_groq_insights(prompt_text)
        if not html_bullets or "<li" not in html_bullets:
            html_bullets = fallback_insights(stats)
            source_label = "Analytics Engine"
    except Exception:
        html_bullets = fallback_insights(stats)
        source_label = "Analytics Engine"

    st.markdown(
        f"""
        <div class="ai-insight-card">
            <div class="ai-insight-header">
                <div class="ai-badge">
                    <svg width="15" height="15" viewBox="0 0 24 24" fill="#E879F9" stroke="#F5D0FE" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">
                        <path d="M12 2.5l2.2 6.3 6.3 2.2-6.3 2.2L12 19.5l-2.2-6.3L3.5 11l6.3-2.2L12 2.5z"/>
                    </svg>
                    <span>AI Market Insights</span>
                </div>
                <span class="ai-source-pill">{source_label}</span>
            </div>
            <div class="ai-insight-body">{html_bullets}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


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
            gridcolor="rgba(255,255,255,0.07)",
            zerolinecolor="rgba(255,255,255,0.07)",
            tickfont=dict(color="#A1AEC0"),
        ),
        yaxis=dict(
            gridcolor="rgba(255,255,255,0.07)",
            zerolinecolor="rgba(255,255,255,0.07)",
            tickfont=dict(color="#A1AEC0"),
        ),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            font=dict(color="#CBD5E1"),
        ),
        hoverlabel=dict(
            bgcolor="rgba(24, 20, 36, 0.85)",
            bordercolor="rgba(216,180,254,0.34)",
            font=dict(color="#F8FAFC", size=12),
        ),
    )
    return fig


def go_to_ai():
    st.session_state["nav_radio"] = "AI Assistant"


def render_header(title: str, subtitle: str, show_ai_shortcut: bool = True):
    groq_online = get_groq_client() is not None
    status_text = f"{len(df):,} Records · Groq AI Ready" if groq_online else f"{len(df):,} Records Indexed"

    if show_ai_shortcut:
        h_left, h_right = st.columns([4.4, 1.15], vertical_alignment="center")
        with h_left:
            st.markdown(
                f"""
                <div class="page-header" style="margin-bottom: 0;">
                    <div>
                        <h1 class="page-title">{title}</h1>
                        <p class="page-subtitle">{subtitle}</p>
                    </div>
                    <div class="status-chip">
                        <span class="status-dot"></span>
                        <span>{status_text}</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with h_right:
            st.button("✦ Ask AI Assistant", on_click=go_to_ai, use_container_width=True, key=f"btn_ai_{title}")
        st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)
    else:
        st.markdown(
            f"""
            <div class="page-header">
                <div>
                    <h1 class="page-title">{title}</h1>
                    <p class="page-subtitle">{subtitle}</p>
                </div>
                <div class="status-chip">
                    <span class="status-dot"></span>
                    <span>{status_text}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ==================== FLOATING SIDEBAR NAVIGATION ====================
if "nav_radio" not in st.session_state:
    st.session_state["nav_radio"] = "Fare Analytics"

with st.sidebar:
    st.markdown(
        """
        <div style="display: flex; align-items: center; gap: 12px; padding: 2px 4px 18px 4px; border-bottom: 1px solid rgba(255,255,255,0.10); margin-bottom: 16px;">
            <div class="liquid-brand-icon">
                <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                    <path d="M17.8 19.2 16 11l3.5-3.5C21 6 21.5 4 21 3c-1-.5-3 0-4.5 1.5L13 8 4.8 6.2c-.5-.1-.9.1-1.1.5l-.3.5c-.2.5-.1 1 .3 1.3L9 12l-2 3H4l-1 1 3 2 2 3 1-1v-3l3-2 3.5 5.3c.3.4.8.5 1.3.3l.5-.2c.4-.3.6-.7.5-1.2z"/>
                </svg>
            </div>
            <div>
                <div style="font-size: 1.05rem; font-weight: 700; color: #FFFFFF; letter-spacing: -0.02em; line-height: 1.15;">
                    Airfare Intelligence
                </div>
                <div style="font-size: 0.72rem; color: #A1AEC0; margin-top: 2px;">
                    Domestic Flight Analytics
                </div>
            </div>
        </div>
        <div style="font-size: 0.68rem; font-weight: 600; color: #8A94A6; letter-spacing: 0.08em; text-transform: uppercase; padding: 0 6px 8px 6px;">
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
            "AI Assistant",
        ],
        key="nav_radio",
        label_visibility="collapsed",
    )

    st.markdown("<div style='height: 18px;'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown(
            f"""
            <div style="font-size: 0.68rem; color: #A1AEC0; text-transform: uppercase; letter-spacing: 0.06em;">
                Dataset Snapshot
            </div>
            <div style="font-size: 1.02rem; font-weight: 600; color: #FFFFFF; margin-top: 4px;">
                {df['source_city'].nunique()} Cities · {df['airline'].nunique()} Carriers
            </div>
            <div style="font-size: 0.75rem; color: #94A3B8; margin-top: 4px;">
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
    render_ai_insights(df, "All Indian domestic routes")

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
                color_continuous_scale=["#64748B", "#94A3B8", "#F1F5F9"],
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
                color_discrete_sequence=["#F1F5F9", "#64748B", "#334155"],
            )
            fig.update_traces(
                textposition="inside",
                textinfo="percent",
                marker=dict(line=dict(color="rgba(15,18,24,0.8)", width=2)),
            )
            st.plotly_chart(style_chart(fig, 295), use_container_width=True, config={"displayModeBar": False})

    st.markdown("<div style='height: 6px;'></div>", unsafe_allow_html=True)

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
                line=dict(color="#F1F5F9", width=2.5),
                fillcolor="rgba(241, 245, 249, 0.12)",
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
                color_continuous_scale=["#64748B", "#94A3B8", "#F1F5F9"],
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
                    color_continuous_scale=["#64748B", "#94A3B8", "#F1F5F9"],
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
                    color_continuous_scale=["#64748B", "#94A3B8", "#F1F5F9"],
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
        scope_label = f"{source} to {dest} | Carrier: {airline}"
        st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)
        render_ai_insights(view, scope_label)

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
                color_discrete_sequence=["#F1F5F9", "#64748B"],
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


# ==================== 5. GROQ AI ASSISTANT (ENGLISH + AURORA GLASS UI) ====================
elif page == "AI Assistant":
    render_header(
        "AI Flight Assistant",
        "Ask about routes, airline pricing, booking windows, or model architecture in plain English.",
        show_ai_shortcut=False,
    )

    if "ai_messages" not in st.session_state:
        st.session_state["ai_messages"] = [
            {
                "role": "assistant",
                "content": (
                    "Welcome! I am the **Airfare Intelligence AI Assistant**, powered by Groq. "
                    "Ask me anything about **300,153 domestic flight records**—including route fares, "
                    "cheapest airlines, optimal booking windows, or details about this project and `best_model.joblib`."
                ),
            }
        ]

    with st.container(border=True):
        q_top_l, q_top_r = st.columns([4.5, 1])
        with q_top_l:
            st.markdown(
                '<div class="card-title">Suggested Questions</div>'
                '<div class="card-subtitle">Select a prompt below or type your own question in the input bar</div>',
                unsafe_allow_html=True,
            )
        with q_top_r:
            if st.button("Clear Chat", use_container_width=True):
                st.session_state["ai_messages"] = st.session_state["ai_messages"][:1]
                st.rerun()

        qp1, qp2, qp3, qp4 = st.columns(4)
        sample_prompts = [
            "Cheapest Economy fare from Delhi to Mumbai",
            "Compare Vistara and IndiGo median fares",
            "Best booking window for lowest average fare",
            "Summarize this project, dataset & ML model",
        ]
        selected_quick = None
        for idx, (col, prompt_text) in enumerate(zip([qp1, qp2, qp3, qp4], sample_prompts)):
            with col:
                if st.button(prompt_text, key=f"qp_{idx}", use_container_width=True):
                    selected_quick = prompt_text

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

    with st.container(border=True):
        for msg in st.session_state["ai_messages"]:
            safe_content = format_chat_html(msg["content"])
            if msg["role"] == "user":
                st.markdown(
                    f'<div class="chat-row-user"><div class="chat-bubble-user">{safe_content}</div></div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div class="chat-row-ai">
                        <div class="ai-avatar-orb">
                            <svg width="17" height="17" viewBox="0 0 24 24" fill="#FFFFFF" fill-opacity="0.95" stroke="#FFFFFF" stroke-width="1.3" stroke-linecap="round" stroke-linejoin="round">
                                <path d="M12 2.5l2.2 6.3 6.3 2.2-6.3 2.2L12 19.5l-2.2-6.3L3.5 11l6.3-2.2L12 2.5z"/>
                            </svg>
                        </div>
                        <div class="chat-bubble-ai">{safe_content}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    user_query = st.chat_input("Ask about any route (e.g., Delhi to Bangalore Economy fare) or model details...")
    active_prompt = selected_quick or user_query

    if active_prompt:
        st.session_state["ai_messages"].append({"role": "user", "content": active_prompt})
        with st.spinner("Analyzing 300,153 flight records with Groq AI..."):
            ctx = build_query_context(active_prompt, df)
            reply = ask_groq_assistant(active_prompt, st.session_state["ai_messages"][:-1], ctx)
        st.session_state["ai_messages"].append({"role": "assistant", "content": reply})
        st.rerun()


# ==================== FOOTER ====================
st.markdown(
    """
    <div class="app-footer">
        <span>Airfare Intelligence · Historical Flight Pricing Analytics & Groq AI</span>
        <span>Developed by Nasimuddin Ansari</span>
    </div>
    """,
    unsafe_allow_html=True,
)
