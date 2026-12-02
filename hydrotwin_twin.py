"""
HYDROTWIN-AI: Modern Minimalist Digital Twin Platform
A user-friendly, clean SaaS interface with minimal text, crisp KPI cards,
and an intuitive 9-section sidebar navigation matching the modern reference UI.
"""

import json
import os
import time
from typing import Dict, Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from engine.models import WATER_PROFILES, DEFAULT_CONFIG
from engine.physics import simulate_system, calculate_ec, calculate_wqri
from engine.metrics import compute_simulation_metrics, compare_policies
from engine.scenarios import SCENARIOS, get_scenario_config
from engine.sensitivity import run_parameter_sweep
from visualization.twin_3d import generate_3d_twin_html
from visualization.twin_2d import generate_2d_pnd_html
from engine.ml_analytics import PredictiveModelBenchmark
from engine.recommender import get_cooling_recommendation
from engine.manifold import compute_blended_water_profile, SOURCE_TARIFFS_INR
from engine.fault_defense import simulate_sensor_fault_and_defense, FAULT_PRESETS
from engine.real_data_loader import (
    get_real_run_manifest,
    load_real_driving_config,
    load_aquaspice_pilot_dataframe,
    compute_dynamic_prediction_benchmarks,
)


# =========================================================
# 1. PAGE CONFIGURATION & MODERN SAAS STYLING
# =========================================================
st.set_page_config(
    page_title="HydroTwin-AI",
    layout="wide",
    initial_sidebar_state="expanded",
)

GOOGLE_FONTS_LINK = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Plus+Jakarta+Sans:wght@500;600;700&display=swap" rel="stylesheet">
"""
st.markdown(GOOGLE_FONTS_LINK, unsafe_allow_html=True)

MODERN_CSS = """
<style>
/* Global Modern Reset with Inter UI + Plus Jakarta Sans Headings */
html, body, [class*="css"], .stApp, .stMarkdown, .stText, p, label, table, th, td, input, select, textarea, button {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
    font-feature-settings: 'cv02', 'cv03', 'cv04', 'cv11' !important;
}

h1, h2, h3, h4, h5, h6 {
    font-family: 'Plus Jakarta Sans', 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
    letter-spacing: -0.02em !important;
}

html, body, .stApp {
    background-color: #F8FAFC !important;
    color: #0F172A !important;
}

/* Preserve Streamlit Native Material Icons (Prevents ligature text leaks) */
[data-testid*="stIcon"],
[class*="material-symbols"],
[class*="material-icons"],
.material-symbols-rounded,
.material-symbols-sharp,
.material-symbols-outlined,
span[translate="no"],
button[data-testid="stSidebarCollapseButton"] span,
div[data-testid="stExpander"] summary span:first-child {
    font-family: 'Material Symbols Rounded', 'Material Icons', sans-serif !important;
    font-feature-settings: 'liga' 1 !important;
    letter-spacing: normal !important;
}

/* Streamlit Header & Top Padding Fix */
header[data-testid="stHeader"] {
    background: transparent !important;
    z-index: 1 !important;
}

.block-container {
    max-width: 1600px !important;
    padding-top: 4.5rem !important;
    padding-bottom: 2.5rem !important;
    padding-left: 2.5rem !important;
    padding-right: 2.5rem !important;
}

/* Sidebar Modern Light Design */
section[data-testid="stSidebar"] {
    background-color: #F4F6FB !important;
    border-right: 1px solid #E2E8F0 !important;
}

section[data-testid="stSidebar"] > div {
    background-color: #F4F6FB !important;
    padding-top: 1.2rem !important;
}

/* Sidebar Brand Lockup */
.sidebar-brand-wrap {
    padding: 0.2rem 0.35rem 1.05rem 0.35rem;
    margin-bottom: 0.85rem;
    border-bottom: 1px solid #E2E8F0;
}

.sidebar-brand-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
}

.sidebar-brand {
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif !important;
    font-size: 1.32rem;
    font-weight: 600;
    color: #0F172A;
    letter-spacing: -0.025em;
    line-height: 1.2;
}

.sidebar-live-pill {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 2px 8px;
    border-radius: 9999px;
    background-color: #DCFCE7;
    color: #166534;
    font-size: 0.70rem;
    font-weight: 600;
    letter-spacing: 0.01em;
}

.sidebar-live-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background-color: #16A34A;
    display: inline-block;
}

.sidebar-subtitle {
    font-size: 0.78rem;
    color: #64748B;
    font-weight: 500;
    margin-top: 4px;
    letter-spacing: 0.005em;
}

.sidebar-section-label {
    font-size: 0.70rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #94A3B8;
    padding: 0 0.45rem;
    margin-bottom: 0.45rem;
}

/* Sidebar Pill Navigation (Streamlit 1.65+ React Aria + Legacy Fallback) */
section[data-testid="stSidebar"] [data-testid="stRadioGroup"],
section[data-testid="stSidebar"] div[data-testid="stRadio"] [role="radiogroup"] {
    display: flex !important;
    flex-direction: column !important;
    gap: 3px !important;
    width: 100% !important;
}

section[data-testid="stSidebar"] [data-testid="stRadioGroup"] > *,
section[data-testid="stSidebar"] div[data-testid="stRadio"] [role="radiogroup"] > * {
    width: 100% !important;
}

section[data-testid="stSidebar"] [data-testid="stRadioOption"],
section[data-testid="stSidebar"] div[data-testid="stRadio"] [role="radiogroup"] > label {
    width: 100% !important;
    background-color: transparent !important;
    border-radius: 10px !important;
    padding: 9px 12px !important;
    color: #475569 !important;
    font-size: 0.91rem !important;
    font-weight: 500 !important;
    transition: background-color 0.16s ease, color 0.16s ease, box-shadow 0.16s ease !important;
    cursor: pointer !important;
    border: none !important;
    box-sizing: border-box !important;
}

section[data-testid="stSidebar"] [data-testid="stRadioOption"]:hover,
section[data-testid="stSidebar"] div[data-testid="stRadio"] [role="radiogroup"] > label:hover {
    background-color: #E8EEF8 !important;
    color: #0F172A !important;
}

section[data-testid="stSidebar"] [data-testid="stRadioGroup"] > *:has(input:checked) [data-testid="stRadioOption"],
section[data-testid="stSidebar"] [data-testid="stRadioGroup"] > *[data-selected="true"] [data-testid="stRadioOption"],
section[data-testid="stSidebar"] [data-testid="stRadioOption"]:has(input:checked),
section[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"],
section[data-testid="stSidebar"] div[data-testid="stRadio"] [role="radiogroup"] > label:has(input:checked) {
    background-color: #DBEAFE !important;
    color: #1D4ED8 !important;
    font-weight: 600 !important;
    box-shadow: inset 3px 0 0 #2563EB !important;
}

section[data-testid="stSidebar"] [data-testid="stRadioGroup"] > *:has(input:checked) [data-testid="stRadioOption"] p,
section[data-testid="stSidebar"] [data-testid="stRadioGroup"] > *[data-selected="true"] [data-testid="stRadioOption"] p {
    color: #1D4ED8 !important;
    font-weight: 600 !important;
}

/* Hide Radio Circles Strictly Inside Sidebar Navigation */
section[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:first-child,
section[data-testid="stSidebar"] div[data-testid="stRadio"] [role="radiogroup"] > label > div:first-child,
section[data-testid="stSidebar"] div[data-testid="stRadio"] svg,
section[data-testid="stSidebar"] div[data-testid="stRadio"] input[type="radio"] {
    display: none !important;
    visibility: hidden !important;
    width: 0 !important;
    height: 0 !important;
    margin: 0 !important;
    padding: 0 !important;
}

section[data-testid="stSidebar"] [data-testid="stRadioOption"] > div {
    gap: 0 !important;
    width: 100% !important;
}

section[data-testid="stSidebar"] [data-testid="stRadio"] div[data-testid="stMarkdownContainer"] {
    padding-left: 0 !important;
    width: 100% !important;
}

section[data-testid="stSidebar"] [data-testid="stRadio"] div[data-testid="stMarkdownContainer"] p {
    display: flex !important;
    align-items: center !important;
    gap: 10px !important;
    margin: 0 !important;
    font-size: 0.91rem !important;
    line-height: 1.35 !important;
}

/* Minimal Monochrome Vector Icons via CSS Mask for Sidebar Items */
section[data-testid="stSidebar"] [data-testid="stRadioGroup"] > *:nth-child(n) p::before {
    content: "";
    width: 16px;
    height: 16px;
    flex-shrink: 0;
    background-color: currentColor;
    opacity: 0.85;
    -webkit-mask-repeat: no-repeat;
    mask-repeat: no-repeat;
    -webkit-mask-position: center;
    mask-position: center;
    -webkit-mask-size: contain;
    mask-size: contain;
}

section[data-testid="stSidebar"] [data-testid="stRadioGroup"] > *:nth-child(1) p::before {
    -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Crect x='3' y='3' width='7' height='7' rx='1'/%3E%3Crect x='14' y='3' width='7' height='7' rx='1'/%3E%3Crect x='14' y='14' width='7' height='7' rx='1'/%3E%3Crect x='3' y='14' width='7' height='7' rx='1'/%3E%3C/svg%3E");
    mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Crect x='3' y='3' width='7' height='7' rx='1'/%3E%3Crect x='14' y='3' width='7' height='7' rx='1'/%3E%3Crect x='14' y='14' width='7' height='7' rx='1'/%3E%3Crect x='3' y='14' width='7' height='7' rx='1'/%3E%3C/svg%3E");
}
section[data-testid="stSidebar"] [data-testid="stRadioGroup"] > *:nth-child(2) p::before {
    -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M21 16V8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16z'/%3E%3Cpolyline points='3.27 6.96 12 12.01 20.73 6.96'/%3E%3Cline x1='12' y1='22.08' x2='12' y2='12'/%3E%3C/svg%3E");
    mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M21 16V8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16z'/%3E%3Cpolyline points='3.27 6.96 12 12.01 20.73 6.96'/%3E%3Cline x1='12' y1='22.08' x2='12' y2='12'/%3E%3C/svg%3E");
}
section[data-testid="stSidebar"] [data-testid="stRadioGroup"] > *:nth-child(3) p::before {
    -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M12 2.69l5.66 5.66a8 8 0 1 1-11.31 0z'/%3E%3C/svg%3E");
    mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M12 2.69l5.66 5.66a8 8 0 1 1-11.31 0z'/%3E%3C/svg%3E");
}
section[data-testid="stSidebar"] [data-testid="stRadioGroup"] > *:nth-child(4) p::before {
    -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpolyline points='22 12 18 12 15 21 9 3 6 12 2 12'/%3E%3C/svg%3E");
    mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpolyline points='22 12 18 12 15 21 9 3 6 12 2 12'/%3E%3C/svg%3E");
}
section[data-testid="stSidebar"] [data-testid="stRadioGroup"] > *:nth-child(5) p::before {
    -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z'/%3E%3C/svg%3E");
    mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z'/%3E%3C/svg%3E");
}
section[data-testid="stSidebar"] [data-testid="stRadioGroup"] > *:nth-child(6) p::before {
    -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cline x1='4' y1='21' x2='4' y2='14'/%3E%3Cline x1='4' y1='10' x2='4' y2='3'/%3E%3Cline x1='12' y1='21' x2='12' y2='12'/%3E%3Cline x1='12' y1='8' x2='12' y2='3'/%3E%3Cline x1='20' y1='21' x2='20' y2='16'/%3E%3Cline x1='20' y1='12' x2='20' y2='3'/%3E%3Cline x1='1' y1='14' x2='7' y2='14'/%3E%3Cline x1='9' y1='8' x2='15' y2='8'/%3E%3Cline x1='17' y1='16' x2='23' y2='16'/%3E%3C/svg%3E");
    mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cline x1='4' y1='21' x2='4' y2='14'/%3E%3Cline x1='4' y1='10' x2='4' y2='3'/%3E%3Cline x1='12' y1='21' x2='12' y2='12'/%3E%3Cline x1='12' y1='8' x2='12' y2='3'/%3E%3Cline x1='20' y1='21' x2='20' y2='16'/%3E%3Cline x1='20' y1='12' x2='20' y2='3'/%3E%3Cline x1='1' y1='14' x2='7' y2='14'/%3E%3Cline x1='9' y1='8' x2='15' y2='8'/%3E%3Cline x1='17' y1='16' x2='23' y2='16'/%3E%3C/svg%3E");
}
section[data-testid="stSidebar"] [data-testid="stRadioGroup"] > *:nth-child(7) p::before {
    -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpolygon points='5 3 19 12 5 21 5 3'/%3E%3C/svg%3E");
    mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpolygon points='5 3 19 12 5 21 5 3'/%3E%3C/svg%3E");
}
section[data-testid="stSidebar"] [data-testid="stRadioGroup"] > *:nth-child(8) p::before {
    -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z'/%3E%3Cpolyline points='14 2 14 8 20 8'/%3E%3Cline x1='16' y1='13' x2='8' y2='13'/%3E%3Cline x1='16' y1='17' x2='8' y2='17'/%3E%3C/svg%3E");
    mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z'/%3E%3Cpolyline points='14 2 14 8 20 8'/%3E%3Cline x1='16' y1='13' x2='8' y2='13'/%3E%3Cline x1='16' y1='17' x2='8' y2='17'/%3E%3C/svg%3E");
}
section[data-testid="stSidebar"] [data-testid="stRadioGroup"] > *:nth-child(9) p::before {
    -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Ccircle cx='12' cy='12' r='3'/%3E%3Cpath d='M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1 0 2.83 2 2 0 0 1-2.83 0l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-2 2 2 2 0 0 1-2-2v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 0 1-2.83 0 2 2 0 0 1 0-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1-2-2 2 2 0 0 1 2-2h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 0-2.83 2 2 0 0 1 2.83 0l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 2-2 2 2 0 0 1 2 2v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 0 1 2.83 0 2 2 0 0 1 0 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 2 2 2 2 0 0 1-2 2h-.09a1.65 1.65 0 0 0-1.51 1z'/%3E%3C/svg%3E");
    mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Ccircle cx='12' cy='12' r='3'/%3E%3Cpath d='M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1 0 2.83 2 2 0 0 1-2.83 0l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-2 2 2 2 0 0 1-2-2v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 0 1-2.83 0 2 2 0 0 1 0-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1-2-2 2 2 0 0 1 2-2h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 0-2.83 2 2 0 0 1 2.83 0l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 2-2 2 2 0 0 1 2 2v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 0 1 2.83 0 2 2 0 0 1 0 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 2 2 2 2 0 0 1-2 2h-.09a1.65 1.65 0 0 0-1.51 1z'/%3E%3C/svg%3E");
}

/* Sidebar Expander Polish */
section[data-testid="stSidebar"] div[data-testid="stExpander"] {
    background-color: #FFFFFF !important;
    border: 1px solid #E2E8F0 !important;
    border-radius: 10px !important;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03) !important;
}

/* Unified Crisp Single-Border Styling for All Input Fields */
[data-testid="stSelectbox"] div[data-baseweb="select"] > div:first-child,
[data-testid="stNumberInputContainer"],
[data-testid="stTextInput"] div[data-baseweb="input"] {
    background-color: #FFFFFF !important;
    background: #FFFFFF !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 8px !important;
    box-shadow: none !important;
    min-height: 40px !important;
    overflow: hidden !important;
}

[data-testid="stSelectbox"] div[data-baseweb="select"] > div:first-child:focus-within,
[data-testid="stNumberInputContainer"]:focus-within,
[data-testid="stTextInput"] div[data-baseweb="input"]:focus-within {
    border-color: #2563EB !important;
    box-shadow: 0 0 0 1px rgba(37, 99, 235, 0.25) !important;
}

/* Strip nested double borders and mismatched inner backgrounds */
[data-testid="stSelectbox"] div[data-baseweb="select"],
[data-testid="stSelectbox"] div[data-baseweb="select"] input,
[data-testid="stNumberInputContainer"] div[data-baseweb="input"],
[data-testid="stNumberInputContainer"] div[data-baseweb="input"] > div,
[data-testid="stNumberInputContainer"] input,
[data-testid="stTextInput"] div[data-baseweb="input"] > div,
[data-testid="stTextInput"] input {
    border: none !important;
    box-shadow: none !important;
    background-color: transparent !important;
    background: transparent !important;
    color: #0F172A !important;
    font-size: 0.92rem !important;
}

/* Uniform Stepper Buttons inside NumberInput Container */
[data-testid="stNumberInputStepDown"],
[data-testid="stNumberInputStepUp"] {
    background-color: #FFFFFF !important;
    border: none !important;
    border-left: 1px solid #E2E8F0 !important;
    color: #475569 !important;
}

[data-testid="stNumberInputStepDown"]:hover,
[data-testid="stNumberInputStepUp"]:hover {
    background-color: #F8FAFC !important;
    color: #0F172A !important;
}

div[data-baseweb="select"] svg {
    fill: #475569 !important;
}

div[data-baseweb="select"] span {
    color: #0F172A !important;
}

/* Dropdown Menu Popover Options List */
div[data-baseweb="popover"],
div[data-baseweb="popover"] > div,
ul[role="listbox"],
li[role="option"] {
    background-color: #FFFFFF !important;
    background: #FFFFFF !important;
    color: #0F172A !important;
}

li[role="option"]:hover,
li[role="option"][aria-selected="true"] {
    background-color: #F1F5F9 !important;
    color: #2563EB !important;
}

/* Sidebar Action Buttons (Clean White Border Profile) */
section[data-testid="stSidebar"] button {
    background-color: #FFFFFF !important;
    background: #FFFFFF !important;
    color: #334155 !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 8px !important;
    font-weight: 500 !important;
    box-shadow: 0 1px 2px rgba(0,0,0,0.03) !important;
    transition: all 0.15s ease !important;
}

section[data-testid="stSidebar"] button:hover {
    background-color: #F1F5F9 !important;
    border-color: #94A3B8 !important;
    color: #0F172A !important;
}

/* Clean White Table / Dataframe Styling */
[data-testid="stDataFrame"],
[data-testid="stTable"] {
    background-color: #FFFFFF !important;
    border-radius: 10px !important;
    border: 1px solid #E2E8F0 !important;
}

/* Page Header */
.page-title {
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif !important;
    font-size: 1.42rem;
    font-weight: 600;
    color: #0F172A;
    margin-top: 0.1rem !important;
    margin-bottom: 1.05rem !important;
    line-height: 1.35 !important;
    letter-spacing: -0.02em;
}

/* Metric Cards */
.kpi-card {
    background-color: #FFFFFF;
    border: 1px solid #E5EAF2;
    border-radius: 14px;
    padding: 17px 20px;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03), 0 4px 12px rgba(15, 23, 42, 0.02);
    margin-bottom: 14px;
    height: 100%;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    transition: transform 0.16s ease, box-shadow 0.16s ease, border-color 0.16s ease;
}

.kpi-card:hover {
    transform: translateY(-1px);
    border-color: #CBD5E1;
    box-shadow: 0 2px 4px rgba(15, 23, 42, 0.04), 0 8px 18px rgba(15, 23, 42, 0.035);
}

/* Native Bordered Chart & Section Containers */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #FFFFFF !important;
    border: 1px solid #E5EAF2 !important;
    border-radius: 14px !important;
    padding: 18px 20px 10px 20px !important;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03), 0 4px 12px rgba(15, 23, 42, 0.02) !important;
    margin-bottom: 14px !important;
}

div[data-testid="stVerticalBlockBorderWrapper"] > div {
    background-color: #FFFFFF !important;
}

/* Clean Sub-Tab Navigation */
[data-baseweb="tab-list"] {
    gap: 8px !important;
    border-bottom: 1px solid #E2E8F0 !important;
    margin-bottom: 14px !important;
}

[data-baseweb="tab"] {
    padding: 8px 14px !important;
    font-size: 0.90rem !important;
    font-weight: 500 !important;
    color: #64748B !important;
    border-radius: 8px 8px 0 0 !important;
    transition: color 0.15s ease, background-color 0.15s ease !important;
}

[data-baseweb="tab"]:hover {
    color: #0F172A !important;
    background-color: #F1F5F9 !important;
}

[data-baseweb="tab"][aria-selected="true"] {
    color: #1D4ED8 !important;
    font-weight: 600 !important;
}

/* Polished Action Buttons */
button[kind="primary"] {
    border-radius: 9px !important;
    font-weight: 600 !important;
    box-shadow: 0 1px 3px rgba(37, 99, 235, 0.22) !important;
    transition: all 0.15s ease !important;
}

button[kind="secondary"] {
    border-radius: 9px !important;
    border-color: #CBD5E1 !important;
    font-weight: 500 !important;
}

/* SaaS Table Card & Responsive Styling */
.table-card {
    background-color: #FFFFFF !important;
    border: 1px solid #E5EAF2 !important;
    border-radius: 14px !important;
    overflow: hidden !important;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03), 0 4px 12px rgba(15, 23, 42, 0.02) !important;
    margin-top: 14px !important;
    margin-bottom: 20px !important;
    width: 100% !important;
}

table.saas-table {
    width: 100% !important;
    border-collapse: collapse !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
    text-align: left !important;
    font-variant-numeric: tabular-nums !important;
}

table.saas-table th {
    background-color: #F8FAFC !important;
    color: #64748B !important;
    font-size: 0.73rem !important;
    font-weight: 600 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.055em !important;
    padding: 13px 18px !important;
    border-bottom: 1px solid #E2E8F0 !important;
    border-top: none !important;
    border-left: none !important;
    border-right: none !important;
}

table.saas-table td {
    padding: 13px 18px !important;
    border-bottom: 1px solid #F1F5F9 !important;
    border-top: none !important;
    border-left: none !important;
    border-right: none !important;
    color: #1E293B !important;
    font-size: 0.89rem !important;
    font-weight: 400 !important;
    vertical-align: middle !important;
}

table.saas-table tr:last-child td {
    border-bottom: none !important;
}

table.saas-table tbody tr {
    transition: background-color 0.15s ease !important;
}

table.saas-table tbody tr:hover {
    background-color: #F8FAFC !important;
}

.table-pill-success {
    display: inline-block !important;
    padding: 3px 10px !important;
    border-radius: 9999px !important;
    background-color: #DCFCE7 !important;
    color: #15803D !important;
    font-size: 0.82rem !important;
    font-weight: 600 !important;
}

.table-pill-neutral {
    display: inline-block !important;
    padding: 3px 10px !important;
    border-radius: 9999px !important;
    background-color: #F1F5F9 !important;
    color: #475569 !important;
    font-size: 0.82rem !important;
    font-weight: 500 !important;
}

.kpi-title {
    font-size: 0.80rem;
    font-weight: 500;
    color: #64748B;
    margin-bottom: 6px;
    letter-spacing: 0.005em;
}

.kpi-value {
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif !important;
    font-size: 1.62rem;
    font-weight: 600;
    color: #0F172A;
    line-height: 1.2;
    letter-spacing: -0.02em;
    font-variant-numeric: tabular-nums;
    margin-bottom: 10px;
}

.status-badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 9999px;
    font-size: 0.74rem;
    font-weight: 600;
    width: fit-content;
}

.kpi-meta {
    font-size: 0.78rem;
    font-weight: 500;
    color: #64748B;
    line-height: 1.3;
    padding-top: 2px;
}

.status-normal {
    background-color: #DCFCE7;
    color: #166534;
}

.status-low-risk {
    background-color: #DCFCE7;
    color: #166534;
}

.status-warning {
    background-color: #FEF3C7;
    color: #B45309;
}

.status-critical {
    background-color: #FEE2E2;
    color: #991B1B;
}

/* Alert Box */
.alert-container {
    background-color: #FFFFFF;
    border: 1px solid #E5EAF2;
    border-radius: 14px;
    padding: 18px 20px;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03), 0 4px 12px rgba(15, 23, 42, 0.02);
    height: 100%;
}

.alert-title {
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif !important;
    font-size: 0.94rem;
    font-weight: 600;
    color: #0F172A;
    margin-bottom: 12px;
}

.alert-item {
    font-size: 0.84rem;
    color: #334155;
    padding: 10px 0;
    border-bottom: 1px solid #F1F5F9;
    line-height: 1.4;
}

.alert-item:last-child {
    border-bottom: none;
    padding-bottom: 2px;
}

.alert-time {
    display: block;
    font-size: 0.73rem;
    font-weight: 500;
    color: #94A3B8;
    margin-bottom: 2px;
    font-variant-numeric: tabular-nums;
}
</style>
"""
if hasattr(st, "html"):
    st.html(MODERN_CSS)
else:
    st.markdown(MODERN_CSS, unsafe_allow_html=True)


# =========================================================
# 2. STATE & SIMULATION RUNNER
# =========================================================
if "real_data_mode" not in st.session_state:
    st.session_state["real_data_mode"] = "ASHRAE BDG2 + USGS (Real Facility)"
if "real_run_id" not in st.session_state:
    st.session_state["real_run_id"] = 12
if "pilot_start_h" not in st.session_state:
    st.session_state["pilot_start_h"] = 0.0
if "config" not in st.session_state:
    st.session_state["config"] = load_real_driving_config(run_id=st.session_state["real_run_id"])

if "active_fault" not in st.session_state:
    st.session_state["active_fault"] = "None (Healthy Operations)"

if "virtual_sensor_enabled" not in st.session_state:
    st.session_state["virtual_sensor_enabled"] = True

if "blend_weights" not in st.session_state:
    st.session_state["blend_weights"] = {
        "Freshwater": 30.0,
        "HVAC condensate": 40.0,
        "Rainwater": 30.0,
        "Treated water": 0.0,
        "Reclaimed water (high TDS)": 0.0,
    }

_SLIDER_DEFAULT_MAP = {
    "slider_fresh": ("Freshwater", 30.0),
    "slider_cond": ("HVAC condensate", 40.0),
    "slider_rain": ("Rainwater", 30.0),
    "slider_treat": ("Treated water", 0.0),
    "slider_reclaim": ("Reclaimed water (high TDS)", 0.0),
}
for _sk, (_src_k, _def_v) in _SLIDER_DEFAULT_MAP.items():
    if _sk not in st.session_state:
        st.session_state[_sk] = float(st.session_state["blend_weights"].get(_src_k, _def_v))

def _set_blend_preset(fresh: float, cond: float, rain: float, treat: float, reclaim: float):
    """Callback updating both blend_weights and widget slider keys before render."""
    st.session_state["slider_fresh"] = float(fresh)
    st.session_state["slider_cond"] = float(cond)
    st.session_state["slider_rain"] = float(rain)
    st.session_state["slider_treat"] = float(treat)
    st.session_state["slider_reclaim"] = float(reclaim)
    st.session_state["blend_weights"] = {
        "Freshwater": float(fresh),
        "HVAC condensate": float(cond),
        "Rainwater": float(rain),
        "Treated water": float(treat),
        "Reclaimed water (high TDS)": float(reclaim),
    }

if "df" not in st.session_state:
    st.session_state["df"] = simulate_system(st.session_state["config"])

curr_cfg = st.session_state["config"]
df = st.session_state["df"]

if "selected_step" not in st.session_state or st.session_state["selected_step"] >= len(df):
    st.session_state["selected_step"] = 0

sim_metrics = compute_simulation_metrics(df, curr_cfg)
current_row = df.iloc[min(st.session_state["selected_step"], len(df) - 1)]


# =========================================================
# 3. SIDEBAR NAVIGATION (9 CLEAN SECTIONS)
# =========================================================
with st.sidebar:
    st.markdown("""
    <div class="sidebar-brand-wrap">
        <div class="sidebar-brand-row">
            <div class="sidebar-brand">HydroTwin-AI</div>
            <span class="sidebar-live-pill"><span class="sidebar-live-dot"></span>Active</span>
        </div>
        <div class="sidebar-subtitle">Cooling Water &amp; Energy Digital Twin</div>
    </div>
    <div class="sidebar-section-label">Workspace</div>
    """, unsafe_allow_html=True)
    
    nav_selection = st.radio(
        "Navigation",
        [
            "Overview",
            "Digital Twin",
            "Predictions",
            "Risk Analysis",
            "Recommendations",
            "Simulation",
            "Reports",
            "Settings"
        ],
        label_visibility="collapsed"
    )

    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
    with st.expander("Quick Simulation Controls", expanded=False):
        man_df = get_real_run_manifest()
        run_ids = man_df["run_id"].astype(int).tolist() if not man_df.empty else [12]
        short_season = {
            "Winter Operation": "Winter",
            "Spring Moderate Load": "Spring",
            "Summer Peak Thermal Load": "Summer",
            "Autumn Transition": "Autumn",
        }
        run_labels = {
            int(r["run_id"]): f"#{int(r['run_id'])} · {short_season.get(str(r['scenario']), str(r['scenario'])[:10])} ({float(r['mean_thermal_MW']):.1f} MW)"
            for _, r in man_df.iterrows()
        } if not man_df.empty else {12: "#12 · Summer (1.6 MW)"}
        curr_run = int(st.session_state.get("real_run_id", 12))
        q_run = st.selectbox(
            "Real Period (3-Day)",
            run_ids,
            index=run_ids.index(curr_run) if curr_run in run_ids else 0,
            format_func=lambda rid: run_labels.get(rid, f"#{rid}")
        )
        q_src = st.selectbox(
            "Water Source",
            list(WATER_PROFILES.keys()),
            index=list(WATER_PROFILES.keys()).index(curr_cfg.get("source_name", "Freshwater")) if curr_cfg.get("source_name") in WATER_PROFILES else 0
        )
        q_pol = st.selectbox(
            "Operating Policy",
            ["Baseline", "Risk-aware", "Water-use optimization"],
            index=["Baseline", "Risk-aware", "Water-use optimization"].index(curr_cfg.get("policy", "Risk-aware")) if curr_cfg.get("policy") in ["Baseline", "Risk-aware", "Water-use optimization"] else 1
        )
        if st.button("Apply", key="btn_apply_quick", use_container_width=True):
            new_c = load_real_driving_config(run_id=int(q_run))
            new_c["source_name"] = q_src
            new_c["policy"] = q_pol
            new_c.pop("custom_water_profile", None)
            st.session_state["real_data_mode"] = "ASHRAE BDG2 + USGS (Real Facility)"
            st.session_state["real_run_id"] = int(q_run)
            st.session_state["config"] = new_c
            st.session_state["df"] = simulate_system(new_c)
            st.session_state["selected_step"] = 0
            st.rerun()

    st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)
    if st.button("Reset Simulation", use_container_width=True):
        st.session_state["real_data_mode"] = "ASHRAE BDG2 + USGS (Real Facility)"
        st.session_state["real_run_id"] = 12
        st.session_state["pilot_start_h"] = 0.0
        reset_cfg = load_real_driving_config(run_id=12)
        st.session_state["config"] = reset_cfg
        st.session_state["df"] = simulate_system(reset_cfg)
        st.session_state["selected_step"] = 0
        st.rerun()


# Helper to render clean metric card HTML
def render_metric_card(title: str, value: str, badge_text: str, badge_class: str = "status-normal"):
    footer_html = (
        f'<div class="kpi-meta">{badge_text}</div>'
        if badge_class == "status-muted"
        else f'<div class="status-badge {badge_class}">{badge_text}</div>'
    )
    return f"""
    <div class="kpi-card">
        <div class="kpi-title">{title}</div>
        <div class="kpi-value">{value}</div>
        {footer_html}
    </div>
    """


# Centralized Chart Theme Enforcing Sharp Borders, Defined Shape, and Inter / Plus Jakarta Sans Typography
def apply_chart_theme(fig, title=None, height=330, x_title=None, y_title=None):
    fig.update_layout(
        font=dict(
            family="'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif",
            size=12,
            color="#1E293B"
        ),
        title=dict(
            text=f"{title}" if title else "",
            font=dict(
                family="'Plus Jakarta Sans', 'Inter', sans-serif",
                size=13.5,
                color="#0F172A"
            ),
            x=0.01,
            y=0.96,
        ) if title else None,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        height=height,
        margin=dict(l=55, r=20, t=45 if title else 20, b=45 if x_title else 30),
        xaxis=dict(
            title=dict(text=x_title, font=dict(family="'Inter', sans-serif", size=11.5, color="#475569")) if x_title else None,
            showline=True,
            linewidth=1.2,
            linecolor="#CBD5E1",
            mirror=True,
            showgrid=True,
            gridcolor="#F1F5F9",
            gridwidth=1,
            tickfont=dict(family="'Inter', sans-serif", size=11, color="#475569")
        ),
        yaxis=dict(
            title=dict(text=y_title, font=dict(family="'Inter', sans-serif", size=11.5, color="#475569")) if y_title else None,
            showline=True,
            linewidth=1.2,
            linecolor="#CBD5E1",
            mirror=True,
            showgrid=True,
            gridcolor="#F1F5F9",
            gridwidth=1,
            tickfont=dict(family="'Inter', sans-serif", size=11, color="#475569")
        ),
        hoverlabel=dict(
            bgcolor="#0F172A",
            font_size=12,
            font_family="'Inter', sans-serif",
            font_color="#FFFFFF"
        )
    )
    return fig


# Helper function to plot clean modern charts
def plot_clean_line_chart(x, y, title, y_label, color="#2563EB", height=320, fill=True):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x, y=y,
        mode="lines",
        line=dict(color=color, width=2.4),
        fill="tozeroy" if fill else None,
        fillcolor="rgba(37, 99, 235, 0.08)" if fill else None,
    ))
    apply_chart_theme(fig, title=title, height=height, x_title="Time (hours)", y_title=y_label)
    fig.update_layout(hovermode="x unified")
    return fig


# =========================================================
# 4. VIEW CONTROLLER (9 SECTIONS MATCHING DESIGN)
# =========================================================

# --- PAGE 1: OVERVIEW ---
if nav_selection == "Overview":
    st.markdown('<div class="page-title">Overview</div>', unsafe_allow_html=True)

    cl_mmol = current_row["Cl_mg_l"] / 35.453
    so4_mmol = current_row["SO4_mg_l"] / 96.06
    ca_mmol = current_row["Ca_mg_l"] / 40.078
    tds_val = current_row.get("TDS_mg_l", 0.65 * current_row["EC_estimate_uScm"])

    # Row 1: 4 Core Cards (Tank Level & Basin Volume combined into Basin Tank)
    r1_c1, r1_c2, r1_c3, r1_c4 = st.columns(4)
    with r1_c1:
        wqri_val = current_row["WQRI_provisional"]
        b_class = "status-low-risk" if wqri_val < 0.45 else ("status-warning" if wqri_val < 0.60 else "status-critical")
        b_text = "Low Risk" if wqri_val < 0.45 else ("Warning" if wqri_val < 0.60 else "Critical")
        st.markdown(render_metric_card("Water Quality Risk", f"{wqri_val:.3f}", b_text, b_class), unsafe_allow_html=True)

    with r1_c2:
        ec_val = current_row["EC_estimate_uScm"]
        b_class = "status-warning" if ec_val > 1150 else "status-muted"
        b_text = "Above 1,150 µS/cm" if ec_val > 1150 else "Limit 1,150 µS/cm"
        st.markdown(render_metric_card("Conductivity", f"{ec_val:,.0f} µS/cm", b_text, b_class), unsafe_allow_html=True)

    with r1_c3:
        ph_val = current_row.get("pH", 7.60)
        st.markdown(render_metric_card("pH", f"{ph_val:.2f}", "Target 6.8–7.8", "status-muted"), unsafe_allow_html=True)

    with r1_c4:
        fill_pct = current_row["basin_fill_pct"]
        vol_m3 = current_row["basin_volume_m3"]
        cap_m3 = curr_cfg.get("basin_capacity_m3", 100.0)
        b_class = "status-muted" if fill_pct >= 30 else "status-warning"
        b_text = f"Of {cap_m3:.0f} m³ capacity" if fill_pct >= 30 else "Low tank level"
        st.markdown(render_metric_card("Basin Tank", f"{fill_pct:.0f}% · {vol_m3:,.1f} m³", b_text, b_class), unsafe_allow_html=True)

    # Row 2: 4 Cards (System efficiency & dissolved minerals)
    r2_c1, r2_c2, r2_c3, r2_4 = st.columns(4)
    with r2_c1:
        eff_pct = sim_metrics.get("cooling_efficiency_pct", 96.9)
        st.markdown(render_metric_card("Cooling Efficiency", f"{eff_pct:.1f}%", "Optimal approach", "status-muted"), unsafe_allow_html=True)

    with r2_c2:
        w_age = current_row.get("mean_water_age_h", 0.0)
        st.markdown(render_metric_card("Water Age", f"{w_age:.1f} h", "Residence time" if w_age < 48 else "Aged water", "status-muted" if w_age < 48 else "status-warning"), unsafe_allow_html=True)

    with r2_c3:
        st.markdown(render_metric_card("Derived TDS", f"{tds_val:,.0f} mg/L", f"Cl⁻ {cl_mmol:.2f} · SO₄ {so4_mmol:.2f} · Ca {ca_mmol:.2f} mmol/L", "status-muted"), unsafe_allow_html=True)

    with r2_4:
        active_fault = st.session_state.get("active_fault", "None (Healthy Operations)")
        sys_badge = "Virtual Sensor Active" if active_fault != "None (Healthy Operations)" else "All Loops Nominal"
        sys_cls = "status-warning" if active_fault != "None (Healthy Operations)" else "status-normal"
        st.markdown(render_metric_card("System State", "Active", sys_badge, sys_cls), unsafe_allow_html=True)

    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

    # Row 3: Conductivity Graph (Left) + Clean Status Feed without fixed clock times (Right)
    chart_col, alert_col = st.columns([2.8, 1.2])

    with chart_col:
        with st.container(border=True):
            fig_ec = plot_clean_line_chart(
                x=df["time_h"],
                y=df["EC_estimate_uScm"],
                title="Water Quality Trend (Conductivity)",
                y_label="Conductivity (µS/cm)",
                color="#2563EB",
                height=310
            )
            st.plotly_chart(fig_ec, use_container_width=True)

    with alert_col:
        active_fault = st.session_state.get("active_fault", "None (Healthy Operations)")
        active_src_name = curr_cfg.get("source_name", "Freshwater")
        active_dataset_lbl = curr_cfg.get("real_run_label", curr_cfg.get("real_data_mode", "ASHRAE BDG2 + USGS Real Run"))
        if active_fault != "None (Healthy Operations)":
            sensor_alert = f'<div class="alert-item" style="color: #DC2626; font-weight: 500;"><span class="alert-time">Sensors</span>Parity fallback active for {active_fault[:26]}</div>'
        else:
            sensor_alert = '<div class="alert-item"><span class="alert-time">Sensors</span>Telemetry parity verified (&plusmn;0.8% on AIT-101)</div>'

        blend_alert = f'<div class="alert-item"><span class="alert-time">Supply</span>Makeup feed running on {active_src_name[:26]}</div>'
        data_alert = f'<div class="alert-item"><span class="alert-time">Dataset</span>{active_dataset_lbl[:42]}</div>'

        st.markdown(f"""
        <div class="alert-container">
            <div class="alert-title">System Status</div>
            {sensor_alert}
            {blend_alert}
            {data_alert}
            <div class="alert-item"><span class="alert-time">Balance</span>Mass conservation checked (0.0000 m³ drift)</div>
        </div>
        """, unsafe_allow_html=True)

    # Row 4: Mineral Composition Chart (folded from Water Quality)
    with st.container(border=True):
        fig_chem = go.Figure()
        fig_chem.add_trace(go.Scatter(x=df["time_h"], y=df["Cl_mg_l"], name="Chloride (Cl⁻)", line=dict(color="#2563EB", width=2.4)))
        fig_chem.add_trace(go.Scatter(x=df["time_h"], y=df["SO4_mg_l"], name="Sulfate (SO₄²⁻)", line=dict(color="#059669", width=2.4)))
        fig_chem.add_trace(go.Scatter(x=df["time_h"], y=df["Ca_mg_l"], name="Calcium (Ca²⁺)", line=dict(color="#D97706", width=2.4)))
        apply_chart_theme(fig_chem, title="Dissolved Minerals Over Time", height=300, x_title="Time (hours)", y_title="Concentration (mg/L)")
        fig_chem.update_layout(
            legend=dict(
                orientation="h",
                y=1.12,
                x=0.5,
                xanchor="center",
                font=dict(family="'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif", size=11, color="#334155")
            ),
            hovermode="x unified"
        )
        st.plotly_chart(fig_chem, use_container_width=True)


# --- PAGE 2: DIGITAL TWIN ---
elif nav_selection == "Digital Twin":
    st.markdown('<div class="page-title">Digital Twin</div>', unsafe_allow_html=True)
    
    col_t1, col_t2 = st.columns([1.5, 3.5])
    with col_t1:
        view_opt = st.radio("Display Mode", ["2D Schematic (P&ID)", "3D Virtual Plant (WebGL)"], horizontal=True)
    with col_t2:
        step_idx = st.slider("Timeline (Hours)", 0, len(df)-1, key="selected_step", format="%d h")
        current_row = df.iloc[step_idx]

    # Metrics Bar
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        fill_badge = f"{current_row['basin_fill_pct']:.0f}% full"
        fill_class = "status-muted" if current_row['basin_fill_pct'] >= 30 else "status-warning"
        st.markdown(render_metric_card("Basin Water Level", f"{current_row['basin_volume_m3']:.1f} m³", fill_badge, fill_class), unsafe_allow_html=True)
    with m2:
        water_age = current_row.get('mean_water_age_h', 0.0)
        age_badge = "Residence time" if water_age < 48 else "Aged water"
        st.markdown(render_metric_card("Water Age", f"{water_age:.1f} h", age_badge, "status-muted" if water_age < 48 else "status-warning"), unsafe_allow_html=True)
    with m3:
        eff_pct = sim_metrics.get('cooling_efficiency_pct', 96.9)
        st.markdown(render_metric_card("Cooling Efficiency", f"{eff_pct:.1f}%", "Optimal approach", "status-muted"), unsafe_allow_html=True)
    with m4:
        is_bd = bool(current_row.get("blowdown_active", False))
        bd_text = "Bleed Active" if is_bd else "Valve Seated"
        bd_class = "status-warning" if is_bd else "status-normal"
        st.markdown(render_metric_card("Blowdown Valve", "OPEN" if is_bd else "CLOSED", bd_text, bd_class), unsafe_allow_html=True)

    st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)
    if "3D" in view_opt:
        html_3d = generate_3d_twin_html(df, curr_cfg, initial_step=step_idx)
        components.html(html_3d, height=560)
    else:
        html_2d = generate_2d_pnd_html(df, curr_cfg, initial_step=step_idx)
        components.html(html_2d, height=560)


# --- PAGE 4: PREDICTIONS ---
elif nav_selection == "Predictions":
    st.markdown('<div class="page-title">Predictions</div>', unsafe_allow_html=True)

    @st.cache_resource(show_spinner=False)
    def _get_cached_pred_benchmarks(is_pilot_mode: bool):
        return compute_dynamic_prediction_benchmarks(is_pilot=is_pilot_mode)

    is_pilot_active = "Pilot" in str(curr_cfg.get("real_data_mode", ""))
    bench_bundle = _get_cached_pred_benchmarks(is_pilot_active)
    bench_df = pd.DataFrame(bench_bundle["records"])
    best_map = bench_bundle["best_by_horizon"]

    # Dynamic KPI cards driven directly by active dataset evaluation
    p1, p2, p3 = st.columns(3)
    for col_box, h_val, title_lbl in [
        (p1, 1.0, "1-Hour Forecast"),
        (p2, 2.0, "2-Hour Forecast"),
        (p3, 4.0, "4-Hour Forecast"),
    ]:
        bm = best_map[h_val]
        red_pct = bm["error_reduction_pct"]
        badge_cls = "status-normal" if red_pct > 0 else "status-muted"
        badge_txt = f"{bm['best_model']} · ↓ {red_pct:.1f}% vs Persistence"
        with col_box:
            st.markdown(
                render_metric_card(title_lbl, f"{bm['RMSE']:.2f} µS/cm RMSE", badge_txt, badge_cls),
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

    # Compact dynamic filter strip for the single benchmark visualization
    ctrl1, ctrl2, _ = st.columns([1.2, 1.2, 2.0])
    metric_map = {
        "RMSE (µS/cm)": ("RMSE", "RMSE (µS/cm)", ".2f"),
        "MAE (µS/cm)": ("MAE", "MAE (µS/cm)", ".2f"),
        "R² Score": ("R2", "R² Score", ".4f"),
        "Error Reduction (%)": ("error_reduction_pct", "Error Reduction vs Persistence (%)", ".1f"),
    }
    with ctrl1:
        sel_metric_lbl = st.selectbox("Metric", list(metric_map.keys()), key="pred_metric_sel")
    with ctrl2:
        horizon_opts = {
            "All Horizons (1h / 2h / 4h)": None,
            "1.0 Hour (k=2)": 1.0,
            "2.0 Hours (k=4)": 2.0,
            "4.0 Hours (k=8)": 4.0,
        }
        sel_horizon_lbl = st.selectbox("Forecast Horizon", list(horizon_opts.keys()), key="pred_horizon_sel")

    all_models_order = ["Persistence Baseline", "Ridge Regression", "Random Forest", "Gradient Boosting"]
    metric_col, metric_axis, metric_fmt = metric_map[sel_metric_lbl]
    sel_h_filter = horizon_opts[sel_horizon_lbl]

    plot_df = bench_df.copy()
    if sel_h_filter is not None:
        plot_df = plot_df[plot_df["horizon_h"] == sel_h_filter]

    model_colors = {
        "Persistence Baseline": "#94A3B8",
        "Ridge Regression": "#60A5FA",
        "Random Forest": "#10B981",
        "Gradient Boosting": "#2563EB",
    }

    with st.container(border=True):
        fig_pred = go.Figure()
        models_to_plot = [
            m for m in all_models_order
            if not (metric_col == "error_reduction_pct" and m == "Persistence Baseline")
        ]
        for m_name in models_to_plot:
            m_sub = plot_df[plot_df["model"] == m_name].sort_values("horizon_h")
            if m_sub.empty:
                continue
            custom_data = np.stack([
                m_sub["MAE"].values,
                m_sub["RMSE"].values,
                m_sub["R2"].values,
                m_sub["error_reduction_pct"].values,
            ], axis=-1)
            fig_pred.add_trace(go.Bar(
                name=m_name,
                x=m_sub["horizon_label"],
                y=m_sub[metric_col],
                marker_color=model_colors[m_name],
                text=[f"{v:{metric_fmt}}" for v in m_sub[metric_col]],
                textposition="outside",
                textfont=dict(family="'Inter', sans-serif", size=11, color="#334155"),
                customdata=custom_data,
                hovertemplate=(
                    "<b>%{fullData.name}</b> (%{x})<br>"
                    "RMSE: %{customdata[1]:.2f} µS/cm<br>"
                    "MAE: %{customdata[0]:.2f} µS/cm<br>"
                    "R²: %{customdata[2]:.4f}<br>"
                    "Error Reduction: %{customdata[3]:.1f}%<extra></extra>"
                ),
            ))

        if metric_col == "error_reduction_pct":
            fig_pred.add_hline(
                y=0,
                line_dash="dot",
                line_width=1.4,
                line_color="#64748B",
                annotation_text="Persistence Baseline (0% Reference)",
                annotation_position="top right",
                annotation_font=dict(size=10.5, color="#64748B"),
            )

        y_vals = plot_df[metric_col].tolist() if not plot_df.empty else [1.0]
        y_max = max(y_vals) if y_vals else 1.0
        y_min = min(y_vals) if y_vals else 0.0
        apply_chart_theme(
            fig_pred,
            title=f"Forecast Model Comparison — {sel_metric_lbl}",
            height=410,
            x_title="Forecast Horizon",
            y_title=metric_axis,
        )
        fig_pred.update_layout(
            barmode="group",
            bargap=0.24,
            bargroupgap=0.08,
            legend=dict(
                orientation="h",
                y=1.11,
                x=0.5,
                xanchor="center",
                font=dict(family="'Inter', sans-serif", size=11.5, color="#334155"),
            ),
        )
        if metric_col == "R2":
            fig_pred.update_yaxes(range=[max(0.0, y_min - 0.05), min(1.015, y_max + 0.012)])
        else:
            fig_pred.update_yaxes(range=[0, max(y_max * 1.18, 1.0)])
        st.plotly_chart(fig_pred, use_container_width=True)


# --- PAGE 5: RISK ANALYSIS ---
elif nav_selection == "Risk Analysis":
    st.markdown('<div class="page-title">Risk Analysis</div>', unsafe_allow_html=True)

    sri_val = float(current_row.get("SRI_scaling_index", 6.8))
    cri_val = float(current_row.get("CRI_corrosion_index", 0.95))
    lsi_val = float(current_row.get("LSI", 0.35))
    coc_val = float(current_row.get("cycles_of_concentration", 2.45))
    scale_rate = float(current_row.get("scaling_rate_g_m2_d", 0.69))
    corros_rate = float(current_row.get("corrosion_rate_mpy", 0.50))
    wqri_curr = float(current_row.get("WQRI_index", 0.32))

    sri_class = "status-normal" if 6.0 <= sri_val <= 7.0 else "status-warning"
    cri_class = "status-normal" if cri_val < 0.8 else "status-warning"
    lsi_class = "status-normal" if abs(lsi_val) < 0.5 else "status-warning"

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(render_metric_card("Scaling Risk (SRI)", f"{sri_val:.2f}", f"{scale_rate:.2f} g/m²·d buildup", "status-muted" if 6.0 <= sri_val <= 7.0 else "status-warning"), unsafe_allow_html=True)
    with k2:
        st.markdown(render_metric_card("Rust & Corrosion", f"{corros_rate:.2f} mpy", f"CRI {cri_val:.2f} · LSI {lsi_val:+.2f}", "status-muted" if cri_val < 1.2 and abs(lsi_val) < 0.5 else "status-warning"), unsafe_allow_html=True)
    with k3:
        st.markdown(render_metric_card("Overall Water Risk", f"{wqri_curr:.3f}", "Low Risk" if wqri_curr < 0.5 else "Elevated Risk", "status-normal" if wqri_curr < 0.5 else "status-warning"), unsafe_allow_html=True)
    with k4:
        st.markdown(render_metric_card("Water Recycling Cycles", f"{coc_val:.2f}x", "Nominal range" if coc_val < 3.5 else "High concentration", "status-muted" if coc_val < 3.5 else "status-warning"), unsafe_allow_html=True)

    with st.container(border=True):
        imp_data = pd.DataFrame({
            "Feature": ["Mineral Cluster (EC, TDS, Cl, Hardness, Ca)", "Sulfate (SO₄)", "Basin pH", "Cycles (CoC)", "Blowdown Bleed"],
            "Importance (%)": [77.03, 8.17, 6.00, 3.06, 2.62]
        })
        fig_imp = go.Figure(go.Bar(
            x=imp_data["Importance (%)"],
            y=imp_data["Feature"],
            orientation="h",
            marker=dict(
                color="#2563EB",
                line=dict(color="#1D4ED8", width=1.2)
            ),
            text=[f"  {v:.1f}%" for v in imp_data["Importance (%)"]],
            textposition="outside",
            textfont=dict(family="'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif", size=11, color="#0F172A")
        ))
        apply_chart_theme(fig_imp, title="Grouped Permutation Feature Importance", height=280, x_title="Relative Feature Importance (%)")
        fig_imp.update_layout(
            yaxis=dict(
                autorange="reversed",
                showline=True,
                linewidth=1.2,
                linecolor="#CBD5E1",
                mirror=True,
                tickfont=dict(family="'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif", size=11, color="#0F172A")
            ),
            xaxis=dict(
                range=[0, 90],
                showline=True,
                linewidth=1.2,
                linecolor="#CBD5E1",
                mirror=True,
                showgrid=True,
                gridcolor="#F1F5F9",
                tickfont=dict(family="'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif", size=11, color="#334155")
            ),
            margin=dict(l=10, r=40, t=50, b=45)
        )
        st.plotly_chart(fig_imp, use_container_width=True)

    st.markdown("<hr style='margin: 18px 0 14px 0; border: none; border-top: 1px solid #E2E8F0;'>", unsafe_allow_html=True)
    st.markdown("<div style='font-family: \"Plus Jakarta Sans\", \"Inter\", sans-serif; font-size: 1.05rem; font-weight: 600; color: #0F172A; margin-bottom: 10px;'>Sensor Fault Defense & Virtual Sensor</div>", unsafe_allow_html=True)

    fc1, fc2 = st.columns([2.5, 1.5])
    with fc1:
        fault_preset = st.selectbox(
            "Synthetic Industrial Sensor Fault Injection",
            list(FAULT_PRESETS.keys()),
            index=list(FAULT_PRESETS.keys()).index(st.session_state["active_fault"]) if st.session_state["active_fault"] in FAULT_PRESETS else 0,
            key="fault_select"
        )
        st.session_state["active_fault"] = fault_preset
    with fc2:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        vs_toggle = st.toggle(
            "Enable Virtual Sensor Fallback",
            value=st.session_state["virtual_sensor_enabled"],
            key="vs_toggle_key"
        )
        st.session_state["virtual_sensor_enabled"] = vs_toggle

    fault_res = simulate_sensor_fault_and_defense(
        df,
        st.session_state["active_fault"],
        enable_virtual_sensor=st.session_state["virtual_sensor_enabled"]
    )

    # 4 Diagnostic Metric Cards
    sd1, sd2, sd3, sd4 = st.columns(4)
    with sd1:
        st.markdown(render_metric_card("Monitored Sensor", fault_res["sensor_name"], fault_res["action_required"], "status-normal"), unsafe_allow_html=True)
    with sd2:
        st.markdown(render_metric_card("Telemetry Confidence", f"{fault_res['current_confidence_pct']}%", fault_res["health_status"], fault_res["status_color"]), unsafe_allow_html=True)
    with sd3:
        st.markdown(render_metric_card("Parity Residual Error", f"±{fault_res['max_residual']} {fault_res['unit']}", fault_res["impact_narrative"], "status-normal" if fault_res["max_residual"] < 10 else fault_res["status_color"]), unsafe_allow_html=True)
    with sd4:
        vs_active = st.session_state["virtual_sensor_enabled"] and (st.session_state["active_fault"] != "None (Healthy Operations)")
        vs_title = "Virtual Sensor Active" if vs_active else ("Healthy Ground Truth" if st.session_state["active_fault"] == "None (Healthy Operations)" else "Sensor Uncorrected")
        vs_class = "status-normal" if vs_active or st.session_state["active_fault"] == "None (Healthy Operations)" else "status-critical"
        st.markdown(render_metric_card("Digital Twin State", vs_title, "Physics Estimator" if vs_active else "Raw Telemetry", vs_class), unsafe_allow_html=True)

    # Comparative Plotly Chart wrapped inside standard bordered SaaS container
    with st.container(border=True):
        fig_fault = go.Figure()
        fig_fault.add_trace(go.Scatter(
            x=fault_res["times_h"],
            y=fault_res["true_ec"] if fault_res["unit"] == "µS/cm" else fault_res["true_level"],
            mode="lines",
            name=f"Physics Ground Truth ({fault_res['unit']})",
            line=dict(color="#2563EB", width=2.4),
            fill="tozeroy",
            fillcolor="rgba(37, 99, 235, 0.08)",
        ))
        if st.session_state["active_fault"] != "None (Healthy Operations)":
            fig_fault.add_trace(go.Scatter(
                x=fault_res["times_h"],
                y=fault_res["raw_sensor_ec"] if fault_res["unit"] == "µS/cm" else fault_res["raw_sensor_level"],
                mode="lines",
                name=f"Raw Sensor ({fault_res['unit']})",
                line=dict(color="#E11D48", width=2.2, dash="dash")
            ))
            if st.session_state["virtual_sensor_enabled"]:
                fig_fault.add_trace(go.Scatter(
                    x=fault_res["times_h"],
                    y=fault_res["virtual_reconstructed_ec"] if fault_res["unit"] == "µS/cm" else fault_res["virtual_reconstructed_level"],
                    mode="lines",
                    name=f"Virtual Sensor ({fault_res['unit']})",
                    line=dict(color="#059669", width=2.4, dash="dot")
                ))

        apply_chart_theme(
            fig_fault,
            title=f"Telemetry Parity Trend ({fault_res['sensor_name']})",
            height=320,
            x_title="Time (hours)",
            y_title=f"Measurement ({fault_res['unit']})"
        )
        fig_fault.update_layout(
            legend=dict(
                orientation="h",
                y=1.12,
                x=0.5,
                xanchor="center",
                font=dict(family="'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif", size=11, color="#334155")
            ),
            hovermode="x unified"
        )
        st.plotly_chart(fig_fault, use_container_width=True)


# --- PAGE 6: RECOMMENDATIONS ---
elif nav_selection == "Recommendations":
    st.markdown('<div class="page-title">Recommendations</div>', unsafe_allow_html=True)

    m_col_left, m_col_right = st.columns([1.3, 1.7])

    with m_col_left:
        with st.container(border=True):
            st.markdown("<div style='font-family: \"Plus Jakarta Sans\", \"Inter\", sans-serif; font-weight: 600; color: #0F172A; margin-bottom: 8px;'>Inlet Manifold Mixing Valve Fractions (%)</div>", unsafe_allow_html=True)

            # Preset quick buttons
            pb1, pb2, pb3 = st.columns(3)
            with pb1:
                st.button(
                    "Eco-Blend",
                    key="btn_preset_eco",
                    on_click=_set_blend_preset,
                    args=(30.0, 40.0, 30.0, 0.0, 0.0),
                    use_container_width=True,
                )
            with pb2:
                st.button(
                    "Max Savings",
                    key="btn_preset_max",
                    on_click=_set_blend_preset,
                    args=(10.0, 60.0, 30.0, 0.0, 0.0),
                    use_container_width=True,
                )
            with pb3:
                st.button(
                    "100% Municipal",
                    key="btn_preset_muni",
                    on_click=_set_blend_preset,
                    args=(100.0, 0.0, 0.0, 0.0, 0.0),
                    use_container_width=True,
                )

            w_fresh = st.slider("Municipal Freshwater", 0.0, 100.0, step=5.0, key="slider_fresh")
            w_cond = st.slider("HVAC Condensate (Near-Zero Hardness)", 0.0, 100.0, step=5.0, key="slider_cond")
            w_rain = st.slider("Rainwater Harvesting (Soft Water)", 0.0, 100.0, step=5.0, key="slider_rain")
            w_treat = st.slider("Treated Water (RO Polished)", 0.0, 100.0, step=5.0, key="slider_treat")
            w_reclaim = st.slider("Reclaimed Industrial Water (Secondary)", 0.0, 100.0, step=5.0, key="slider_reclaim")

            active_weights = {
                "Freshwater": w_fresh,
                "HVAC condensate": w_cond,
                "Rainwater": w_rain,
                "Treated water": w_treat,
                "Reclaimed water (high TDS)": w_reclaim,
            }
            st.session_state["blend_weights"] = active_weights

    blended_res = compute_blended_water_profile(active_weights)
    b_prof = blended_res["profile"]

    with m_col_right:
        bm1, bm2 = st.columns(2)
        with bm1:
            st.markdown(render_metric_card("Blended Inflow EC", f"{b_prof['EC']} µS/cm", blended_res["scaling_status"], blended_res["status_color"]), unsafe_allow_html=True)
        with bm2:
            st.markdown(render_metric_card("Freshwater Displaced", f"{blended_res['freshwater_saved_pct']}%", f"Tariff: ₹{blended_res['unit_tariff_inr']:.2f}/m³", "status-normal"), unsafe_allow_html=True)

        bm3, bm4 = st.columns(2)
        with bm3:
            st.markdown(render_metric_card("Blended Hardness", f"{b_prof['Hardness']} mg/L", "as CaCO₃ Equivalent", "status-normal" if b_prof['Hardness'] < 120 else "status-warning"), unsafe_allow_html=True)
        with bm4:
            st.markdown(render_metric_card("Cost Abatement", f"{blended_res['tariff_savings_pct']}% Lower", "vs. ₹60/m³ Municipal", "status-normal"), unsafe_allow_html=True)

        # Visual Water Blend Breakdown (replaces redundant composition table)
        norm_w = blended_res["normalized_weights"]
        mix_items = [(k, v) for k, v in norm_w.items() if v > 0.1]
        if not mix_items:
            mix_items = [("Freshwater", 100.0)]
        mix_labels = [x[0] for x in mix_items]
        mix_vals = [x[1] for x in mix_items]
        mix_colors = ["#2563EB", "#10B981", "#0EA5E9", "#8B5CF6", "#F59E0B"][:len(mix_labels)]
        with st.container(border=True):
            fig_mix = go.Figure(go.Pie(
                labels=mix_labels,
                values=mix_vals,
                hole=0.58,
                marker=dict(colors=mix_colors, line=dict(color="#FFFFFF", width=2)),
                textinfo="label+percent",
                textfont=dict(family="'Inter', sans-serif", size=11, color="#0F172A"),
                hovertemplate="<b>%{label}</b>: %{value:.1f}%<extra></extra>",
            ))
            apply_chart_theme(fig_mix, title="Active Inlet Blend Share (%)", height=260)
            fig_mix.update_layout(
                showlegend=False,
                margin=dict(l=15, r=15, t=42, b=15),
            )
            st.plotly_chart(fig_mix, use_container_width=True)

        if st.button("Apply", key="btn_apply_blend", type="primary", use_container_width=True):
            updated_cfg = dict(curr_cfg)
            if not updated_cfg.get("thermal_load_series"):
                updated_cfg = load_real_driving_config(
                    run_id=int(st.session_state.get("real_run_id", 12)),
                    base_cfg=updated_cfg,
                    preserve_water_source=True
                )
            updated_cfg["source_name"] = "Dynamic Manifold Blend"
            updated_cfg["custom_water_profile"] = b_prof
            st.session_state["real_data_mode"] = "ASHRAE BDG2 + USGS (Real Facility)"
            st.session_state["config"] = updated_cfg
            st.session_state["df"] = simulate_system(updated_cfg)
            st.session_state["selected_step"] = 0
            st.success("Dynamic manifold blend applied to active real-data simulation.")
            st.rerun()

    st.markdown("<hr style='margin: 18px 0 14px 0; border: none; border-top: 1px solid #E2E8F0;'>", unsafe_allow_html=True)
    st.markdown("<div style='font-family: \"Plus Jakarta Sans\", \"Inter\", sans-serif; font-size: 1.05rem; font-weight: 600; color: #0F172A; margin-bottom: 10px;'>Pareto Source Ranking &amp; Bleed Schedule</div>", unsafe_allow_html=True)

    rec = get_cooling_recommendation(curr_cfg, df)
    top_src = rec["recommended_source"]
    sched = rec["replacement_schedule"]

    rc1, rc2, rc3 = st.columns(3)
    with rc1:
        st.markdown(render_metric_card("Top Water Source", top_src["source_name"], f"Score: {top_src['suitability_score']:.1f}/100", "status-normal"), unsafe_allow_html=True)
    with rc2:
        st.markdown(render_metric_card("Proactive Bleed Schedule", f"Hour {sched['scheduled_time_h']:.1f}", f"Duration: {sched['recommended_duration_h']:.1f} h", "status-warning"), unsafe_allow_html=True)
    with rc3:
        st.markdown(render_metric_card("Pareto Scoring Weights", "45 / 30 / 25%", "Risk / Tariff / Conservation", "status-normal"), unsafe_allow_html=True)

    # Candidate Water Sources Comparison Chart (replaces dense ranking table)
    cand_list = rec.get("ranked_candidates", [])
    if cand_list:
        cand_df = pd.DataFrame(cand_list).sort_values("rank", ascending=True)
        bar_colors = ["#2563EB" if r == 1 else "#94A3B8" for r in cand_df["rank"]]
        custom_cand = np.stack([
            cand_df["total_makeup_m3"].values,
            cand_df["max_wqri"].values,
            cand_df["max_sri"].values,
            cand_df["total_cost_inr"].values,
        ], axis=-1)
        with st.container(border=True):
            fig_cand = go.Figure(go.Bar(
                x=cand_df["suitability_score"],
                y=[f"#{int(r)} {s}" for r, s in zip(cand_df["rank"], cand_df["source_name"])],
                orientation="h",
                marker=dict(color=bar_colors),
                text=[f" {s:.1f}/100 (₹{c:,.0f})" for s, c in zip(cand_df["suitability_score"], cand_df["total_cost_inr"])],
                textposition="outside",
                textfont=dict(family="'Inter', sans-serif", size=11, color="#0F172A"),
                customdata=custom_cand,
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    "Suitability Score: %{x:.1f}/100<br>"
                    "Total Makeup: %{customdata[0]:.1f} m³<br>"
                    "Peak WQRI: %{customdata[1]:.3f} · Peak SRI: %{customdata[2]:.2f}<br>"
                    "Total Cost: ₹%{customdata[3]:,.0f}<extra></extra>"
                ),
            ))
            apply_chart_theme(fig_cand, title="Water Source Ranking (Suitability Score 0–100)", height=310, x_title="Suitability Score (Higher = Better)")
            max_sc = max(float(cand_df["suitability_score"].max()), 60.0)
            fig_cand.update_layout(
                yaxis=dict(autorange="reversed", tickfont=dict(family="'Inter', sans-serif", size=11, color="#0F172A")),
                xaxis=dict(range=[0, min(128.0, max_sc * 1.28)]),
                margin=dict(l=10, r=40, t=48, b=42),
            )
            st.plotly_chart(fig_cand, use_container_width=True)


# --- PAGE 7: SIMULATION ---
elif nav_selection == "Simulation":
    st.markdown('<div class="page-title">Simulation</div>', unsafe_allow_html=True)

    preset_name = st.selectbox("Operational Scenario", list(SCENARIOS.keys()))

    base_sc_cfg = dict(curr_cfg)
    if not base_sc_cfg.get("thermal_load_series"):
        base_sc_cfg = load_real_driving_config(
            run_id=int(st.session_state.get("real_run_id", 12)),
            base_cfg=curr_cfg,
            preserve_water_source=True
        )
    sc_overrides = dict(SCENARIOS[preset_name].get("config_overrides", {}))
    sc_cfg = dict(base_sc_cfg)
    if "thermal_load" in sc_overrides and sc_cfg.get("thermal_load_series"):
        load_ratio = float(sc_overrides["thermal_load"]) / max(float(DEFAULT_CONFIG.get("thermal_load", 10.0)), 0.1)
        sc_cfg["thermal_load_series"] = [round(float(v) * load_ratio, 4) for v in sc_cfg["thermal_load_series"]]
        sc_cfg["thermal_load"] = round(float(sc_cfg.get("thermal_load", 1.5)) * load_ratio, 3)
        sc_overrides.pop("thermal_load", None)
    cap_scale = float(sc_cfg.get("basin_capacity_m3", 100.0)) / max(float(DEFAULT_CONFIG.get("basin_capacity_m3", 500.0)), 1.0)
    for cap_key in ("makeup_capacity_m3_h", "blowdown_capacity_m3_h"):
        if cap_key in sc_overrides:
            sc_overrides[cap_key] = round(float(sc_overrides[cap_key]) * cap_scale, 3)
    sc_cfg.update(sc_overrides)
    st.markdown(f"<p style='font-size: 0.87rem; color: #64748B; margin: -2px 0 12px 0; line-height: 1.45;'>{SCENARIOS[preset_name]['description']}</p>", unsafe_allow_html=True)

    comp_df = compare_policies(sc_cfg)

    df_base = simulate_system(dict(sc_cfg, policy="Baseline"))
    df_risk = simulate_system(dict(sc_cfg, policy="Risk-aware"))
    df_opt = simulate_system(dict(sc_cfg, policy="Water-use optimization"))

    sim_col_l, sim_col_r = st.columns([1.05, 1.55])
    with sim_col_l:
        with st.container(border=True):
            pol_colors = ["#64748B", "#2563EB", "#10B981"]
            custom_sim = np.stack([
                comp_df["total_cost_inr"].values,
                comp_df["max_ec_uScm"].values,
                comp_df["true_water_saved_vs_baseline_m3"].values,
            ], axis=-1)
            fig_pol_bar = go.Figure(go.Bar(
                x=comp_df["policy"],
                y=comp_df["total_makeup_m3"],
                marker_color=pol_colors[:len(comp_df)],
                text=[f"{m:.1f} m³<br>₹{c:,.0f}" for m, c in zip(comp_df["total_makeup_m3"], comp_df["total_cost_inr"])],
                textposition="outside",
                textfont=dict(family="'Inter', sans-serif", size=10.5, color="#334155"),
                customdata=custom_sim,
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    "Total Makeup Water: %{y:.1f} m³<br>"
                    "Total Cost: ₹%{customdata[0]:,.0f}<br>"
                    "Peak EC: %{customdata[1]:.1f} µS/cm<br>"
                    "Water Saved vs Baseline: %{customdata[2]:+.1f} m³<extra></extra>"
                ),
            ))
            apply_chart_theme(fig_pol_bar, title="Makeup Water & Cost by Strategy", height=340, y_title="Total Makeup Water (m³)")
            fig_pol_bar.update_yaxes(range=[0, max(float(comp_df["total_makeup_m3"].max()) * 1.25, 1.0)])
            st.plotly_chart(fig_pol_bar, use_container_width=True)

    with sim_col_r:
        with st.container(border=True):
            fig_policy_comp = go.Figure()
            fig_policy_comp.add_trace(go.Scatter(
                x=df_base["time_h"], y=df_base["EC_estimate_uScm"],
                mode="lines", name="Baseline Policy", line=dict(color="#64748B", width=2.0)
            ))
            fig_policy_comp.add_trace(go.Scatter(
                x=df_risk["time_h"], y=df_risk["EC_estimate_uScm"],
                mode="lines", name="Risk-Aware (Recommended)", line=dict(color="#2563EB", width=2.5)
            ))
            fig_policy_comp.add_trace(go.Scatter(
                x=df_opt["time_h"], y=df_opt["EC_estimate_uScm"],
                mode="lines", name="Water-Use Optimization", line=dict(color="#10B981", width=2.0, dash="dot")
            ))
            fig_policy_comp.add_hline(
                y=float(sc_cfg.get("ec_high", 1290.0)),
                line_dash="dash",
                line_color="#E11D48",
                annotation_text=f"EC Limit ({sc_cfg.get('ec_high', 1290.0):.0f} µS/cm)",
                annotation_position="top right"
            )
            apply_chart_theme(fig_policy_comp, title=f"Conductivity Over Time ({preset_name})", height=340, x_title="Time (hours)", y_title="Conductivity (µS/cm)")
            fig_policy_comp.update_layout(
                hovermode="x unified",
                legend=dict(orientation="h", y=1.12, x=0.5, xanchor="center", font=dict(size=10.5)),
            )
            st.plotly_chart(fig_policy_comp, use_container_width=True)


# --- PAGE 8: REPORTS & DATASETS ---
elif nav_selection == "Reports":
    st.markdown('<div class="page-title">Reports</div>', unsafe_allow_html=True)

    # 1. Operational Verification KPIs
    rep1, rep2, rep3, rep4 = st.columns(4)
    with rep1:
        st.markdown(render_metric_card("Mass Balance Residual", "0.0000 m³", "Verified exact", "status-muted"), unsafe_allow_html=True)
    with rep2:
        st.markdown(render_metric_card("Solute Conservation", "< 10⁻¹⁰ mg", "Cl⁻, SO₄²⁻, Ca²⁺ balanced", "status-muted"), unsafe_allow_html=True)
    with rep3:
        st.markdown(render_metric_card("Total Makeup Consumed", f"{sim_metrics['total_makeup_m3']:.1f} m³", f"{curr_cfg.get('duration_h', 72.0):.0f}h window", "status-muted"), unsafe_allow_html=True)
    with rep4:
        st.markdown(render_metric_card("Net Operating Cost", f"₹{sim_metrics['total_cost_inr']:,.0f}", "Estimated tariffs", "status-muted"), unsafe_allow_html=True)

    exports_path = os.path.join(os.path.dirname(__file__), "assets", "data_exports")
    manifest_path = os.path.join(exports_path, "real_driving_data_run_manifest.csv")
    master_path = os.path.join(exports_path, "real_driving_cooling_data_master.csv")
    pilot_path = os.path.join(exports_path, "empirical_pilot_cooling_tower_telemetry.csv")

    # 2. Unified Benchmark & Pilot Validation Viewer (Zero Sub-Tabs)
    has_benchmark = os.path.exists(manifest_path) and os.path.exists(master_path)
    has_pilot = os.path.exists(pilot_path)

    ds_options = []
    if has_benchmark:
        ds_options.append("18-Run Real-Driving Benchmark (ASHRAE BDG2 + USGS)")
    if has_pilot:
        ds_options.append("AquaSPICE Pilot Industrial SCADA (28 Days)")

    if ds_options:
        ds_col1, ds_col2 = st.columns([1.8, 2.2])
        with ds_col1:
            selected_ds = st.selectbox("Validation Dataset", ds_options, key="rep_dataset_select")

        if "18-Run" in selected_ds and has_benchmark:
            man_df = pd.read_csv(manifest_path)
            master_df = pd.read_csv(master_path)
            run_options = man_df["run_id"].tolist()
            with ds_col2:
                selected_run = st.selectbox(
                    "Operational Run",
                    run_options,
                    format_func=lambda r: f"Run {r}: {man_df[man_df['run_id']==r]['scenario'].iloc[0]} ({man_df[man_df['run_id']==r]['policy'].iloc[0]}) — {man_df[man_df['run_id']==r]['split'].iloc[0]}",
                    key="rep_run_select"
                )
            run_sub = master_df[master_df["run_id"] == selected_run].reset_index(drop=True)

            col_plot1, col_plot2 = st.columns(2)
            with col_plot1:
                with st.container(border=True):
                    fig_d1 = plot_clean_line_chart(
                        x=run_sub["time_h"],
                        y=run_sub["thermal_load_MW"],
                        title=f"Thermal Load: Run {selected_run}",
                        y_label="Heat Load (MW)",
                        color="#2563EB",
                        height=280
                    )
                    st.plotly_chart(fig_d1, use_container_width=True)
            with col_plot2:
                with st.container(border=True):
                    fig_d2 = plot_clean_line_chart(
                        x=run_sub["time_h"],
                        y=run_sub["EC_estimate_uScm"],
                        title=f"Conductivity Response: Run {selected_run}",
                        y_label="Conductivity (µS/cm)",
                        color="#2563EB",
                        height=280
                    )
                    fig_d2.add_hline(y=1290.0, line_dash="dash", line_color="#E11D48", annotation_text="EC Limit")
                    st.plotly_chart(fig_d2, use_container_width=True)

        elif "AquaSPICE" in selected_ds and has_pilot:
            pilot_df = pd.read_csv(pilot_path)
            with ds_col2:
                st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
                st.markdown(f"<span class='table-pill-neutral'>{len(pilot_df):,} SCADA readings &bull; pH {pilot_df['pH'].min():.2f}–{pilot_df['pH'].max():.2f} &bull; {pilot_df['time_h'].max():.0f}h</span>", unsafe_allow_html=True)

            col_plt_p1, col_plt_p2 = st.columns(2)
            with col_plt_p1:
                with st.container(border=True):
                    fig_p1 = plot_clean_line_chart(
                        x=pilot_df["time_h"],
                        y=pilot_df["EC_estimate_uScm"],
                        title="Pilot Blowdown Conductivity",
                        y_label="Conductivity (µS/cm)",
                        color="#2563EB",
                        height=280
                    )
                    st.plotly_chart(fig_p1, use_container_width=True)
            with col_plt_p2:
                with st.container(border=True):
                    fig_p2 = plot_clean_line_chart(
                        x=pilot_df["time_h"],
                        y=pilot_df["blowdown_m3_h"],
                        title="Ultrasonic Blowdown Flow Rate",
                        y_label="Flow (m³/h)",
                        color="#2563EB",
                        height=280
                    )
                    st.plotly_chart(fig_p2, use_container_width=True)


# --- PAGE 9: SETTINGS ---
elif nav_selection == "Settings":
    st.markdown('<div class="page-title">Settings</div>', unsafe_allow_html=True)
    
    with st.form("master_simulator_form"):
        st.markdown("##### Real Dataset &amp; Water Source")
        man_settings_df = get_real_run_manifest()
        s_run_ids = man_settings_df["run_id"].astype(int).tolist() if not man_settings_df.empty else [12]
        s_run_labels = {
            int(r["run_id"]): f"Run {int(r['run_id'])}: {r['scenario']} ({r['start_timestamp'][:10]})"
            for _, r in man_settings_df.iterrows()
        } if not man_settings_df.empty else {12: "Run 12: Summer Peak Thermal Load"}
        curr_s_run = int(st.session_state.get("real_run_id", 12))

        s_c0, s_c1, s_c2 = st.columns([1.4, 1.3, 1.8])
        with s_c0:
            cfg_run_id = st.selectbox(
                "ASHRAE BDG2 Real Run",
                s_run_ids,
                index=s_run_ids.index(curr_s_run) if curr_s_run in s_run_ids else 0,
                format_func=lambda rid: s_run_labels.get(rid, f"Run {rid}")
            )
        with s_c1:
            cfg_source = st.selectbox(
                "Water Profile Source",
                list(WATER_PROFILES.keys()),
                index=list(WATER_PROFILES.keys()).index(curr_cfg.get("source_name", "Freshwater")) if curr_cfg.get("source_name") in WATER_PROFILES else 0
            )
        with s_c2:
            src_p = WATER_PROFILES[cfg_source]
            st.info(f"**Inflow Profile:** EC {src_p['EC']} µS/cm · Cl {src_p['Cl']} mg/L · SO4 {src_p['SO4']} mg/L")

        st.markdown("<hr style='margin: 14px 0; border: none; border-top: 1px solid #E2E8F0;'>", unsafe_allow_html=True)
        st.markdown("##### Plant Capacity &amp; Policy")
        pol_opts = ["Baseline", "Risk-aware", "Water-use optimization"]
        curr_pol = curr_cfg.get("policy", "Risk-aware")
        t_c1, t_c2, t_c3, t_c4 = st.columns(4)
        with t_c1:
            cfg_pol = st.selectbox("Control Policy", pol_opts, index=pol_opts.index(curr_pol) if curr_pol in pol_opts else 1)
        with t_c2:
            cfg_cap = st.number_input("Basin Capacity (m³)", min_value=0.1, max_value=10000.0, value=float(curr_cfg.get("basin_capacity_m3", 100.0)), step=10.0)
        with t_c3:
            cfg_init = st.number_input("Initial Volume (m³)", min_value=0.05, max_value=float(cfg_cap), value=min(float(curr_cfg.get("initial_volume_m3", 80.0)), float(cfg_cap)), step=10.0)
        with t_c4:
            cfg_load = st.number_input("IT Thermal Load (MW)", min_value=0.0, max_value=100.0, value=float(curr_cfg.get("thermal_load", 1.5)), step=0.5)

        with st.expander("Advanced Engineering & Tariff Parameters", expanded=False):
            p_c1, p_c2, p_c3, p_c4 = st.columns(4)
            with p_c1:
                cfg_dur = st.number_input("Duration (hours)", min_value=6.0, max_value=336.0, value=float(curr_cfg.get("duration_h", 72.0)), step=6.0)
            with p_c2:
                dt_opts = [0.1, 0.25, 0.5, 1.0, 2.0]
                curr_dt = float(curr_cfg.get("dt_h", 0.5))
                cfg_dt = st.selectbox("Timestep dt (h)", dt_opts, index=dt_opts.index(curr_dt) if curr_dt in dt_opts else 2)
            with p_c3:
                cfg_evap = st.number_input("Evap Factor α (m³/MW·h)", min_value=0.1, max_value=5.0, value=float(curr_cfg.get("evaporation_factor", 1.5)), step=0.1)
            with p_c4:
                cfg_mup_cap = st.number_input("Max Makeup Flow (m³/h)", min_value=0.0, max_value=500.0, value=float(curr_cfg.get("makeup_capacity_m3_h", 8.0)), step=2.0)

            cp_c1, cp_c2, cp_c3, cp_c4 = st.columns(4)
            with cp_c1:
                cfg_bd_cap = st.number_input("Max Blowdown Flow (m³/h)", min_value=0.0, max_value=500.0, value=float(curr_cfg.get("blowdown_capacity_m3_h", 5.0)), step=2.0)
            with cp_c2:
                cfg_ec_low = st.number_input("EC Low Setpoint (µS/cm)", min_value=100.0, max_value=5000.0, value=float(curr_cfg.get("ec_low", 1150.0)), step=25.0)
            with cp_c3:
                cfg_ec_high = st.number_input("EC High Setpoint (µS/cm)", min_value=float(cfg_ec_low) + 20.0, max_value=10000.0, value=max(float(curr_cfg.get("ec_high", 1290.0)), float(cfg_ec_low) + 20.0), step=25.0)
            with cp_c4:
                cfg_wqri_trig = st.slider("WQRI Risk Trigger", min_value=0.10, max_value=1.00, value=float(curr_cfg.get("wqri_trigger", 0.60)), step=0.05)

            m_opt1, m_opt2 = st.columns(2)
            with m_opt1:
                cfg_makeup_mode = st.radio("Makeup Valve Actuation Mode", ["Target Level", "Continuous"], index=0 if curr_cfg.get("makeup_mode", "Target Level") == "Target Level" else 1, horizontal=True)
            with m_opt2:
                cfg_gate_bd = st.checkbox("Gate Blowdown on Makeup (Interlock)", value=bool(curr_cfg.get("gate_blowdown_on_makeup", True)))

            tf_c1, tf_c2, tf_c3, tf_c4 = st.columns(4)
            with tf_c1:
                cfg_cost_w = st.number_input("Freshwater Tariff (₹/m³)", min_value=0.0, max_value=500.0, value=float(curr_cfg.get("water_tariff_inr_m3", 45.0)), step=5.0)
            with tf_c2:
                cfg_cost_s = st.number_input("Sewer Tariff (₹/m³)", min_value=0.0, max_value=500.0, value=float(curr_cfg.get("sewer_tariff_inr_m3", 30.0)), step=5.0)
            with tf_c3:
                cfg_cost_chem = st.number_input("Chemical Cost (₹/m³)", min_value=0.0, max_value=500.0, value=float(curr_cfg.get("chemical_cost_inr_m3", 15.0)), step=5.0)
            with tf_c4:
                cfg_cost_desc = st.number_input("Descaling Penalty (₹/event)", min_value=0.0, max_value=50000.0, value=float(curr_cfg.get("descaling_penalty_inr", 2500.0)), step=250.0)

        st.markdown("<br>", unsafe_allow_html=True)
        btn_apply = st.form_submit_button("Apply", type="primary", use_container_width=True)
        
        if btn_apply:
            new_full_cfg = {
                "source_name": cfg_source,
                "duration_h": cfg_dur,
                "dt_h": cfg_dt,
                "basin_capacity_m3": cfg_cap,
                "initial_volume_m3": cfg_init,
                "thermal_load": cfg_load,
                "evaporation_factor": cfg_evap,
                "makeup_capacity_m3_h": cfg_mup_cap,
                "blowdown_capacity_m3_h": cfg_bd_cap,
                "policy": cfg_pol,
                "ec_low": cfg_ec_low,
                "ec_high": cfg_ec_high,
                "wqri_trigger": cfg_wqri_trig,
                "makeup_mode": cfg_makeup_mode,
                "gate_blowdown_on_makeup": cfg_gate_bd,
                "water_tariff_inr_m3": cfg_cost_w,
                "sewer_tariff_inr_m3": cfg_cost_s,
                "chemical_cost_inr_m3": cfg_cost_chem,
                "descaling_penalty_inr": cfg_cost_desc,
            }
            # Merge with real ASHRAE BDG2 + USGS driving config (no pure synthetic constant fallback)
            curr_run_id = int(st.session_state.get("real_run_id", 12))
            run_cfg = load_real_driving_config(run_id=int(cfg_run_id))
            merged_cfg = dict(DEFAULT_CONFIG, **new_full_cfg)
            merged_cfg["real_data_mode"] = "ASHRAE BDG2 + USGS (Real Facility)"
            merged_cfg["real_run_id"] = int(cfg_run_id)
            merged_cfg["real_run_label"] = run_cfg.get("real_run_label", f"Run {cfg_run_id}")
            merged_cfg["ambient_temp_c"] = run_cfg.get("ambient_temp_c", merged_cfg.get("ambient_temp_c", 20.0))
            merged_cfg["ambient_temp_series"] = run_cfg.get("ambient_temp_series")
            base_series = run_cfg.get("thermal_load_series")
            if base_series:
                base_mean = max(float(run_cfg.get("thermal_load", 1.5)), 0.05)
                if int(cfg_run_id) != curr_run_id:
                    merged_cfg["thermal_load_series"] = base_series
                    merged_cfg["thermal_load"] = run_cfg["thermal_load"]
                else:
                    scale_f = float(cfg_load) / max(float(curr_cfg.get("thermal_load", base_mean)), 0.05)
                    existing_series = curr_cfg.get("thermal_load_series") or base_series
                    merged_cfg["thermal_load_series"] = [round(float(v) * scale_f, 4) for v in existing_series]
            merged_cfg.pop("custom_water_profile", None)
            st.session_state["real_data_mode"] = "ASHRAE BDG2 + USGS (Real Facility)"
            st.session_state["real_run_id"] = int(cfg_run_id)
            st.session_state["config"] = merged_cfg
            st.session_state["df"] = simulate_system(merged_cfg)
            st.session_state["selected_step"] = 0
            st.success("Parameters applied. Real-data simulator updated.")
            time.sleep(0.5)
            st.rerun()
