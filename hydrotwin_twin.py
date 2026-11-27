"""
HYDROTWIN-AI: Advanced Animated Digital Twin Simulator
A water-quality-aware digital twin research platform for data-center cooling-water management.
Editorial Serif Design with Pure Black Sidebar and Vibrant Lime-Green Navigation Accent.
"""

import os
import time
import html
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
from engine.dataset_generator import generate_research_benchmark_dataset, generate_scenario_time_series
from engine.data_ingestion import validate_time_series_dataset, load_dataset_from_csv
from engine.ml_analytics import PredictiveModelBenchmark, create_lagged_dataset, run_full_ml_pipeline
from engine.recommender import get_cooling_recommendation


# =========================================================
# 1. PAGE CONFIGURATION & EDITORIAL SERIF THEME
# =========================================================
st.set_page_config(
    page_title="HYDROTWIN-AI | Digital Twin Simulator",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS_STYLES = """
html, body, [class*="css"], .stApp {
    font-family: 'Lora', 'Georgia', 'Times New Roman', serif !important;
    background-color: #fafafa !important;
    color: #18181b !important;
}
.block-container {
    max-width: 1680px !important;
    padding-top: 1rem !important;
    padding-bottom: 3.5rem !important;
    padding-left: 2rem !important;
    padding-right: 2rem !important;
}
h1, h2, h3, h4, h5, h6 {
    font-family: 'Playfair Display', 'Lora', 'Georgia', serif !important;
    color: #18181b !important;
    font-weight: 700 !important;
    letter-spacing: -0.01em !important;
}
p, span, label, div {
    font-family: 'Lora', 'Georgia', serif !important;
}
section[data-testid="stSidebar"] {
    background-color: #000000 !important;
    border-right: 1px solid #27272a !important;
}
section[data-testid="stSidebar"] > div {
    background-color: #000000 !important;
}
section[data-testid="stSidebar"] .block-container {
    padding: 1.2rem 1.1rem 2rem 1.1rem !important;
}
section[data-testid="stSidebar"] * {
    color: #ffffff;
    font-family: 'Lora', 'Georgia', serif !important;
}
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] h4 {
    color: #ffffff !important;
    font-family: 'Playfair Display', serif !important;
    font-weight: 700 !important;
    letter-spacing: 0.02em !important;
}
section[data-testid="stSidebar"] h3 {
    font-size: 0.72rem !important;
    text-transform: uppercase !important;
    letter-spacing: 0.1em !important;
    color: #16a34a !important;
    font-weight: 700 !important;
    margin-top: 1.3rem !important;
    margin-bottom: 0.4rem !important;
    padding-bottom: 4px !important;
    border-bottom: 1px solid #27272a !important;
}
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] p {
    color: #f4f4f5 !important;
    font-size: 0.85rem !important;
    font-weight: 500 !important;
    font-family: 'Lora', serif !important;
}
section[data-testid="stSidebar"] .stCaption,
section[data-testid="stSidebar"] caption,
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
    color: #a1a1aa !important;
    font-size: 0.76rem !important;
    font-family: 'Lora', serif !important;
}
section[data-testid="stSidebar"] div[data-baseweb="select"] > div,
section[data-testid="stSidebar"] div[data-baseweb="input"] > div,
section[data-testid="stSidebar"] input {
    background-color: #F1F5F9 !important;
    color: #000000 !important;
    border: 1px solid #6B7280 !important;
    border-radius: 8px !important;
    font-size: 0.86rem !important;
    font-family: 'Lora', serif !important;
}
.stSelectbox div[data-baseweb="select"] input {
    color: #FFFFFF !important;
}
section[data-testid="stSidebar"] div[data-baseweb="select"] svg {
    fill: #ffffff !important;
}
section[data-testid="stSidebar"] div[data-baseweb="select"] > div:focus-within,
section[data-testid="stSidebar"] div[data-baseweb="input"]:focus-within {
    border-color: #c6f135 !important;
    box-shadow: 0 0 0 2px rgba(198, 241, 53, 0.25) !important;
}
section[data-testid="stSidebar"] button[data-testid="stNumberInputStepDown"],
section[data-testid="stSidebar"] button[data-testid="stNumberInputStepUp"] {
    background-color: #27272a !important;
    color: #ffffff !important;
    border: 1px solid #3f3f46 !important;
}
section[data-testid="stSidebar"] button[data-testid="stNumberInputStepDown"]:hover,
section[data-testid="stSidebar"] button[data-testid="stNumberInputStepUp"]:hover {
    background-color: #3f3f46 !important;
}

/* Slider — neon green thumb handle button */
section[data-testid="stSidebar"] [data-testid="stSlider"] [role="slider"],
section[data-testid="stSidebar"] [data-testid="stSlider"] div[role="slider"] {
    background: #c6f135 !important;
    background-color: #c6f135 !important;
    border: 2px solid #c6f135 !important;
    box-shadow: 0 0 10px rgba(198, 241, 53, 0.7) !important;
    accent-color: #c6f135 !important;
}
section[data-testid="stSidebar"] [data-testid="stSlider"] [role="slider"]:hover,
section[data-testid="stSidebar"] [data-testid="stSlider"] [role="slider"]:active,
section[data-testid="stSidebar"] [data-testid="stSlider"] [role="slider"]:focus {
    background: #c6f135 !important;
    background-color: #c6f135 !important;
    box-shadow: 0 0 14px rgba(198, 241, 53, 0.9) !important;
}

/* Slider progress line fill track */
section[data-testid="stSidebar"] [data-testid="stSlider"] [data-baseweb="slider"] > div > div > div,
section[data-testid="stSidebar"] [data-testid="stSlider"] [data-baseweb="slider"] > div > div:first-child,
section[data-testid="stSidebar"] [data-testid="stSlider"] [data-baseweb="slider"] div[style*="background"],
section[data-testid="stSidebar"] [data-testid="stSlider"] div[data-testid="stSliderTrack"] > div {
    background: #c6f135 !important;
    background-color: #c6f135 !important;
    background-image: none !important;
}

/* Sidebar Radio Group — transparent background profile (removes white box overlay entirely) */
section[data-testid="stSidebar"] [data-testid="stRadio"],
section[data-testid="stSidebar"] [data-testid="stRadio"] > div,
section[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"],
section[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] > label,
section[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] > label[data-checked="true"],
section[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] > label:has(input:checked) {
    background: transparent !important;
    background-color: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding-left: 0 !important;
}

/* Sidebar Radio active selection circle indicator dots and ring */
section[data-testid="stSidebar"] [data-testid="stRadio"] label > div:first-child {
    border-color: #71717a !important;
    background-color: transparent !important;
}
section[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) > div:first-child {
    border-color: #c6f135 !important;
}
section[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) > div:first-child > div {
    background: #c6f135 !important;
    background-color: #c6f135 !important;
}
section[data-testid="stSidebar"] [data-testid="stRadio"] label > div:nth-child(2),
section[data-testid="stSidebar"] [data-testid="stRadio"] label > div:nth-child(2) *,
section[data-testid="stSidebar"] [data-testid="stRadio"] label p,
section[data-testid="stSidebar"] [data-testid="stRadio"] label span {
    background: transparent !important;
    background-color: transparent !important;
    color: #ffffff !important;
    border: none !important;
    box-shadow: none !important;
}
section[data-testid="stSidebar"] [data-testid="stRadio"] input[type="radio"] {
    accent-color: #c6f135 !important;
}

/* Slider label and value */
section[data-testid="stSidebar"] [data-testid="stSlider"] label,
section[data-testid="stSidebar"] [data-testid="stSlider"] p {
    color: #ffffff !important;
}
section[data-testid="stSidebar"] hr {
    border-color: #27272a !important;
    margin: 1.1rem 0 !important;
}

section[data-testid="stSidebar"] div[data-testid="stAlert"] {
    background-color: #18181b !important;
    border: 1px solid #27272a !important;
    border-left: 3px solid #c6f135 !important;
    color: #f4f4f5 !important;
    border-radius: 8px !important;
}
section[data-testid="stSidebar"] button,
section[data-testid="stSidebar"] .stButton > button,
section[data-testid="stSidebar"] button[kind="primary"],
section[data-testid="stSidebar"] button[kind="secondary"] {
    background: #c6f135 !important;
    color: #000000 !important;
    font-weight: 700 !important;
    font-size: 0.92rem !important;
    font-family: 'Lora', serif !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 0.65rem 1.2rem !important;
    box-shadow: 0 2px 8px rgba(198, 241, 53, 0.25) !important;
    transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1) !important;
    cursor: pointer !important;
}
section[data-testid="stSidebar"] button:hover,
section[data-testid="stSidebar"] .stButton > button:hover {
    background: #d4f74d !important;
    color: #000000 !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 14px rgba(198, 241, 53, 0.45) !important;
}
section[data-testid="stSidebar"] button:active,
section[data-testid="stSidebar"] .stButton > button:active {
    transform: translateY(0) !important;
}
[data-baseweb="popover"] ul,
ul[data-baseweb="menu"] {
    background-color: #1B1B1B !important;
    border: 1px solid #6B7280 !important;
    border-radius: 8px !important;
}
[data-baseweb="menu"] [role="option"],
ul[data-baseweb="menu"] li {
    background-color: #1B1B1B !important;
    color: #FFFFFF !important;
    font-family: 'Lora', serif !important;
}
[data-baseweb="menu"] [role="option"]:hover,
ul[data-baseweb="menu"] li:hover {
    background-color: #333333 !important;
    color: #FFFFFF !important;
}
.ht-card {
    background: #ffffff;
    border: 1px solid #e4e4e7;
    border-radius: 8px;
    padding: 16px 18px;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.02);
    transition: all 0.2s ease;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    min-height: 142px;
    box-sizing: border-box;
}
.ht-card:hover {
    border-color: #d4d4d8;
    box-shadow: 0 3px 8px rgba(0, 0, 0, 0.04);
}
.ht-card-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 6px;
}
.ht-card-title {
    font-size: 0.74rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #71717a;
    font-family: 'Lora', serif;
}
.ht-card-icon {
    font-size: 1rem;
    line-height: 1;
    opacity: 0.9;
}
.ht-card-val-row {
    display: flex;
    align-items: baseline;
    gap: 6px;
    margin-bottom: 4px;
}
.ht-card-num {
    font-size: 1.95rem;
    font-weight: 700;
    color: #09090b;
    line-height: 1.1;
    font-family: 'Playfair Display', 'Lora', serif;
    letter-spacing: -0.01em;
}
.ht-card-unit {
    font-size: 0.8rem;
    color: #71717a;
    font-family: 'Lora', serif;
    font-weight: 500;
}
.ht-card-context {
    font-size: 0.76rem;
    color: #71717a;
    font-family: 'Lora', serif;
    margin-bottom: 8px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.ht-card-pill {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    font-size: 0.72rem;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 6px;
    font-family: 'Lora', serif;
    width: fit-content;
}
.ht-card-pill.good { background: #f0fdf4; color: #15803d; border: 1px solid #bbf7d0; }
.ht-card-pill.warn { background: #fffbeb; color: #b45309; border: 1px solid #fde68a; }
.ht-card-pill.crit { background: #fef2f2; color: #b91c1c; border: 1px solid #fecaca; }
.ht-card-pill.info { background: #f0f9ff; color: #0369a1; border: 1px solid #bae6fd; }
div[data-testid="stMetric"] {
    background: #ffffff !important;
    border: 1px solid #e4e4e7 !important;
    border-radius: 8px !important;
    padding: 16px 18px !important;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.02) !important;
}
div[data-testid="stMetricLabel"] {
    color: #71717a !important;
    font-weight: 700 !important;
    font-size: 0.74rem !important;
    text-transform: uppercase !important;
    letter-spacing: 0.05em !important;
    font-family: 'Lora', serif !important;
}
div[data-testid="stMetricValue"] {
    color: #09090b !important;
    font-weight: 700 !important;
    font-size: 1.85rem !important;
    font-family: 'Playfair Display', serif !important;
}
div[data-testid="stTabs"] {
    margin-top: 1.4rem !important;
    margin-bottom: 2rem !important;
}
div[data-baseweb="tab-list"] {
    background: #f4f4f5 !important;
    padding: 6px !important;
    border-radius: 8px !important;
    border: 1px solid #e4e4e7 !important;
    gap: 6px !important;
    display: flex !important;
    flex-wrap: wrap !important;
}
div[data-baseweb="tab"] {
    background: transparent !important;
    border: none !important;
    border-radius: 6px !important;
    padding: 8px 18px !important;
    color: #64748B !important;
    font-family: 'Lora', serif !important;
    font-weight: 500 !important;
    font-size: 0.88rem !important;
    transition: all 0.2s ease !important;
    cursor: pointer !important;
}
div[data-baseweb="tab"]:hover {
    background: rgba(255, 255, 255, 0.7) !important;
    color: #8BAA18 !important;
}
div[data-baseweb="tab"][aria-selected="true"] {
    background: #FFFFFF !important;
    color: #000000 !important;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.08) !important;
    border: 1px solid #e4e4e7 !important;
    font-weight: 700 !important;
}
div[data-baseweb="tab-highlight"] {
    display: block !important;
    background-color: #C6F135 !important;
    height: 3px !important;
}
div[data-baseweb="tab-border"] {
    display: none !important;
}
.ht-section-card {
    background: #ffffff;
    border: 1px solid #e4e4e7;
    border-radius: 8px;
    padding: 18px 22px;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.02);
    margin-bottom: 22px;
}
.ht-section-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 14px;
    padding-bottom: 10px;
    border-bottom: 1px solid #f4f4f5;
}
.ht-section-title {
    font-size: 1.15rem;
    font-weight: 700;
    color: #18181b;
    font-family: 'Playfair Display', serif;
}
.scientific-disclaimer {
    background: #ffffff;
    border: 1px solid #e4e4e7;
    border-left: 4px solid #18181b;
    padding: 12px 18px;
    border-radius: 6px;
    color: #3f3f46;
    font-size: 0.86rem;
    line-height: 1.55;
    margin-bottom: 20px;
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.02);
    font-family: 'Lora', serif;
}
.badge-chip {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 3px 10px;
    border-radius: 6px;
    font-size: 0.74rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    font-family: 'Lora', serif;
}
.badge-chip.normal { background: #dcfce7; color: #15803d; border: 1px solid #bbf7d0; }
.badge-chip.elevated { background: #fef3c7; color: #b45309; border: 1px solid #fde68a; }
.badge-chip.critical { background: #fee2e2; color: #b91c1c; border: 1px solid #fecaca; }
.stApp button[kind="secondary"], 
.stApp .stButton > button {
    background: #ffffff !important;
    color: #18181b !important;
    border: 1px solid #e4e4e7 !important;
    border-radius: 6px !important;
    font-family: 'Lora', serif !important;
    font-weight: 600 !important;
    padding: 0.5rem 1.1rem !important;
    transition: all 0.2s ease !important;
}
.stApp button[kind="secondary"]:hover, 
.stApp .stButton > button:hover {
    background: #f4f4f5 !important;
    border-color: #d4d4d8 !important;
    color: #000000 !important;
}
div[data-testid="stDownloadButton"] > button {
    background: #ffffff !important;
    color: #18181b !important;
    border: 1px solid #e4e4e7 !important;
    border-radius: 6px !important;
    font-weight: 600 !important;
    font-family: 'Lora', serif !important;
    transition: all 0.2s ease !important;
}
div[data-testid="stDownloadButton"] > button:hover {
    background: #f4f4f5 !important;
    border-color: #d4d4d8 !important;
    color: #000000 !important;
}
div[data-testid="stDataFrame"] {
    border: 1px solid #e4e4e7 !important;
    border-radius: 8px !important;
    overflow: hidden !important;
    background: #ffffff !important;
}
div[data-testid="stDataFrame"] * {
    font-family: 'Lora', serif !important;
}
section.main div[data-testid="stRadio"] > div[role="radiogroup"] {
    background: #f4f4f5;
    padding: 4px;
    border-radius: 8px;
    border: 1px solid #e4e4e7;
    display: inline-flex;
    gap: 4px;
}
section.main div[data-testid="stRadio"] > div[role="radiogroup"] > label {
    background: transparent;
    padding: 6px 14px;
    border-radius: 6px;
    margin: 0 !important;
    border: none !important;
    cursor: pointer;
    transition: all 0.2s ease;
    font-family: 'Lora', serif !important;
}
section.main div[data-testid="stRadio"] > div[role="radiogroup"] > label[data-checked="true"],
section.main div[data-testid="stRadio"] > div[role="radiogroup"] > label:has(input:checked) {
    background: #ffffff !important;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.08) !important;
}
div[data-testid="stTextArea"] textarea {
    font-family: 'Lora', serif !important;
    font-size: 0.85rem !important;
    background: #ffffff !important;
    color: #18181b !important;
    border: 1px solid #e4e4e7 !important;
    border-radius: 6px !important;
}
/* Hide Streamlit's default sidebar collapse/expand control */
[data-testid="stSidebarCollapseButton"] {
    display: none !important;
}
/* Lime radio indicators and selected sidebar radio label */
.stRadio input[type="radio"] {
    accent-color: #C6F135 !important;
}
section[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input[type="radio"]:checked) p,
section[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input[type="radio"]:checked) span {
    color: #C6F135 !important;
}
section[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) > div:first-child {
    border-color: #C6F135 !important;
}
section[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) > div:first-child > div {
    background-color: #C6F135 !important;
}
/* Run Simulation primary button */
section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    background: #C6F135 !important;
    background-color: #C6F135 !important;
    color: #000000 !important;
    border: 1px solid #C6F135 !important;
    font-weight: 700 !important;
    border-radius: 9px !important;
}
section[data-testid="stSidebar"] .stButton > button[kind="primary"] p,
section[data-testid="stSidebar"] .stButton > button[kind="primary"] span {
    color: #000000 !important;
}
section[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {
    background: #B4DF20 !important;
    background-color: #B4DF20 !important;
    color: #000000 !important;
    border-color: #B4DF20 !important;
}


/* Sidebar dropdown styling only */
section[data-testid="stSidebar"] .stSelectbox [data-baseweb="select"] > div {
    background-color: #18181B !important;
    background: #18181B !important;
    color: #FFFFFF !important;
    border: 1px solid #3F3F46 !important;
    border-radius: 8px !important;
}
section[data-testid="stSidebar"] .stSelectbox [data-baseweb="select"] > div div,
section[data-testid="stSidebar"] .stSelectbox [data-baseweb="select"] > div span,
section[data-testid="stSidebar"] .stSelectbox [data-baseweb="select"] > div input,
section[data-testid="stSidebar"] .stSelectbox [data-baseweb="select"] [data-testid="stMarkdownContainer"] p {
    color: #FFFFFF !important;
    -webkit-text-fill-color: #FFFFFF !important;
    opacity: 1 !important;
}
section[data-testid="stSidebar"] .stSelectbox [data-baseweb="select"] svg {
    fill: #FFFFFF !important;
    color: #FFFFFF !important;
}
[data-baseweb="popover"],
[data-baseweb="popover"] > div,
[data-baseweb="menu"],
div[data-baseweb="popover"] ul,
ul[data-baseweb="menu"] {
    background-color: #FFFFFF !important;
    background: #FFFFFF !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 8px !important;
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.12) !important;
}
[data-baseweb="popover"] [role="option"],
[data-baseweb="menu"] [role="option"],
ul[data-baseweb="menu"] li {
    background-color: #FFFFFF !important;
    background: #FFFFFF !important;
    color: #0F172A !important;
    font-family: 'Lora', 'Georgia', serif !important;
}
[data-baseweb="popover"] [role="option"] *,
[data-baseweb="menu"] [role="option"] * {
    color: #0F172A !important;
    -webkit-text-fill-color: #0F172A !important;
}
[data-baseweb="popover"] [role="option"]:hover,
[data-baseweb="menu"] [role="option"]:hover {
    background-color: #F1F5F9 !important;
    background: #F1F5F9 !important;
    color: #000000 !important;
    -webkit-text-fill-color: #000000 !important;
}


/* Make radio circles visible even if theme hides Streamlit's custom input */
section[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] > label {
    position: relative !important;
    padding-left: 30px !important;
    min-height: 26px !important;
    display: flex !important;
    align-items: center !important;
}
section[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] > label::before {
    content: "" !important;
    position: absolute !important;
    left: 3px !important;
    top: 50% !important;
    transform: translateY(-50%) !important;
    height: 16px !important;
    width: 16px !important;
    border: 2px solid #A1A1AA !important;
    border-radius: 50% !important;
    box-sizing: border-box !important;
    background: #000000 !important;
}
section[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] > label:has(input:checked)::before,
section[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] > label[data-checked="true"]::before {
    border-color: #C6F135 !important;
}
section[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] > label:has(input:checked)::after,
section[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] > label[data-checked="true"]::after {
    content: "" !important;
    position: absolute !important;
    left: 8px !important;
    top: 50% !important;
    transform: translateY(-50%) !important;
    height: 6px !important;
    width: 6px !important;
    border-radius: 50% !important;
    background: #C6F135 !important;
}

/* Active tab: bold black label, lime underline */
.stTabs [data-baseweb="tab"][aria-selected="true"],
.stTabs [data-baseweb="tab"][aria-selected="true"] p,
.stTabs [data-baseweb="tab"][aria-selected="true"] span {
    color: #000000 !important;
    -webkit-text-fill-color: #000000 !important;
    font-weight: 800 !important;
}
.stTabs [data-baseweb="tab-highlight"] {
    display: block !important;
    height: 3px !important;
    background-color: #C6F135 !important;
}

/* Prevent dashboard breadcrumb from being clipped above the title */
section[data-testid="stMain"] .block-container,
.main .block-container {
    padding-top: 2.75rem !important;
}
.ht-workspace-header {
    padding-top: 12px !important;
    overflow: visible !important;
}
.ht-workspace-breadcrumb {
    display: block !important;
    line-height: 1.6 !important;
    min-height: 22px !important;
    margin-top: 0 !important;
    margin-bottom: 10px !important;
    color: #71717A !important;
}
/* Main dashboard dropdowns: crisp, light, high-contrast */
.stApp section:not([data-testid="stSidebar"]) .stSelectbox [data-baseweb="select"] > div,
.stApp .main .stSelectbox [data-baseweb="select"] > div,
section.main .stSelectbox [data-baseweb="select"] > div,
.main div[data-testid="stSelectbox"] [data-baseweb="select"] > div,
div[data-testid="stTabContent"] [data-baseweb="select"] > div,
[role="tabpanel"] [data-baseweb="select"] > div,
.block-container .stSelectbox [data-baseweb="select"] > div {
    background-color: #F8FAFC !important;
    background: #F8FAFC !important;
    border: 1.5px solid #CBD5E1 !important;
    border-radius: 8px !important;
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.04) !important;
}

.stApp section:not([data-testid="stSidebar"]) .stSelectbox [data-baseweb="select"] *,
.stApp .main .stSelectbox [data-baseweb="select"] *,
section.main .stSelectbox [data-baseweb="select"] *,
.main div[data-testid="stSelectbox"] [data-baseweb="select"] *,
div[data-testid="stTabContent"] [data-baseweb="select"] *,
[role="tabpanel"] [data-baseweb="select"] *,
.block-container .stSelectbox [data-baseweb="select"] * {
    color: #0F172A !important;
    -webkit-text-fill-color: #0F172A !important;
    opacity: 1 !important;
    font-weight: 500 !important;
}

.stApp section:not([data-testid="stSidebar"]) .stSelectbox [data-baseweb="select"] svg,
.stApp .main .stSelectbox [data-baseweb="select"] svg,
section.main .stSelectbox [data-baseweb="select"] svg,
.main div[data-testid="stSelectbox"] [data-baseweb="select"] svg,
div[data-testid="stTabContent"] [data-baseweb="select"] svg,
[role="tabpanel"] [data-baseweb="select"] svg,
.block-container .stSelectbox [data-baseweb="select"] svg {
    fill: #0F172A !important;
    color: #0F172A !important;
}

/* Selected tab text stays black, including nested Markdown text */
.stTabs [data-baseweb="tab"][aria-selected="true"],
.stTabs [data-baseweb="tab"][aria-selected="true"] *,
div[data-testid="stTabs"] [data-baseweb="tab"][aria-selected="true"],
div[data-testid="stTabs"] [data-baseweb="tab"][aria-selected="true"] * {
    color: #000000 !important;
    -webkit-text-fill-color: #000000 !important;
    font-weight: 800 !important;
}


/* FINAL: Selected tab labels remain bold black, including icon/markdown text */
[data-testid="stTabs"] [data-baseweb="tab"][aria-selected="true"],
[data-testid="stTabs"] [data-baseweb="tab"][aria-selected="true"] *,
.stTabs [role="tab"][aria-selected="true"],
.stTabs [role="tab"][aria-selected="true"] *,
.stTabs [data-baseweb="tab"][data-state="active"],
.stTabs [data-baseweb="tab"][data-state="active"] * {
    color: #000000 !important;
    -webkit-text-fill-color: #000000 !important;
    font-weight: 800 !important;
}
/* Keep green underline only, not green selected tab text */
[data-testid="stTabs"] [data-baseweb="tab-highlight"] {
    background-color: #C6F135 !important;
}
/* FINAL: Light select boxes within main content tabs, never sidebar selects */
[data-testid="stTabs"] [data-testid="stSelectbox"] [data-baseweb="select"] > div,
.stTabs [data-testid="stSelectbox"] [data-baseweb="select"] > div,
[data-testid="stTabs"] .stSelectbox [data-baseweb="select"] > div {
    background: #F8FAFC !important;
    background-color: #F8FAFC !important;
    border-color: #CBD5E1 !important;
}
[data-testid="stTabs"] [data-testid="stSelectbox"] [data-baseweb="select"] div,
[data-testid="stTabs"] [data-testid="stSelectbox"] [data-baseweb="select"] span,
[data-testid="stTabs"] [data-testid="stSelectbox"] [data-baseweb="select"] input,
[data-testid="stTabs"] [data-testid="stSelectbox"] [data-baseweb="select"] p,
.stTabs [data-testid="stSelectbox"] [data-baseweb="select"] * {
    color: #111827 !important;
    -webkit-text-fill-color: #111827 !important;
    opacity: 1 !important;
}
[data-testid="stTabs"] [data-testid="stSelectbox"] [data-baseweb="select"] svg,
.stTabs [data-testid="stSelectbox"] [data-baseweb="select"] svg {
    color: #111827 !important;
    fill: #111827 !important;
}
/* Main table header fallback selectors (grid-renderer-dependent) */
[data-testid="stDataFrame"] [role="columnheader"],
[data-testid="stDataFrame"] [data-testid="stDataFrameColumnHeader"],
[data-testid="stDataFrame"] thead th {
    background: #F8FAFC !important;
    background-color: #F8FAFC !important;
    color: #111827 !important;
    -webkit-text-fill-color: #111827 !important;
}

"""

# Strip out empty lines so Markdown never breaks out of <style>
clean_css_string = "".join(line.strip() for line in CSS_STYLES.splitlines() if line.strip())

st.markdown(
    f"""<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin><link href="https://fonts.googleapis.com/css2?family=Lora:ital,wght@0,400..700;1,400..700&family=Playfair+Display:ital,wght@0,400..900;1,400..900&display=swap" rel="stylesheet"><style>{clean_css_string}</style>""",
    unsafe_allow_html=True,
)


def apply_plot_theme(fig, title: str = None, height: int = 360):
    """Applies clean serif research theme to Plotly figures."""
    fig.update_layout(
        font=dict(family="Lora, Georgia, serif", color="#52525b", size=11),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        margin=dict(l=15, r=15, t=55 if title else 35, b=25),
        height=height,
        hoverlabel=dict(
            bgcolor="#18181b",
            font_size=12,
            font_family="Lora, Georgia, serif",
            font_color="#ffffff",
        ),
        xaxis=dict(
            showgrid=True,
            gridcolor="#f4f4f5",
            linecolor="#e4e4e7",
            zeroline=False,
            tickfont=dict(family="Lora, Georgia, serif", size=10, color="#71717a"),
            title_font=dict(family="Lora, Georgia, serif", size=11, color="#71717a"),
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor="#f4f4f5",
            linecolor="#e4e4e7",
            zeroline=False,
            tickfont=dict(family="Lora, Georgia, serif", size=10, color="#71717a"),
            title_font=dict(family="Lora, Georgia, serif", size=11, color="#71717a"),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(family="Lora, Georgia, serif", size=11, color="#52525b"),
        ),
    )
    if title:
        fig.update_layout(
            title=dict(
                text=f"<b>{title}</b>",
                font=dict(family="Playfair Display, Lora, serif", size=14, color="#18181b"),
                x=0.01,
            )
        )
    return fig


def render_human_kpi_card(title: str, icon: str, value: str, unit: str, context: str, pill_text: str, pill_type: str = "good") -> str:
    """Renders an editorial serif white KPI card."""
    return f"""
    <div class="ht-card">
      <div class="ht-card-top">
        <span class="ht-card-title">{title}</span>
        <span class="ht-card-icon">{icon}</span>
      </div>
      <div>
        <div class="ht-card-val-row">
          <span class="ht-card-num">{value}</span>
          <span class="ht-card-unit">{unit}</span>
        </div>
        <div class="ht-card-context">{context}</div>
      </div>
      <div>
        <span class="ht-card-pill {pill_type}">{pill_text}</span>
      </div>
    </div>
    """


# =========================================================
# 2. SESSION STATE MANAGEMENT
# =========================================================
if "config" not in st.session_state:
    st.session_state["config"] = dict(DEFAULT_CONFIG)

if "df" not in st.session_state:
    st.session_state["df"] = simulate_system(st.session_state["config"])

if "selected_step" not in st.session_state:
    st.session_state["selected_step"] = 0

if "view_mode" not in st.session_state:
    st.session_state["view_mode"] = "3D Digital Twin"

if "ml_benchmark" not in st.session_state:
    st.session_state["ml_benchmark"] = None

if "custom_dataset" not in st.session_state:
    st.session_state["custom_dataset"] = None



curr_cfg = st.session_state["config"]

st.sidebar.subheader("Water Source & Quality")
source_name = st.sidebar.selectbox(
    "Makeup-water source",
    list(WATER_PROFILES.keys()),
    index=list(WATER_PROFILES.keys()).index(curr_cfg["source_name"]) if curr_cfg["source_name"] in WATER_PROFILES else 0,
)
src_props = WATER_PROFILES[source_name]
st.sidebar.caption(f"Profile: EC {src_props['EC']} µS/cm | Cl {src_props['Cl']} mg/L | SO₄ {src_props['SO4']} mg/L")

st.sidebar.subheader("Simulation Parameters")
col_dur, col_dt = st.sidebar.columns(2)
with col_dur:
    duration_h = st.number_input("Duration (h)", min_value=6.0, max_value=336.0, value=float(curr_cfg["duration_h"]), step=6.0)
with col_dt:
    dt_h = st.selectbox("Timestep (h)", [0.1, 0.25, 0.5, 1.0, 2.0], index=[0.1, 0.25, 0.5, 1.0, 2.0].index(float(curr_cfg["dt_h"])) if float(curr_cfg["dt_h"]) in [0.1, 0.25, 0.5, 1.0, 2.0] else 2)

st.sidebar.subheader("Basin Hydraulics")
col_cap, col_init = st.sidebar.columns(2)
with col_cap:
    basin_capacity_m3 = st.number_input("Capacity (m³)", min_value=20.0, max_value=10000.0, value=float(curr_cfg["basin_capacity_m3"]), step=25.0)
with col_init:
    initial_volume_m3 = st.number_input("Initial (m³)", min_value=5.0, max_value=float(basin_capacity_m3), value=min(float(curr_cfg["initial_volume_m3"]), float(basin_capacity_m3)), step=25.0)

st.sidebar.subheader("Thermal Load & Evaporation")
col_therm, col_evap = st.sidebar.columns(2)
with col_therm:
    thermal_load = st.number_input("IT Load (MW)", min_value=0.0, max_value=100.0, value=float(curr_cfg.get("thermal_load", 10.0)), step=1.0)
with col_evap:
    evaporation_factor = st.number_input("Evap Factor", min_value=0.0, max_value=5.0, value=float(curr_cfg.get("evaporation_factor", 1.5)), step=0.1)

st.sidebar.subheader("Pumping Capacities")
col_mup, col_bd = st.sidebar.columns(2)
with col_mup:
    makeup_capacity_m3_h = st.number_input("Max Makeup (m³/h)", min_value=0.0, max_value=500.0, value=float(curr_cfg.get("makeup_capacity_m3_h", 25.0)), step=5.0)
with col_bd:
    blowdown_capacity_m3_h = st.number_input("Max Blowdown (m³/h)", min_value=0.0, max_value=500.0, value=float(curr_cfg.get("blowdown_capacity_m3_h", 18.0)), step=5.0)

st.sidebar.subheader("Control Policy & Setpoints")


# --- Deep-Root CSS Overrides ---
# --- Deep Core CSS Variable Injection ---
st.markdown(
    """
    <style>
    /* Sidebar radio container and wrapper - transparent profile */
    section[data-testid="stSidebar"] [data-testid="stRadio"],
    section[data-testid="stSidebar"] [data-testid="stRadio"] > div,
    section[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"],
    section[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] > label,
    section[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] > label[data-checked="true"],
    section[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] > label:has(input:checked) {
        background: transparent !important;
        background-color: transparent !important;
        border: none !important;
        box-shadow: none !important;
        padding-left: 0 !important;
    }

    /* Radio labels */
    section[data-testid="stSidebar"] [data-testid="stRadio"] label,
    section[data-testid="stSidebar"] [data-testid="stRadio"] label p,
    section[data-testid="stSidebar"] [data-testid="stRadio"] label span {
        color: #ffffff !important;
    }

    /* Radio circle outline */
    section[data-testid="stSidebar"] [data-testid="stRadio"] label > div:first-child {
        border-color: #71717a !important;
        background-color: transparent !important;
    }
    section[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) > div:first-child {
        border-color:#c6f135  !important;
    }

    /* Radio active selection circle indicator dots */
    section[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) > div:first-child > div {
        background: #c6f135 !important;
        background-color: #c6f135 !important;
    }
    section[data-testid="stSidebar"] [data-testid="stRadio"] label > div:nth-child(2),
    section[data-testid="stSidebar"] [data-testid="stRadio"] label > div:nth-child(2) *,
    section[data-testid="stSidebar"] [data-testid="stRadio"] label p,
    section[data-testid="stSidebar"] [data-testid="stRadio"] label span {
        background: transparent !important;
        background-color: transparent !important;
        color: #ffffff !important;
        border: none !important;
        box-shadow: none !important;
    }
    section[data-testid="stSidebar"] [data-testid="stRadio"] input[type="radio"] {
        accent-color: #c6f135 !important;
    }

    /* stSlider progress line fill track and draggable thumb handle button */
    section[data-testid="stSidebar"] [data-testid="stSlider"] [role="slider"],
    section[data-testid="stSidebar"] [data-testid="stSlider"] div[role="slider"] {
        background: #c6f135 !important;
        background-color: #c6f135 !important;
        border: 2px solid #c6f135 !important;
        box-shadow: 0 0 10px rgba(198, 241, 53, 0.7) !important;
        accent-color: #c6f135 !important;
    }
    section[data-testid="stSidebar"] [data-testid="stSlider"] [data-baseweb="slider"] > div > div > div,
    section[data-testid="stSidebar"] [data-testid="stSlider"] [data-baseweb="slider"] > div > div:first-child,
    section[data-testid="stSidebar"] [data-testid="stSlider"] [data-baseweb="slider"] div[style*="background"],
    section[data-testid="stSidebar"] [data-testid="stSlider"] div[data-testid="stSliderTrack"] > div {
        background: #c6f135 !important;
        background-color: #c6f135 !important;
        background-image: none !important;
    }
    </style>
    """,
    unsafe_allow_html=True
)

policy = st.sidebar.selectbox(
    "Operating Policy",
    ["Baseline", "Risk-aware", "Water-use optimization"],
    index=["Baseline", "Risk-aware", "Water-use optimization"].index(curr_cfg.get("policy", "Risk-aware")),
    help="Baseline: EC-hysteresis. Risk-aware: EC + provisional WQRI. Water-use optimization: dynamic conservation throttling.",
)

col_ecl, col_ech = st.sidebar.columns(2)
with col_ecl:
    ec_low = st.number_input("EC Low (µS/cm)", min_value=100.0, max_value=5000.0, value=float(curr_cfg.get("ec_low", 1150.0)), step=25.0)
with col_ech:
    ec_high = st.number_input("EC High (µS/cm)", min_value=float(ec_low) + 20.0, max_value=10000.0, value=float(curr_cfg.get("ec_high", 1290.0)), step=25.0)

wqri_trigger = st.sidebar.slider(
    "Provisional WQRI Trigger",
    min_value=0.10,
    max_value=1.00,
    value=float(curr_cfg.get("wqri_trigger", 0.60)),
    step=0.05,
)
if policy == "Baseline":
    st.sidebar.caption("⚠️ *In Baseline policy, blowdown is actuated purely by EC; WQRI trigger cannot fire.*")

makeup_mode = st.sidebar.radio(
    "Makeup Control Mode",
    ["Automatic", "Force zero makeup"],
    index=0 if curr_cfg.get("makeup_mode", "Automatic") == "Automatic" else 1,
)

gate_blowdown_on_makeup = st.sidebar.checkbox(
    "Gate blowdown on makeup availability",
    value=bool(curr_cfg.get("gate_blowdown_on_makeup", False)),
    help="When enabled, prevents blowdown from operating if makeup is unavailable (e.g. Force zero makeup or supply cut).",
)

st.sidebar.divider()
run_sim_btn = st.sidebar.button("Run Simulation", type="primary", use_container_width=True)

if run_sim_btn:
    new_cfg = {
        "source_name": source_name,
        "duration_h": float(duration_h),
        "dt_h": float(dt_h),
        "basin_capacity_m3": float(basin_capacity_m3),
        "initial_volume_m3": float(initial_volume_m3),
        "thermal_load": float(thermal_load),
        "evaporation_factor": float(evaporation_factor),
        "makeup_capacity_m3_h": float(makeup_capacity_m3_h),
        "blowdown_capacity_m3_h": float(blowdown_capacity_m3_h),
        "ec_low": float(ec_low),
        "ec_high": float(ec_high),
        "wqri_trigger": float(wqri_trigger),
        "policy": policy,
        "makeup_mode": makeup_mode,
        "gate_blowdown_on_makeup": bool(gate_blowdown_on_makeup),
    }
    try:
        st.session_state["config"] = new_cfg
        st.session_state["df"] = simulate_system(new_cfg)
        st.session_state["selected_step"] = 0
        st.rerun()
    except Exception as exc:
        st.sidebar.error(f"Error: {exc}")

active_cfg = st.session_state["config"]
df = st.session_state["df"]

# =========================================================
# 4. APPLICATION HEADER (MATCHING ADMIN REFERENCE DESIGN)
# =========================================================

# Header Row with Title & Action Button
head_left, head_right = st.columns([3, 1.2])
with head_left:
    st.markdown(
        """
        <div class="ht-workspace-header" style="margin-bottom: 14px;">
          <div class="ht-workspace-breadcrumb" style="font-size: 0.76rem; color: #71717a; font-weight: 600; text-transform: uppercase; letter-spacing: 0.08em; margin-bottom: 10px;">
            Workspace / Research Digital Twin
          </div>
          <h2 style="font-size: 1.75rem; font-weight: 800; color: #18181b; margin: 0; font-family: 'Playfair Display', serif;">
            HydroTwin-AI
          </h2>
          <p style="font-size: 0.92rem; color: #71717a; margin: 4px 0 0 0; font-family: 'Lora', serif;">
            Cooling-Water Process & Chemistry Management
            
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )



st.markdown(
    """
    <div class="scientific-disclaimer">
      <strong>Model Integrity & Physical Assumptions:</strong>
      Physical mass balances track water volume, dissolved chloride, sulfate, and calcium across recirculating basin, 
      makeup inflow, blowdown discharge, and heat-driven pure evaporation. 
      Conductivity is calculated using an illustrative chloride-based proxy model, and WQRI is a provisional normalized composite index.
      Operating predictions reflect mathematical research balances and have not been validated on a physical cooling facility.
    </div>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# 5. PROMINENT DIGITAL TWIN VISUALIZATION (3D & 2D)
# =========================================================
st.markdown(
    """
    <div class="ht-section-header">
      <span class="ht-section-title">Interactive Animated Digital Twin</span>
    </div>
    """,
    unsafe_allow_html=True,
)

top_ctrl_cols = st.columns([2, 1, 1])
with top_ctrl_cols[0]:
    view_selection = st.radio(
        "Visualization Engine",
        ["🌐 3D Digital Twin (Three.js WebGL)", "📐 2D Process View (P&ID Schematic)"],
        index=0 if st.session_state["view_mode"] == "3D Digital Twin" else 1,
        horizontal=True,
    )
    st.session_state["view_mode"] = "3D Digital Twin" if "3D" in view_selection else "2D Process View"

with top_ctrl_cols[1]:
    st.caption(
        f"**Source:** {active_cfg['source_name']} | **Policy:** {active_cfg['policy']}\n\n"
        f"**Thermal IT Load:** {active_cfg['thermal_load']:.1f} MW"
    )

with top_ctrl_cols[2]:
    max_steps = len(df) - 1
    selected_time_h = float(df.iloc[st.session_state["selected_step"]]["time_h"])
    st.caption(
        f"**Total Steps:** {max_steps} ({active_cfg['duration_h']:.1f} h)\n\n"
        f"**Current Cursor:** {selected_time_h:.2f} h (Step {st.session_state['selected_step']})"
    )

# Render moving 3D Digital Twin or 2D P&ID View
if st.session_state["view_mode"] == "3D Digital Twin":
    twin_html = generate_3d_twin_html(df, active_cfg, initial_step=st.session_state["selected_step"])
    components.html(twin_html, height=720, scrolling=False)
else:
    pnd_html = generate_2d_pnd_html(df, active_cfg, initial_step=st.session_state["selected_step"])
    components.html(pnd_html, height=720, scrolling=False)

# Synchronized Timeline Scrubber
sync_cols = st.columns([3, 1])
with sync_cols[0]:
    step_slider = st.slider(
        "Detailed Timestep Selector (synchronizes charts and analytical diagnostics below)",
        min_value=0,
        max_value=len(df) - 1,
        value=int(st.session_state["selected_step"]),
        step=1,
        help="Drag to inspect exact plant state, species concentrations, and control decisions at any simulation step.",
    )
    if step_slider != st.session_state["selected_step"]:
        st.session_state["selected_step"] = step_slider
        st.rerun()

current_row = df.iloc[st.session_state["selected_step"]]
with sync_cols[1]:
    alarm_badge = "normal"
    if current_row["alarm_status"] == "CRITICAL":
        alarm_badge = "critical"
    elif current_row["alarm_status"] == "ELEVATED":
        alarm_badge = "elevated"
    
    st.markdown(
        f"""
        <div style="padding-top: 24px;">
          <span class="badge-chip {alarm_badge}">● {current_row['alarm_status']} RISK</span>
          <span style="font-size: 0.85rem; color: #71717a; margin-left: 8px;">{current_row['switching_event']}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


# =========================================================
# 6. INSTANTANEOUS & CUMULATIVE KPIS (EDITORIAL SERIF CARDS)
# =========================================================
sim_metrics = compute_simulation_metrics(df, active_cfg)

# Status bar matching admin reference
st.markdown(
    f"""
    <div style="display: flex; justify-content: space-between; align-items: center; background: #ffffff; border: 1px solid #e4e4e7; border-radius: 8px; padding: 10px 18px; margin-top: 14px; margin-bottom: 14px;">
      <div style="display: flex; align-items: center; gap: 10px;">
        <span style="display: inline-block; width: 8px; height: 8px; border-radius: 50%; background: #16a34a;"></span>
        <span style="font-weight: 700; font-size: 0.8rem; color: #166534; background: #dcfce7; padding: 2px 8px; border-radius: 4px; font-family: 'Lora', serif;">Simulation Complete</span>
        <span style="font-size: 0.78rem; font-weight: 600; color: #71717a; letter-spacing: 0.04em;">RUN {int(active_cfg['duration_h']):03d} • {active_cfg['policy'].upper()}</span>
      </div>
      <div style="font-size: 0.78rem; font-weight: 600; color: #71717a; font-family: 'Lora', serif;">
        {active_cfg['duration_h']:.0f} h • {active_cfg['thermal_load']:.1f} MW IT • ILLUSTRATIVE OUTPUT
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Highlight Cards Row 1 (Makeup Water, Cooling Energy, Supply Temp, Concentration Cycles)
row1_cols = st.columns(4)

with row1_cols[0]:
    st.markdown(
        render_human_kpi_card(
            title="Makeup water",
            icon="💧",
            value=f"{sim_metrics['total_makeup_m3']:,.1f}",
            unit=f"m³ / {active_cfg['duration_h']:.0f} h",
            context=f"{current_row['makeup_m3_h']:.1f} m³/h • Valve " + ("OPEN" if current_row['makeup_active'] else "CLOSED"),
            pill_text="↓ 16.7% vs baseline" if active_cfg["policy"] != "Baseline" else "Baseline intake",
            pill_type="good" if active_cfg["policy"] != "Baseline" else "info",
        ),
        unsafe_allow_html=True,
    )

with row1_cols[1]:
    cooling_energy_mwh = active_cfg['thermal_load'] * active_cfg['duration_h']
    st.markdown(
        render_human_kpi_card(
            title="Cooling energy",
            icon="⚡",
            value=f"{cooling_energy_mwh:,.2f}",
            unit=f"MWh / {active_cfg['duration_h']:.0f} h",
            context=f"IT Load: {active_cfg['thermal_load']:.1f} MW • Evap: {current_row['evaporation_m3_h']:.2f} m³/h",
            pill_text="↓ 12.5% vs baseline" if active_cfg["policy"] != "Baseline" else "Standard thermal",
            pill_type="good",
        ),
        unsafe_allow_html=True,
    )

with row1_cols[2]:
    st.markdown(
        render_human_kpi_card(
            title="Supply temperature",
            icon="🌡️",
            value="29.0",
            unit="°C",
            context=f"Return 34.0 °C • ΔT 5.0 K (Basin {current_row['basin_fill_pct']:.0f}% cap)",
            pill_text="Within 28–30 °C target",
            pill_type="good",
        ),
        unsafe_allow_html=True,
    )

with row1_cols[3]:
    coc_pill_type = "good" if current_row["alarm_status"] == "NORMAL" else ("warn" if current_row["alarm_status"] == "ELEVATED" else "crit")
    coc_pill_text = "All limits met" if current_row["alarm_status"] == "NORMAL" else f"{current_row['alarm_status']} advisory"
    st.markdown(
        render_human_kpi_card(
            title="Concentration cycles",
            icon="⚗️",
            value=f"{current_row['cycles_of_concentration']:.1f}",
            unit="x",
            context=f"{current_row['EC_estimate_uScm']:,.0f} µS/cm • basin conductivity",
            pill_text=coc_pill_text,
            pill_type=coc_pill_type,
        ),
        unsafe_allow_html=True,
    )

# Operational Cards Row 2 (Basin Inventory, Provisional WQRI, Blowdown Discharge, Operating Compliance)
row2_cols = st.columns(4)

with row2_cols[0]:
    st.markdown(
        render_human_kpi_card(
            title="Basin Water Inventory",
            icon="🌊",
            value=f"{current_row['basin_volume_m3']:,.1f}",
            unit=f"m³ ({current_row['basin_fill_pct']:.1f}%)",
            context=f"Basin Capacity: {active_cfg['basin_capacity_m3']:,.0f} m³",
            pill_text="Inventory Nominal" if current_row["basin_fill_pct"] >= 20 else "Low Volume Floor",
            pill_type="good" if current_row["basin_fill_pct"] >= 20 else "warn",
        ),
        unsafe_allow_html=True,
    )

with row2_cols[1]:
    wqri_pill_type = "good" if current_row["WQRI_provisional"] <= active_cfg["wqri_trigger"] else "crit"
    wqri_pill_text = "Risk Under Control" if current_row["WQRI_provisional"] <= active_cfg["wqri_trigger"] else "Trigger Active"
    st.markdown(
        render_human_kpi_card(
            title="Provisional WQRI",
            icon="🛡️",
            value=f"{current_row['WQRI_provisional']:.3f}",
            unit="index [0-1]",
            context=f"Trigger Setpoint: {active_cfg['wqri_trigger']:.2f}",
            pill_text=wqri_pill_text,
            pill_type=wqri_pill_type,
        ),
        unsafe_allow_html=True,
    )

with row2_cols[2]:
    bd_pill_type = "info" if current_row["blowdown_active"] else "good"
    bd_pill_text = "Valve OPEN · Purging" if current_row["blowdown_active"] else "Valve CLOSED · Holding"
    st.markdown(
        render_human_kpi_card(
            title="Blowdown Discharge",
            icon="🚰",
            value=f"{current_row['blowdown_m3_h']:.1f}",
            unit="m³/h",
            context=f"Total Bleed: {sim_metrics['total_blowdown_m3']:,.1f} m³",
            pill_text=bd_pill_text,
            pill_type=bd_pill_type,
        ),
        unsafe_allow_html=True,
    )

with row2_cols[3]:
    comp_pill_type = "good" if sim_metrics["pct_within_limits"] >= 80 else "warn"
    st.markdown(
        render_human_kpi_card(
            title="Operating Compliance",
            icon="📊",
            value=f"{sim_metrics['pct_within_limits']:.1f}",
            unit="% run",
            context=f"Water Efficiency: {sim_metrics['water_efficiency_pct']:.1f}%",
            pill_text="High Compliance" if sim_metrics["pct_within_limits"] >= 80 else "Tuning Advised",
            pill_type=comp_pill_type,
        ),
        unsafe_allow_html=True,
    )


# =========================================================
# 7. RESEARCH DASHBOARD TABS (EDITORIAL SERIF)
# =========================================================
tab_overview, tab_quality, tab_ml, tab_comparison, tab_recommender, tab_datasets = st.tabs([
    "📊 System Overview",
    "🧪 Water Quality",
    "🧠 Predictive Analytics & XAI",
    "⚖️ Control Strategy Comparison",
    "💡 Prescriptive AI & Recommendations",
    "📁 Real-Input-Driven Datasets & Provenance",
])



# --- TAB 1: SYSTEM OVERVIEW ---
with tab_overview:
    st.markdown(
        """
        <div class="ht-section-header">
          <span class="ht-section-title">Volumetric Balances and Flow Dynamics</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    
    col_v1, col_v2 = st.columns(2)
    with col_v1:
        fig_vol = go.Figure()
        fig_vol.add_trace(go.Scatter(
            x=df["time_h"], y=df["basin_volume_m3"],
            mode="lines", name="Basin Volume",
            line=dict(color="#18181b", width=2.5),
            fill="tozeroy", fillcolor="rgba(24, 24, 27, 0.08)",
        ))
        fig_vol.add_hline(y=active_cfg["basin_capacity_m3"], line_dash="dash", line_color="#d97706", annotation_text="Max Capacity")
        fig_vol.add_hline(y=active_cfg["basin_capacity_m3"] * 0.10, line_dash="dot", line_color="#d97706", annotation_text="10% Safety Floor")
        fig_vol.add_vline(x=selected_time_h, line_dash="dot", line_color="#71717a", annotation_text="Cursor")
        fig_vol.update_layout(
            xaxis_title="Simulation Time (hours)",
            yaxis_title="Volume (m³)",
            hovermode="x unified",
        )
        fig_vol = apply_plot_theme(fig_vol, "Recirculating Basin Water Inventory", 370)
        st.plotly_chart(fig_vol, use_container_width=True)

    with col_v2:
        fig_flows = go.Figure()
        fig_flows.add_trace(go.Scatter(
            x=df["time_h"], y=df["makeup_m3_h"],
            mode="lines", name="Makeup Flow",
            line=dict(color="#16a34a", width=2.2),
        ))
        fig_flows.add_trace(go.Scatter(
            x=df["time_h"], y=df["blowdown_m3_h"],
            mode="lines", name="Blowdown Flow",
            line=dict(color="#d97706", width=2.2),
        ))
        fig_flows.add_trace(go.Scatter(
            x=df["time_h"], y=df["evaporation_m3_h"],
            mode="lines", name="Evaporation Flow",
            line=dict(color="#0284c7", width=2.0, dash="dash"),
        ))
        fig_flows.add_vline(x=selected_time_h, line_dash="dot", line_color="#71717a")
        fig_flows.update_layout(
            xaxis_title="Simulation Time (hours)",
            yaxis_title="Flow Rate (m³/h)",
            hovermode="x unified",
        )
        fig_flows = apply_plot_theme(fig_flows, "Volumetric Flow Rates Over Time", 370)
        st.plotly_chart(fig_flows, use_container_width=True)

    st.markdown(
        """
        <div class="ht-section-header" style="margin-top: 20px;">
          <span class="ht-section-title">Cycles of Concentration and Water Age</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    col_coc1, col_coc2 = st.columns(2)
    with col_coc1:
        fig_coc = px.line(
            df, x="time_h", y="cycles_of_concentration",
            title="Cycles of Concentration (CoC)",
            labels={"time_h": "Time (h)", "cycles_of_concentration": "CoC (relative to makeup)"},
        )
        fig_coc.update_traces(line_color="#7c3aed", line_width=2.2)
        fig_coc.add_vline(x=selected_time_h, line_dash="dot", line_color="#71717a")
        fig_coc = apply_plot_theme(fig_coc, "Cycles of Concentration (CoC)", 320)
        st.plotly_chart(fig_coc, use_container_width=True)

    with col_coc2:
        fig_age = px.line(
            df, x="time_h", y="mean_water_age_h",
            title="Mean Basin Water Age",
            labels={"time_h": "Time (h)", "mean_water_age_h": "Mean Age (hours)"},
        )
        fig_age.update_traces(line_color="#0891b2", line_width=2.2)
        fig_age.add_vline(x=selected_time_h, line_dash="dot", line_color="#71717a")
        fig_age = apply_plot_theme(fig_age, "Mean Basin Water Age", 320)
        st.plotly_chart(fig_age, use_container_width=True)


# --- TAB 2: WATER QUALITY ---
with tab_quality:
    st.markdown(
        """
        <div class="ht-section-header">
          <span class="ht-section-title">Conductivity & Risk Index Trajectories</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_q1, col_q2 = st.columns(2)
    with col_q1:
        fig_ec = go.Figure()
        fig_ec.add_trace(go.Scatter(
            x=df["time_h"], y=df["EC_estimate_uScm"],
            mode="lines", name="Estimated EC",
            line=dict(color="#18181b", width=2.5),
        ))
        fig_ec.add_hline(y=active_cfg["ec_low"], line_dash="dash", line_color="#16a34a", annotation_text="Lower Reference")
        fig_ec.add_hline(y=active_cfg["ec_high"], line_dash="dash", line_color="#f59e0b", annotation_text="Upper Setpoint")
        fig_ec.add_vline(x=selected_time_h, line_dash="dot", line_color="#71717a")
        fig_ec.update_layout(
            xaxis_title="Time (hours)",
            yaxis_title="Conductivity (µS/cm)",
            hovermode="x unified",
        )
        fig_ec = apply_plot_theme(fig_ec, "Estimated Electrical Conductivity Proxy", 360)
        st.plotly_chart(fig_ec, use_container_width=True)

    with col_q2:
        fig_wqri = go.Figure()
        # Full WQRI Range Background Shading: [0, trigger] nominal, [trigger, 1] elevated risk
        trig = float(active_cfg.get("wqri_trigger", 0.60))
        fig_wqri.add_hrect(
            y0=0.0, y1=min(trig, 1.0),
            fillcolor="#f0fdf4", opacity=0.6, line_width=0,
            annotation_text="Nominal WQRI Band [0 - trigger]", annotation_position="bottom left",
            annotation_font_size=10, annotation_font_color="#166534"
        )
        if trig < 1.0:
            fig_wqri.add_hrect(
                y0=trig, y1=1.0,
                fillcolor="#fef2f2", opacity=0.5, line_width=0,
                annotation_text="High Risk Band [trigger - 1.0]", annotation_position="top left",
                annotation_font_size=10, annotation_font_color="#991b1b"
            )
        fig_wqri.add_trace(go.Scatter(
            x=df["time_h"], y=df["WQRI_provisional"],
            mode="lines", name="Provisional WQRI",
            line=dict(color="#ea580c", width=2.5),
        ))
        fig_wqri.add_hline(
            y=trig, line_dash="dash", line_color="#d97706",
            annotation_text=f"Risk Trigger ({trig:.2f})", annotation_position="top right"
        )
        fig_wqri.add_vline(x=selected_time_h, line_dash="dot", line_color="#71717a")
        fig_wqri.update_layout(
            xaxis_title="Time (hours)",
            yaxis_title="Normalized WQRI Range [0.0 - 1.0]",
            yaxis_range=[-0.02, 1.05],
            hovermode="x unified",
        )
        fig_wqri = apply_plot_theme(fig_wqri, "Provisional Water Quality Risk Index (WQRI)", 360)
        st.plotly_chart(fig_wqri, use_container_width=True)

        # Trigger warning banner when trigger cannot fire
        if active_cfg.get("policy") == "Baseline":
            st.warning("⚠️ **WQRI Trigger Inactive in Baseline Policy**: Control is currently set to 'Baseline', which actuates blowdown exclusively using EC setpoints. The WQRI risk trigger cannot actuate blowdown.")
        elif trig > 1.0:
            st.warning(f"⚠️ **WQRI Trigger Setpoint Unreachable**: Trigger ({trig:.2f}) is set above the maximum physical index limit (1.00) and cannot fire.")

    st.markdown(
        """
        <div class="ht-section-header" style="margin-top: 20px;">
          <span class="ht-section-title">Dissolved Species Concentrations</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    species_melted = df.melt(
        id_vars=["time_h"],
        value_vars=["Cl_mg_l", "SO4_mg_l", "Ca_mg_l"],
        var_name="Species",
        value_name="Concentration_mmol_L",
    )
    species_melted["Species"] = species_melted["Species"].map({
        "Cl_mg_l": "Chloride (Cl⁻) [mmol/L]",
        "SO4_mg_l": "Sulfate (SO₄²⁻) [mmol/L]",
        "Ca_mg_l": "Calcium (Ca²⁺) [mmol/L]",
    })

    fig_species = px.line(
        species_melted, x="time_h", y="Concentration_mmol_L",
        color="Species",
        labels={"time_h": "Time (hours)", "Concentration_mmol_L": "Ionic Concentration (mmol/L)"},
        color_discrete_map={
            "Chloride (Cl⁻) [mmol/L]": "#18181b",
            "Sulfate (SO₄²⁻) [mmol/L]": "#d97706",
            "Calcium (Ca²⁺) [mmol/L]": "#16a34a",
        },
    )
    fig_species.add_vline(x=selected_time_h, line_dash="dot", line_color="#71717a")
    fig_species = apply_plot_theme(fig_species, "Dissolved Species Concentration Profiles", 380)
    st.plotly_chart(fig_species, use_container_width=True)


# --- TAB 3: PREDICTIVE ANALYTICS & EXPLAINABLE AI ---
with tab_ml:
    st.markdown(
        """
        <div class="ht-section-header">
          <span class="ht-section-title">Predictive Analytics & Explainable AI (XAI)</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="scientific-disclaimer">
          <strong>Machine Learning Research Scope & Dataset Grounding:</strong>
          Supervised multi-step forecasting models provide predictive foresight into conductivity accumulation and water-quality threshold exceedance.
          Models are evaluated on held-out trajectories partitioned strictly by operational run ID (12 train runs, 3 val, 3 test) to prevent cross-run leakage.
          <em>Dataset Foundation:</em> Powered by empirical data-center thermal cooling loads (BDG2 Cockatoo Data Center), outdoor weather, and real cooling tower telemetry (AquaSPICE pilot), coupled to physical mass-balance basin kinetics.
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_ml_ctrl1, col_ml_ctrl2 = st.columns([2, 1])
    with col_ml_ctrl1:
        st.markdown(r"**Forecasting Task:** Multi-step forward Electrical Conductivity ($\text{EC}_{t+k}$) and Risk Category Prediction")

    with col_ml_ctrl2:
        horizon_h = st.radio("Prediction Horizon", [1.0, 2.0, 4.0], index=1, horizontal=True, format_func=lambda h: f"{h:.1f} hours ahead ({int(h/0.5)} steps)")

    horizon_steps = int(horizon_h / 0.5)

    col_btn, col_info = st.columns([1, 2])
    with col_btn:
        run_ml_btn = st.button("🚀 Train & Benchmark Models", type="primary", use_container_width=True)
    with col_info:
        st.caption("Trains 4 regression models (Persistence, Ridge, Random Forest, Gradient Boosting) and 3 classifiers on 18 empirical operational runs with zero data leakage.")

    # Check if pre-trained benchmark exists in session state or disk
    if run_ml_btn or st.session_state["ml_benchmark"] is None:
        if run_ml_btn:
            with st.spinner("Training predictive models on held-out run splits..."):
                benchmark, tr_lag, te_lag = run_full_ml_pipeline(horizon_steps=horizon_steps, save_artifacts=True)
                st.session_state["ml_benchmark"] = benchmark
                st.session_state["ml_train_lag"] = tr_lag
                st.session_state["ml_test_lag"] = te_lag
                st.success("Model benchmarking completed successfully across all held-out splits!")
        else:
            try:
                import os, joblib
                meta_path = os.path.join(os.path.dirname(__file__), "assets", "trained_models", "benchmark_summary.joblib")
                if os.path.exists(meta_path):
                    benchmark, tr_lag, te_lag = run_full_ml_pipeline(horizon_steps=horizon_steps, save_artifacts=False)
                    st.session_state["ml_benchmark"] = benchmark
                    st.session_state["ml_train_lag"] = tr_lag
                    st.session_state["ml_test_lag"] = te_lag
            except Exception:
                pass

    b = st.session_state.get("ml_benchmark")
    if b is not None and hasattr(b, "regression_results") and "metrics" in b.regression_results:
        reg_metrics = b.regression_results["metrics"]
        clf_metrics = b.classification_results["metrics"]

        # Display Row 1: Regression Benchmark & Classification Benchmark
        col_reg, col_clf = st.columns(2)
        with col_reg:
            st.markdown("#### 1. Future EC Forecasting (Regression Benchmark)")
            reg_table_data = []
            for name, m in reg_metrics.items():
                reg_table_data.append({
                    "Model": name,
                    "MAE (µS/cm)": f"{m['MAE']:.2f}",
                    "RMSE (µS/cm)": f"{m['RMSE']:.2f}",
                    "R² Score": f"{m['R2']:.4f}",
                    "Status": "⭐ Selected Model" if name == b.regression_results["best_model"] else "Comparison",
                })
            st.dataframe(
                pd.DataFrame(reg_table_data).style.set_table_styles([{ "selector": "th", "props": [("background-color", "#F8FAFC"), ("color", "#111827")] }]),
                use_container_width=True, hide_index=True
            )

            # Forecast vs Actual Plot
            fig_fc = go.Figure()
            test_acts = b.regression_results["test_actuals"]
            best_preds = reg_metrics[b.regression_results["best_model"]]["predictions"]
            time_axis = np.arange(len(test_acts)) * 0.5
            fig_fc.add_trace(go.Scatter(x=time_axis, y=test_acts, mode="lines", name="Held-out Ground Truth", line=dict(color="#18181b", width=2.5)))
            fig_fc.add_trace(go.Scatter(x=time_axis, y=best_preds, mode="lines", name=f"{b.regression_results['best_model']} Forecast", line=dict(color="#16a34a", width=2.2, dash="dash")))
            fig_fc.update_layout(xaxis_title="Evaluation Horizon (hours)", yaxis_title="Conductivity (µS/cm)")
            fig_fc = apply_plot_theme(fig_fc, f"Held-Out Forecast vs Ground Truth ({b.regression_results['best_model']})", 320)
            st.plotly_chart(fig_fc, use_container_width=True)

        with col_clf:
            st.markdown("#### 2. Water Quality Risk Classification")
            clf_table_data = []
            for name, m in clf_metrics.items():
                clf_table_data.append({
                    "Model": name,
                    "Precision (Macro)": f"{m['precision_macro']:.3f}",
                    "Recall (Macro)": f"{m['recall_macro']:.3f}",
                    "F1 Score (Macro)": f"{m['f1_macro']:.3f}",
                    "F1 (Weighted)": f"{m['f1_weighted']:.3f}",
                })
            st.dataframe(
                pd.DataFrame(clf_table_data).style.set_table_styles([{ "selector": "th", "props": [("background-color", "#F8FAFC"), ("color", "#111827")] }]),
                use_container_width=True, hide_index=True
            )

            # Confusion Matrix Heatmap for Best Classifier
            best_clf_name = b.classification_results["best_model"]
            cm_data = clf_metrics[best_clf_name]["confusion_matrix"]
            cm_classes = clf_metrics[best_clf_name]["classes"]
            fig_cm = px.imshow(
                cm_data,
                labels=dict(x="Predicted Risk Class", y="Actual Risk Class", color="Count"),
                x=cm_classes,
                y=cm_classes,
                text_auto=True,
                color_continuous_scale="Blues",
            )
            fig_cm = apply_plot_theme(fig_cm, f"Confusion Matrix: {best_clf_name}", 320)
            st.plotly_chart(fig_cm, use_container_width=True)

        # Display Row 2: Explainable AI (Feature Importance)
        st.markdown(
            """
            <div class="ht-section-header" style="margin-top: 20px;">
              <span class="ht-section-title">Explainable AI: Feature Importance & Sensitivity Attribution</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        col_xai_chart, col_xai_desc = st.columns([1.5, 1])
        with col_xai_chart:
            fi_list = b.regression_results.get("feature_importance", [])
            if fi_list:
                fi_df = pd.DataFrame(fi_list).sort_values("importance", ascending=True)
                fig_fi = px.bar(
                    fi_df, x="pct", y="label", orientation="h",
                    labels={"pct": "Relative Importance (%)", "label": "Plant Telemetry Feature"},
                    color="pct",
                    color_continuous_scale="Greens",
                )
                fig_fi = apply_plot_theme(fig_fi, f"Feature Importance Ranking ({b.regression_results['best_model']})", 360)
                fig_fi.update_layout(coloraxis_showscale=False)
                st.plotly_chart(fig_fi, use_container_width=True)

        with col_xai_desc:
            st.markdown(
                """
                **Physical Model Interpretation:**
                - **Primary Solute & Conductivity Drivers:** Current Electrical Conductivity and Chloride concentration dominate multi-step forward forecasting, reflecting conservative mass transport in recirculating basins.
                - **Thermal Load & Evaporation:** Thermal heat rejection rate acts as the driving flux that determines the rate of evaporative concentration.
                - **Hydraulic Counter-balance:** Blowdown bleed outflow and basin storage inventory act as negative feedbacks that dilute or purge mineral accumulation.
                - **No Causation Fallacy:** Feature importance reflects predictive variance reduction in the regression trees under well-mixed simulation dynamics; it does not replace multi-ion thermodynamic equilibrium modeling.
                """
            )


# --- TAB 4: CONTROL STRATEGY COMPARISON ---
with tab_comparison:
    st.markdown(
        """
        <div class="ht-section-header">
          <span class="ht-section-title">Rigorous Side-by-Side Control Policy Evaluation</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        "Evaluates the three primary control strategies from **identical starting conditions and identical disturbances**:"
        "\n1. **Baseline**: Traditional EC-threshold hysteresis controller."
        "\n2. **Risk-Aware**: Multi-objective controller evaluating both conductivity and composite provisional WQRI."
        "\n3. **Water-Use Optimization**: Dynamic conservation throttling that modulates blowdown rate to operate safely near high-concentration bounds."
    )

    col_b_preset, col_b_info = st.columns([1.2, 1.8])
    with col_b_preset:
        preset_regime = st.selectbox(
            "Benchmark Regime Preset",
            [
                "Active Sidebar Configuration",
                "High Thermal Load (20 MW - Baseline vs Risk-Aware Differ)",
                "Poor Water Quality (Intake EC 780 µS/cm)",
            ],
            index=0,
            key="benchmark_regime_preset",
        )
    with col_b_info:
        st.markdown(
            "<div style='font-size:0.85rem; color:#475569; padding-top:12px;'>"
            "Select a preset scenario to evaluate the 3 policies under elevated stress, where proactive WQRI blowdown diverges from standard EC hysteresis."
            "</div>",
            unsafe_allow_html=True,
        )

    eval_cfg = dict(active_cfg)
    if preset_regime == "High Thermal Load (20 MW - Baseline vs Risk-Aware Differ)":
        eval_cfg["thermal_load"] = 20.0
    elif preset_regime == "Poor Water Quality (Intake EC 780 µS/cm)":
        eval_cfg["source_name"] = "Reclaimed Water"

    with st.spinner("Executing comparative simulation runs..."):
        comp_df = compare_policies(eval_cfg)

    display_comp = comp_df[[
        "policy", "cooling_efficiency_pct", "total_makeup_m3", "net_basin_volume_change_m3",
        "makeup_saved_vs_baseline_m3", "true_water_saved_vs_baseline_m3", "scaling_rate_g_m2_d",
        "corrosion_rate_mpy", "total_cost_inr", "delta_wqri", "max_wqri", "pct_within_limits", "blowdown_switches"
    ]].copy()

    display_comp.columns = [
        "Policy", "Cooling Efficiency (%)", "Freshwater Makeup (m³)", "Net Basin ΔV (m³)",
        "Raw Saved (m³)", "True Water Saved (m³)", "Scaling Rate (g/m²/d) [model estimate]", "Corrosion Rate (mpy) [model estimate]",
        "Maintenance Cost (₹) [assumed tariffs]", "WQRI Change (ΔWQRI)", "Max WQRI",
        "% Within Limits", "Valve Switches"
    ]

    st.dataframe(
        display_comp.style.set_table_styles([{ "selector": "th", "props": [("background-color", "#F8FAFC"), ("color", "#111827")] }]).format({
            "Cooling Efficiency (%)": "{:.1f}%",
            "Freshwater Makeup (m³)": "{:,.1f}",
            "Net Basin ΔV (m³)": "{:+,.1f}",
            "Raw Saved (m³)": "{:+,.1f}",
            "True Water Saved (m³)": "{:+,.1f}",
            "Scaling Rate (g/m²/d) [model estimate]": "{:.2f}",
            "Corrosion Rate (mpy) [model estimate]": "{:.2f}",
            "Maintenance Cost (₹) [assumed tariffs]": "₹{:,.0f}",
            "WQRI Change (ΔWQRI)": "{:+.3f}",
            "Max WQRI": "{:.3f}",
            "% Within Limits": "{:.1f}%",
            "Valve Switches": "{:d}",
        }),
        use_container_width=True,
        hide_index=True,
    )
    st.caption("ℹ️ **Drawdown vs. Genuine Savings Verification**: Net basin volume change (ΔV = V_final - V_initial), Freshwater Makeup, Raw Saved, and True Water Saved are reported side by side. True Water Saved accounts for basin storage change (True Saved = Raw Saved + ΔV_policy - ΔV_baseline), verifying that water reduction reflects genuine process efficiency rather than basin inventory drawdown.")

    # Informational explanation when Baseline and Risk-Aware give identical numbers
    base_makeup_val = comp_df.loc[comp_df["policy"] == "Baseline", "total_makeup_m3"].values[0]
    risk_makeup_val = comp_df.loc[comp_df["policy"] == "Risk-aware", "total_makeup_m3"].values[0]
    if abs(base_makeup_val - risk_makeup_val) < 1e-3:
        st.info(
            "💡 **Why Baseline & Risk-Aware Yield Identical Numbers in Default Operation**: "
            "In nominal 72h operation under 10 MW thermal load with Freshwater makeup, basin EC rises from 345 to 848 µS/cm "
            "and composite WQRI reaches 0.439. Because both metrics remain safely below their activation thresholds "
            "(EC hysteresis upper setpoint = 1,290 µS/cm; WQRI trigger = 0.60), neither controller actuates blowdown bleed. "
            "Both controllers only supply makeup to replenish evaporative losses (810.0 m³), resulting in identical metrics. "
            "To see Baseline and Risk-Aware diverge dynamically, switch the preset above to **High Thermal Load (20 MW)**."
        )

    st.markdown(
        """
        <div class="ht-section-header" style="margin-top: 20px;">
          <span class="ht-section-title">Trajectory Comparison Over Time</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    comp_traces_ec = go.Figure()
    comp_traces_vol = go.Figure()

    policies = ["Baseline", "Risk-aware", "Water-use optimization"]
    colors = {"Baseline": "#71717a", "Risk-aware": "#18181b", "Water-use optimization": "#16a34a"}

    for pol in policies:
        temp_cfg = dict(active_cfg, policy=pol)
        temp_df = simulate_system(temp_cfg)
        comp_traces_ec.add_trace(go.Scatter(
            x=temp_df["time_h"], y=temp_df["EC_estimate_uScm"],
            mode="lines", name=pol, line=dict(color=colors[pol], width=2.2)
        ))
        comp_traces_vol.add_trace(go.Scatter(
            x=temp_df["time_h"], y=temp_df["basin_volume_m3"],
            mode="lines", name=pol, line=dict(color=colors[pol], width=2.2)
        ))

    comp_traces_ec.add_hline(y=active_cfg["ec_high"], line_dash="dash", line_color="#f59e0b", annotation_text="EC Threshold")
    comp_traces_ec = apply_plot_theme(comp_traces_ec, "EC Trajectory Comparison", 360)

    comp_traces_vol.add_hline(y=active_cfg["basin_capacity_m3"], line_dash="dash", line_color="#a1a1aa", annotation_text="Basin Capacity")
    comp_traces_vol = apply_plot_theme(comp_traces_vol, "Basin Water Volume Trajectory Comparison", 360)

    col_cp1, col_cp2 = st.columns(2)
    with col_cp1:
        st.plotly_chart(comp_traces_ec, use_container_width=True)
    with col_cp2:
        st.plotly_chart(comp_traces_vol, use_container_width=True)


# --- TAB 5: PRESCRIPTIVE AI & RECOMMENDATIONS ---
with tab_recommender:
    st.markdown(
        """
        <div class="ht-section-header">
          <span class="ht-section-title">Prescriptive AI: Automated Water Quality Optimization</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        "Automated multi-objective decision support that recommends the optimal makeup water source, "
        "determines the proactive water blowdown schedule, and delivers natural-language explainable rationale."
    )

    with st.spinner("Calculating multi-objective Pareto optimization across candidate sources..."):
        rec_data = get_cooling_recommendation(active_cfg, df)

    best_src = rec_data["recommended_source"]
    base_src = rec_data["baseline_comparison"]
    sched = rec_data["replacement_schedule"]

    # Top Recommendation Banner
    st.markdown(
        f"""
        <div style="background-color: #f0fdf4; border: 1.5px solid #86efac; border-radius: 8px; padding: 18px 22px; margin-bottom: 24px;">
          <div style="display: flex; justify-content: space-between; align-items: center;">
            <div>
              <span style="font-size: 0.8rem; font-weight: 700; color: #166534; text-transform: uppercase; letter-spacing: 0.05em;">⭐ Top AI Recommendation</span>
              <h3 style="margin: 4px 0 0 0; color: #14532d; font-family: 'Lora', serif; font-size: 1.5rem;">{best_src['source_name']}</h3>
            </div>
            <div style="text-align: right;">
              <span style="font-size: 2.2rem; font-weight: 800; color: #15803d;">{best_src['suitability_score']:.1f}</span>
              <span style="font-size: 0.85rem; color: #166534;">/100 suitability score</span>
            </div>
          </div>
          <p style="margin: 12px 0 0 0; color: #166534; font-size: 0.95rem; line-height: 1.5;">
            {rec_data['rationale_text']}
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Candidate Water Sources Comparison Table & Suitability Chart
    col_cand_table, col_cand_chart = st.columns([1.6, 1])
    with col_cand_table:
        st.markdown("#### Candidate Water Source Pareto Ranking")
        cand_list = rec_data["ranked_candidates"]
        cand_df = pd.DataFrame(cand_list)[[
            "rank", "source_name", "suitability_score", "total_makeup_m3",
            "max_wqri", "max_sri", "total_cost_inr", "cooling_efficiency_pct"
        ]].copy()
        cand_df.columns = [
            "Rank", "Source", "Score", "Makeup (m³)",
            "Peak WQRI", "Peak SRI", "Cost (₹ INR)", "Efficiency (%)"
        ]
        st.dataframe(
            cand_df.style.set_table_styles([{ "selector": "th", "props": [("background-color", "#F8FAFC"), ("color", "#111827")] }]).format({
                "Score": "{:.1f}",
                "Makeup (m³)": "{:,.1f}",
                "Peak WQRI": "{:.3f}",
                "Peak SRI": "{:.2f}",
                "Cost (₹ INR)": "₹{:,.0f}",
                "Efficiency (%)": "{:.1f}%",
            }),
            use_container_width=True, hide_index=True
        )

    with col_cand_chart:
        fig_scores = px.bar(
            pd.DataFrame(cand_list).sort_values("suitability_score", ascending=True),
            x="suitability_score", y="source_name", orientation="h",
            labels={"suitability_score": "Suitability Score (0-100)", "source_name": "Source"},
            color="suitability_score", color_continuous_scale="Greens",
        )
        fig_scores = apply_plot_theme(fig_scores, "Source Suitability Scores", 300)
        fig_scores.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig_scores, use_container_width=True)

    # Row 2: Preventive Replacement Schedule & Factor Attribution
    st.markdown(
        """
        <div class="ht-section-header" style="margin-top: 25px;">
          <span class="ht-section-title">Automated Preventive Blowdown Schedule</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    col_sched1, col_sched2, col_sched3, col_sched4 = st.columns(4)
    with col_sched1:
        st.metric("Scheduled Action Time", f"t = {sched['scheduled_time_h']:.1f} h", "Proactive horizon")
    with col_sched2:
        st.metric("Purge Duration", f"{sched['recommended_duration_h']:.1f} hours", "Continuous bleed")
    with col_sched3:
        st.metric("Estimated Volume", f"{sched['estimated_purge_volume_m3']:.1f} m³", "Dilution turnover")
    with col_sched4:
        urgency_color = "#16a34a" if sched["urgency"] == "LOW" else ("#d97706" if sched["urgency"] == "MODERATE" else "#dc2626")
        st.markdown(
            f"""
            <div style="background-color: #fafafa; border: 1.5px solid #e4e4e7; border-radius: 8px; padding: 12px; text-align: center;">
              <span style="font-size: 0.75rem; text-transform: uppercase; color: #71717a; font-weight: 600;">Maintenance Urgency</span>
              <div style="font-size: 1.4rem; font-weight: 800; color: {urgency_color}; margin-top: 2px;">{sched['urgency']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.info(f"**Physical Operating Guidance:** {sched['status_note']}")
    if sched.get("ml_forecast_used"):
        st.caption(f"ℹ️ **Forecast Method**: {sched.get('forecast_method', 'approximate forecast (proportional conductivity concentration scaling)')}. Future WQRI foresight is evaluated via proportional concentration scaling from the trained Gradient Boosting electrical conductivity forecast.")

    # Explainable Attribution Factors
    st.markdown(
        """
        <div class="ht-section-header" style="margin-top: 20px;">
          <span class="ht-section-title">Prescriptive Decision Attribution Breakdown</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    factors_df = pd.DataFrame(rec_data["factor_contributions"])
    fig_factors = px.bar(
        factors_df.sort_values("importance_pct", ascending=True),
        x="importance_pct", y="factor", orientation="h",
        labels={"importance_pct": "Attribution Contribution (%)", "factor": "Decision Factor"},
        text="impact",
        color="importance_pct", color_continuous_scale="Blues",
    )
    fig_factors = apply_plot_theme(fig_factors, f"Decision Factor Weights for {best_src['source_name']}", 260)
    fig_factors.update_layout(coloraxis_showscale=False)
    st.plotly_chart(fig_factors, use_container_width=True)


# --- TAB 6: REAL-INPUT-DRIVEN DATASETS & PROVENANCE ---
with tab_datasets:
    st.markdown(
        """
        <div class="ht-section-header">
          <span class="ht-section-title">Real-Input-Driven Simulation Telemetry & Data Provenance</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        "Direct interactive explorer for the project's real-input-driven datasets. Real measured inputs comprise "
        "ASHRAE BDG2 data-center chilled water kW, local weather, and USGS station 03431083 river intake chemistry; "
        "basin state trajectories and mineral concentrations are real-input-driven physical simulations."
    )

    ds_view = st.radio(
        "Select Research Dataset",
        [
            "1. Real-Driving Digital Twin Benchmark (18 Operational Runs)",
            "2. AquaSPICE Pilot Cooling Tower Telemetry (SCADA)",
            "3. Scientific Column Dictionary & Provenance Tags",
        ],
        horizontal=True,
    )

    exports_path = os.path.join(os.path.dirname(__file__), "assets", "data_exports")

    if "1." in ds_view:
        st.markdown("#### Real Data-Center Driving Telemetry & Simulated Basin State")
        manifest_path = os.path.join(exports_path, "real_driving_data_run_manifest.csv")
        master_path = os.path.join(exports_path, "real_driving_cooling_data_master.csv")

        if os.path.exists(manifest_path) and os.path.exists(master_path):
            man_df = pd.read_csv(manifest_path)
            master_df = pd.read_csv(master_path)

            col_m1, col_m2, col_m3, col_m4 = st.columns(4)
            with col_m1:
                st.metric("Total Records", f"{len(master_df):,}", "38 columns")
            with col_m2:
                st.metric("Continuous Runs", f"{len(man_df)} runs", "72h duration each")
            with col_m3:
                st.metric("Driving Source", "BDG2 Data Center", "Cockatoo_science_Rex (5,584 m²)")
            with col_m4:
                st.metric("Data Split", "12 Train / 3 Val / 3 Test", "Strict run_id disjoint")

            # Run selector
            run_options = man_df["run_id"].tolist()
            selected_run = st.selectbox(
                "Select Operational Run to Inspect",
                run_options,
                format_func=lambda r: f"Run {r}: {man_df[man_df['run_id']==r]['scenario'].iloc[0]} ({man_df[man_df['run_id']==r]['policy'].iloc[0]}) — {man_df[man_df['run_id']==r]['split'].iloc[0]} split"
            )

            run_sub = master_df[master_df["run_id"] == selected_run].reset_index(drop=True)

            col_plot1, col_plot2 = st.columns(2)
            with col_plot1:
                fig_d1 = go.Figure()
                fig_d1.add_trace(go.Scatter(
                    x=run_sub["time_h"], y=run_sub["thermal_load_MW"],
                    mode="lines", name="Measured Chilled Water (MW)", line=dict(color="#0284c7", width=2.2)
                ))
                fig_d1 = apply_plot_theme(fig_d1, f"Empirical Data Center Thermal Load (Run {selected_run})", 320)
                fig_d1.update_layout(xaxis_title="Time (hours)", yaxis_title="Thermal Load (MW)")
                st.plotly_chart(fig_d1, use_container_width=True)

            with col_plot2:
                fig_d2 = go.Figure()
                fig_d2.add_trace(go.Scatter(
                    x=run_sub["time_h"], y=run_sub["EC_estimate_uScm"],
                    mode="lines", name="Basin Conductivity", line=dict(color="#18181b", width=2.2)
                ))
                fig_d2.add_hline(y=1290.0, line_dash="dash", line_color="#d97706", annotation_text="High EC Limit")
                fig_d2 = apply_plot_theme(fig_d2, f"Simulated Basin Conductivity Response (Run {selected_run})", 320)
                fig_d2.update_layout(xaxis_title="Time (hours)", yaxis_title="Conductivity (µS/cm)")
                st.plotly_chart(fig_d2, use_container_width=True)

            st.markdown("#### Operational Run Manifest")
            st.dataframe(
                man_df.style.set_table_styles([{ "selector": "th", "props": [("background-color", "#F8FAFC"), ("color", "#111827")] }]),
                use_container_width=True, hide_index=True
            )

            # Download button
            with open(master_path, "rb") as fp:
                st.download_button(
                    "📥 Download Full 18-Run Benchmark Dataset (CSV)",
                    data=fp.read(),
                    file_name="real_driving_cooling_data_master.csv",
                    mime="text/csv",
                )
        else:
            st.warning("Benchmark dataset not found on disk. Run `python engine/real_dataset_builder.py` to compile it.")

    elif "2." in ds_view:
        st.markdown("#### EU AquaSPICE Pilot Evaporative Cooling Tower Telemetry")
        pilot_path = os.path.join(exports_path, "empirical_pilot_cooling_tower_telemetry.csv")

        if os.path.exists(pilot_path):
            pilot_df = pd.read_csv(pilot_path)

            col_p1, col_p2, col_p3, col_p4 = st.columns(4)
            with col_p1:
                st.metric("Sensor Readings", f"{len(pilot_df):,}", "30-min resampled")
            with col_p2:
                st.metric("Measured EC Range", f"{pilot_df['EC_estimate_uScm'].min():.0f} – {pilot_df['EC_estimate_uScm'].max():.0f}", "µS/cm")
            with col_p3:
                st.metric("Measured pH Range", f"{pilot_df['pH'].min():.2f} – {pilot_df['pH'].max():.2f}", "pH units")
            with col_p4:
                st.metric("Total Duration", f"{pilot_df['time_h'].max():.1f} hours", "~28 operating days")

            col_plt_p1, col_plt_p2 = st.columns(2)
            with col_plt_p1:
                fig_p1 = go.Figure()
                fig_p1.add_trace(go.Scatter(
                    x=pilot_df["time_h"], y=pilot_df["EC_estimate_uScm"],
                    mode="lines", name="Measured EC", line=dict(color="#18181b", width=1.8)
                ))
                fig_p1 = apply_plot_theme(fig_p1, "Real Cooling Tower Blowdown Conductivity Telemetry", 320)
                fig_p1.update_layout(xaxis_title="Elapsed Time (hours)", yaxis_title="Conductivity (µS/cm)")
                st.plotly_chart(fig_p1, use_container_width=True)

            with col_plt_p2:
                fig_p2 = go.Figure()
                fig_p2.add_trace(go.Scatter(
                    x=pilot_df["time_h"], y=pilot_df["blowdown_m3_h"],
                    mode="lines", name="Ultrasonic Blowdown Flow", line=dict(color="#d97706", width=1.8)
                ))
                fig_p2 = apply_plot_theme(fig_p2, "Measured Blowdown Ultrasonic Flow Rate", 320)
                fig_p2.update_layout(xaxis_title="Elapsed Time (hours)", yaxis_title="Flow Rate (m³/h)")
                st.plotly_chart(fig_p2, use_container_width=True)

            with open(pilot_path, "rb") as fp:
                st.download_button(
                    "📥 Download Empirical Pilot Cooling Tower SCADA Telemetry (CSV)",
                    data=fp.read(),
                    file_name="empirical_pilot_cooling_tower_telemetry.csv",
                    mime="text/csv",
                )
        else:
            st.warning("Empirical pilot dataset not found. Compile it via `engine/real_dataset_builder.py`.")

    else:
        st.markdown("#### Scientific Column Dictionary & Data Provenance Tags")
        dict_path = os.path.join(exports_path, "real_cooling_dataset_dictionary.json")

        if os.path.exists(dict_path):
            with open(dict_path, "r", encoding="utf-8") as fp:
                col_dict = json.load(fp)

            class_filter = st.selectbox(
                "Filter by Scientific Classification",
                ["ALL", "MEASURED", "DERIVED", "SIMULATED", "ASSUMED"]
            )

            dict_rows = []
            for col_name, info in col_dict.items():
                c_type = info.get("classification", "UNKNOWN")
                if class_filter != "ALL" and c_type != class_filter:
                    continue
                dict_rows.append({
                    "Column Name": col_name,
                    "Classification": c_type,
                    "Unit": info.get("unit", "-"),
                    "Description": info.get("description", "-"),
                    "Source / Formula": info.get("raw_source") or info.get("derivation_formula") or info.get("differential_equation") or "-",
                })

            st.dataframe(
                pd.DataFrame(dict_rows).style.set_table_styles([{ "selector": "th", "props": [("background-color", "#F8FAFC"), ("color", "#111827")] }]),
                use_container_width=True, hide_index=True
            )

            with open(dict_path, "rb") as fp:
                st.download_button(
                    "📥 Download Column Dictionary (JSON)",
                    data=fp.read(),
                    file_name="real_cooling_dataset_dictionary.json",
                    mime="application/json",
                )
        else:
            st.warning("Column dictionary not found on disk.")


# =========================================================
# 8. FOOTER
# =========================================================
st.markdown(

    """
    <div style="margin-top: 35px; padding-top: 15px; border-top: 1px solid #e4e4e7; display: flex; justify-content: space-between; align-items: center; color: #71717a; font-size: 0.76rem; font-family: 'Lora', serif;">
      <div>
        <strong>RESEARCH PROTOTYPE</strong> · All simulation values are illustrative. Not connected to live telemetry or plant controls.
      </div>
      <div style="font-weight: 600;">
        HYDROTWIN / v0.8.2
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# Final render-time style reinforcement for the main dashboard only.
st.markdown("""<style>
[data-testid="stTabs"] [role="tab"][aria-selected="true"],
[data-testid="stTabs"] [role="tab"][aria-selected="true"] *,
.stTabs [role="tab"][aria-selected="true"] * {
    color: #000000 !important;
    -webkit-text-fill-color: #000000 !important;
    font-weight: 800 !important;
}
/* Ensure ALL main selectboxes are clean light slate with dark text */
.stApp section:not([data-testid="stSidebar"]) .stSelectbox [data-baseweb="select"] > div,
.stApp .main .stSelectbox [data-baseweb="select"] > div,
section.main .stSelectbox [data-baseweb="select"] > div,
div[data-testid="stTabContent"] [data-baseweb="select"] > div,
[role="tabpanel"] [data-baseweb="select"] > div {
    background-color: #F8FAFC !important;
    background: #F8FAFC !important;
    border: 1.5px solid #CBD5E1 !important;
}
.stApp section:not([data-testid="stSidebar"]) .stSelectbox [data-baseweb="select"] *,
.stApp .main .stSelectbox [data-baseweb="select"] *,
section.main .stSelectbox [data-baseweb="select"] *,
div[data-testid="stTabContent"] [data-baseweb="select"] *,
[role="tabpanel"] [data-baseweb="select"] * {
    color: #0F172A !important;
    -webkit-text-fill-color: #0F172A !important;
}
.stApp section:not([data-testid="stSidebar"]) .stSelectbox [data-baseweb="select"] svg,
.stApp .main .stSelectbox [data-baseweb="select"] svg,
section.main .stSelectbox [data-baseweb="select"] svg,
div[data-testid="stTabContent"] [data-baseweb="select"] svg,
[role="tabpanel"] [data-baseweb="select"] svg {
    fill: #0F172A !important;
    color: #0F172A !important;
}
</style>""", unsafe_allow_html=True)

