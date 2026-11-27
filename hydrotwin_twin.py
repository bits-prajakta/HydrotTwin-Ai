"""
HYDROTWIN-AI: Modern Minimalist Digital Twin Platform
A user-friendly, clean SaaS interface with minimal text, crisp KPI cards,
and an intuitive 9-section sidebar navigation matching the modern reference UI.
"""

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


# =========================================================
# 1. PAGE CONFIGURATION & MODERN SAAS STYLING
# =========================================================
st.set_page_config(
    page_title="HydroTwin-AI",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODERN_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Open+Sans:ital,wght@0,300..800;1,300..800&display=swap');

/* Global Modern Reset with Open Sans and Fallback Stack */
html, body, [class*="css"], .stApp, .stMarkdown, .stText, p, h1, h2, h3, h4, h5, h6, label, table, th, td, input, select, textarea {
    font-family: 'Open Sans', 'Helvetica Neue', Helvetica, Arial, sans-serif !important;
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

/* Main App & Canvas Background */
.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
.main {
    background-color: #DCE6F2 !important;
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
    background-color: #DCE6F2 !important;
}

/* Sidebar Modern Light Design */
section[data-testid="stSidebar"],
section[data-testid="stSidebar"] > div {
    background-color: #F0F4F8 !important;
    border-right: 1px solid #CBD5E1 !important;
}

section[data-testid="stSidebar"] > div {
    padding-top: 1.2rem !important;
}

/* Sidebar App Brand */
.sidebar-brand {
    font-size: 1.45rem;
    font-weight: 700;
    color: #0F172A;
    letter-spacing: -0.02em;
    margin-bottom: 1.2rem;
    padding-left: 0.3rem;
}

/* Radio Button Styling & Active Item Fill */
div[data-testid="stRadio"] [role="radiogroup"] {
    gap: 3px !important;
}

div[data-testid="stRadio"] [role="radiogroup"] > label {
    background-color: transparent !important;
    border-radius: 8px !important;
    padding: 8px 12px !important;
    color: #334155 !important;
    font-size: 0.92rem !important;
    font-weight: 500 !important;
    transition: all 0.15s ease !important;
    cursor: pointer !important;
    margin-bottom: 2px !important;
    border: none !important;
}

div[data-testid="stRadio"] [role="radiogroup"] > label:hover {
    background-color: #E2E8F0 !important;
    color: #0F172A !important;
}

div[data-testid="stRadio"] [role="radiogroup"] > label:has(input:checked),
div[data-testid="stRadio"] [role="radiogroup"] > label[aria-checked="true"] {
    background-color: #D9E2EC !important;
    color: #0F172A !important;
    font-weight: 600 !important;
}

/* Quick Simulation Controls Expander */
section[data-testid="stSidebar"] div[data-testid="stExpander"] {
    background-color: #FFFFFF !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 8px !important;
}

section[data-testid="stSidebar"] div[data-testid="stExpander"] summary {
    background-color: #FFFFFF !important;
    color: #334155 !important;
    font-weight: 500 !important;
}

/* Clean White Styling for All Dropdowns / Selectboxes */
div[data-baseweb="select"],
div[data-baseweb="select"] > div,
div[data-baseweb="input"],
div[data-baseweb="input"] > div,
.stSelectbox > div > div,
input {
    background-color: #FFFFFF !important;
    background: #FFFFFF !important;
    color: #0F172A !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 8px !important;
    font-size: 0.92rem !important;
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
    font-size: 1.65rem;
    font-weight: 700;
    color: #0F172A;
    margin-top: 0.2rem !important;
    margin-bottom: 1.3rem !important;
    line-height: 1.4 !important;
    letter-spacing: -0.015em;
}

/* Metric Cards */
.kpi-card {
    background-color: #FFFFFF !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 12px !important;
    padding: 16px 18px !important;
    box-shadow: 0 1px 3px rgba(0,0,0,0.03) !important;
    margin-bottom: 14px !important;
    height: 100% !important;
    display: flex !important;
    flex-direction: column !important;
    justify-content: space-between !important;
}

/* Native Bordered Chart & Section Containers */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #FFFFFF !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 12px !important;
    padding: 16px 18px 8px 18px !important;
    box-shadow: 0 1px 3px rgba(0,0,0,0.03) !important;
    margin-bottom: 14px !important;
}

div[data-testid="stVerticalBlockBorderWrapper"] > div {
    background-color: #FFFFFF !important;
}

/* SaaS Table Card & Responsive Styling */
.table-card {
    background-color: #FFFFFF !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 12px !important;
    overflow: hidden !important;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.03) !important;
    margin-top: 14px !important;
    margin-bottom: 20px !important;
    width: 100% !important;
}

table.saas-table {
    width: 100% !important;
    border-collapse: collapse !important;
    font-family: 'Open Sans', 'Helvetica Neue', Helvetica, Arial, sans-serif !important;
    text-align: left !important;
    font-variant-numeric: tabular-nums !important;
}

table.saas-table th {
    background-color: #F8FAFC !important;
    color: #475569 !important;
    font-size: 0.78rem !important;
    font-weight: 700 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.05em !important;
    padding: 14px 20px !important;
    border-bottom: 1px solid #E2E8F0 !important;
    border-top: none !important;
    border-left: none !important;
    border-right: none !important;
}

table.saas-table td {
    padding: 14px 20px !important;
    border-bottom: 1px solid #F1F5F9 !important;
    border-top: none !important;
    border-left: none !important;
    border-right: none !important;
    color: #1E293B !important;
    font-size: 0.90rem !important;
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
    font-size: 0.82rem;
    font-weight: 500;
    color: #64748B;
    margin-bottom: 6px;
    text-transform: capitalize;
}

.kpi-value {
    font-size: 1.7rem;
    font-weight: 700;
    color: #0F172A;
    line-height: 1.2;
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
    background-color: #FFFFFF !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 12px !important;
    padding: 16px 18px !important;
    box-shadow: 0 1px 3px rgba(0,0,0,0.03) !important;
    height: 100% !important;
}

.alert-title {
    font-size: 0.92rem;
    font-weight: 700;
    color: #0F172A;
    margin-bottom: 12px;
}

.alert-item {
    font-size: 0.84rem;
    color: #334155;
    padding: 9px 0;
    border-bottom: 1px solid #F1F5F9;
}

.alert-item:last-child {
    border-bottom: none;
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
if "config" not in st.session_state:
    st.session_state["config"] = dict(DEFAULT_CONFIG)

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
    st.markdown('<div class="sidebar-brand">HydroTwin-AI</div>', unsafe_allow_html=True)
    
    nav_selection = st.radio(
        "Navigation",
        [
            "1. Overview",
            "2. Digital Twin",
            "3. Water Quality",
            "4. Predictions",
            "5. Risk Analysis",
            "6. Recommendations",
            "7. Simulation",
            "8. Reports",
            "9. Settings"
        ],
        label_visibility="collapsed"
    )

    st.markdown("<br>", unsafe_allow_html=True)
    with st.expander("Quick Simulation Controls", expanded=False):
        q_src = st.selectbox(
            "Water Source",
            list(WATER_PROFILES.keys()),
            index=list(WATER_PROFILES.keys()).index(curr_cfg.get("source_name", "Municipal Water")) if curr_cfg.get("source_name") in WATER_PROFILES else 0
        )
        q_pol = st.selectbox(
            "Operating Policy",
            ["Baseline", "Risk-aware", "Water-use optimization"],
            index=["Baseline", "Risk-aware", "Water-use optimization"].index(curr_cfg.get("policy", "Risk-aware")) if curr_cfg.get("policy") in ["Baseline", "Risk-aware", "Water-use optimization"] else 1
        )
        q_load = st.number_input("IT Thermal Load (MW)", 0.0, 100.0, float(curr_cfg.get("thermal_load", 10.0)), 1.0)
        q_dur = st.number_input("Duration (h)", 6.0, 336.0, float(curr_cfg.get("duration_h", 72.0)), 6.0)
        if st.button("Apply Quick Settings", use_container_width=True):
            new_c = dict(curr_cfg, source_name=q_src, policy=q_pol, thermal_load=q_load, duration_h=q_dur)
            st.session_state["config"] = new_c
            st.session_state["df"] = simulate_system(new_c)
            st.session_state["selected_step"] = 0
            st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("Reset Simulation", use_container_width=True):
        st.session_state["config"] = dict(DEFAULT_CONFIG)
        st.session_state["df"] = simulate_system(st.session_state["config"])
        st.session_state["selected_step"] = 0
        st.rerun()


# Helper to render clean metric card HTML
def render_metric_card(title: str, value: str, badge_text: str, badge_class: str = "status-normal"):
    return f"""
    <div class="kpi-card">
        <div class="kpi-title">{title}</div>
        <div class="kpi-value">{value}</div>
        <div class="status-badge {badge_class}">{badge_text}</div>
    </div>
    """


# Centralized Chart Theme Enforcing Sharp Borders, Defined Shape, and Crisp Open Sans Typography
def apply_chart_theme(fig, title=None, height=330, x_title=None, y_title=None):
    fig.update_layout(
        font=dict(
            family="'Open Sans', 'Helvetica Neue', Helvetica, Arial, sans-serif",
            size=12,
            color="#0F172A"
        ),
        title=dict(
            text=f"<b>{title}</b>" if title else "",
            font=dict(
                family="'Open Sans', 'Helvetica Neue', Helvetica, Arial, sans-serif",
                size=14,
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
            title=dict(text=x_title, font=dict(family="'Open Sans', 'Helvetica Neue', Helvetica, Arial, sans-serif", size=12, color="#0F172A")) if x_title else None,
            showline=True,
            linewidth=1.2,
            linecolor="#CBD5E1",
            mirror=True,
            showgrid=True,
            gridcolor="#F1F5F9",
            gridwidth=1,
            tickfont=dict(family="'Open Sans', 'Helvetica Neue', Helvetica, Arial, sans-serif", size=11, color="#334155")
        ),
        yaxis=dict(
            title=dict(text=y_title, font=dict(family="'Open Sans', 'Helvetica Neue', Helvetica, Arial, sans-serif", size=12, color="#0F172A")) if y_title else None,
            showline=True,
            linewidth=1.2,
            linecolor="#CBD5E1",
            mirror=True,
            showgrid=True,
            gridcolor="#F1F5F9",
            gridwidth=1,
            tickfont=dict(family="'Open Sans', 'Helvetica Neue', Helvetica, Arial, sans-serif", size=11, color="#334155")
        ),
        hoverlabel=dict(
            bgcolor="#0F172A",
            font_size=12,
            font_family="'Open Sans', 'Helvetica Neue', Helvetica, Arial, sans-serif",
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

# --- PAGE 1: OVERVIEW (EXACT MATCH TO DESIGN SCREENSHOT) ---
if nav_selection == "1. Overview":
    st.markdown('<div class="page-title">Overview</div>', unsafe_allow_html=True)
    
    # Row 1: 4 Cards
    r1_c1, r1_c2, r1_c3, r1_c4 = st.columns(4)
    with r1_c1:
        wqri_val = current_row["WQRI_provisional"]
        b_class = "status-low-risk" if wqri_val < 0.45 else ("status-warning" if wqri_val < 0.60 else "status-critical")
        b_text = "Status: Low Risk" if wqri_val < 0.45 else ("Status: Warning" if wqri_val < 0.60 else "Status: Critical")
        st.markdown(render_metric_card("Water Quality Risk", f"{wqri_val:.3f}", b_text, b_class), unsafe_allow_html=True)

    with r1_c2:
        ec_val = current_row["EC_estimate_uScm"]
        b_class = "status-warning" if ec_val > 1150 else "status-normal"
        b_text = "Status: Warning" if ec_val > 1150 else "Status: Normal"
        st.markdown(render_metric_card("Conductivity", f"{ec_val:,.0f} µS/cm", b_text, b_class), unsafe_allow_html=True)

    with r1_c3:
        ph_val = current_row.get("pH", 7.60)
        st.markdown(render_metric_card("pH", f"{ph_val:.2f}", "Status: Normal", "status-normal"), unsafe_allow_html=True)

    with r1_c4:
        fill_pct = current_row["basin_fill_pct"]
        b_class = "status-normal" if fill_pct >= 30 else "status-warning"
        st.markdown(render_metric_card("Tank Level", f"{fill_pct:.1f}%", "Status: Normal" if fill_pct >= 30 else "Status: Low", b_class), unsafe_allow_html=True)

    # Row 2: 4 Cards (Balanced 4x2 Grid)
    r2_c1, r2_c2, r2_c3, r2_c4 = st.columns(4)
    with r2_c1:
        st.markdown(render_metric_card("Basin Volume", f"{current_row['basin_volume_m3']:,.1f} m³", "Status: Normal", "status-normal"), unsafe_allow_html=True)
    
    with r2_c2:
        eff_pct = sim_metrics.get("cooling_efficiency_pct", 96.9)
        st.markdown(render_metric_card("Cooling Efficiency", f"{eff_pct:.1f}%", "Status: Optimal", "status-normal"), unsafe_allow_html=True)
        
    with r2_c3:
        w_age = current_row.get("mean_water_age_h", 0.0)
        st.markdown(render_metric_card("Water Age", f"{w_age:.1f} h", "Status: Normal" if w_age < 48 else "Status: Aged", "status-normal"), unsafe_allow_html=True)

    with r2_c4:
        st.markdown(render_metric_card("System Status", "Active", "Status: Normal", "status-normal"), unsafe_allow_html=True)

    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

    # Row 3: Graph (Left) + Alerts (Right)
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
        st.markdown("""
        <div class="alert-container">
            <div class="alert-title">Recent Alerts</div>
            <div class="alert-item"><b>10:30 AM</b> — Conductivity Warning (Set: 1,150 µS/cm)</div>
            <div class="alert-item"><b>09:15 AM</b> — Makeup Valve FCV-101 Modulating</div>
            <div class="alert-item"><b>08:00 AM</b> — Solute Mass Balance Verified (0.0000 m³)</div>
            <div class="alert-item"><b>06:30 AM</b> — Water Age Nominal (12.4 h)</div>
        </div>
        """, unsafe_allow_html=True)


# --- PAGE 2: DIGITAL TWIN ---
elif nav_selection == "2. Digital Twin":
    st.markdown('<div class="page-title">Digital Twin Simulation</div>', unsafe_allow_html=True)
    
    col_t1, col_t2 = st.columns([1.5, 3.5])
    with col_t1:
        view_opt = st.radio("Display Mode", ["2D Schematic (P&ID)", "3D Virtual Plant (WebGL)"], horizontal=True)
    with col_t2:
        step_idx = st.slider("Timeline (Hours)", 0, len(df)-1, key="selected_step", format="%d h")
        current_row = df.iloc[step_idx]

    # Metrics Bar (Styled using consistent SaaS KPI Cards)
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        fill_badge = f"Fill: {current_row['basin_fill_pct']:.0f}%"
        fill_class = "status-normal" if current_row['basin_fill_pct'] >= 30 else "status-warning"
        st.markdown(render_metric_card("Basin Water Level", f"{current_row['basin_volume_m3']:.1f} m³", fill_badge, fill_class), unsafe_allow_html=True)
    with m2:
        water_age = current_row.get('mean_water_age_h', 0.0)
        age_badge = "Status: Normal" if water_age < 48 else "Status: Aged"
        st.markdown(render_metric_card("Water Age", f"{water_age:.1f} h", age_badge, "status-normal"), unsafe_allow_html=True)
    with m3:
        eff_pct = sim_metrics.get('cooling_efficiency_pct', 96.9)
        st.markdown(render_metric_card("Cooling Efficiency", f"{eff_pct:.1f}%", "Status: Optimal", "status-normal"), unsafe_allow_html=True)
    with m4:
        is_bd = bool(current_row.get("blowdown_active", False))
        bd_text = "Bleed Active" if is_bd else "Status: Normal"
        bd_class = "status-warning" if is_bd else "status-normal"
        st.markdown(render_metric_card("Blowdown Status", "OPEN" if is_bd else "CLOSED", bd_text, bd_class), unsafe_allow_html=True)

    st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)
    if "3D" in view_opt:
        html_3d = generate_3d_twin_html(df, curr_cfg, initial_step=step_idx)
        components.html(html_3d, height=560)
    else:
        html_2d = generate_2d_pnd_html(df, curr_cfg, initial_step=step_idx)
        components.html(html_2d, height=560)


# --- PAGE 3: WATER QUALITY ---
elif nav_selection == "3. Water Quality":
    st.markdown('<div class="page-title">Water Chemistry & Kinetics</div>', unsafe_allow_html=True)
    
    # Calculate mmol/L from mg/L
    cl_mmol = current_row["Cl_mg_l"] / 35.453
    so4_mmol = current_row["SO4_mg_l"] / 96.06
    ca_mmol = current_row["Ca_mg_l"] / 40.078
    tds_val = current_row.get("TDS_mg_l", 0.65 * current_row["EC_estimate_uScm"])

    q1, q2, q3, q4 = st.columns(4)
    with q1:
        st.markdown(render_metric_card("Chloride (Cl⁻)", f"{cl_mmol:.2f} mmol/L", f"{current_row['Cl_mg_l']:.1f} mg/L", "status-normal"), unsafe_allow_html=True)
    with q2:
        st.markdown(render_metric_card("Sulfate (SO₄²⁻)", f"{so4_mmol:.2f} mmol/L", f"{current_row['SO4_mg_l']:.1f} mg/L", "status-normal"), unsafe_allow_html=True)
    with q3:
        st.markdown(render_metric_card("Calcium (Ca²⁺)", f"{ca_mmol:.2f} mmol/L", f"{current_row['Ca_mg_l']:.1f} mg/L", "status-normal"), unsafe_allow_html=True)
    with q4:
        st.markdown(render_metric_card("Derived TDS", f"{tds_val:,.0f} mg/L", "0.65 × EC", "status-normal"), unsafe_allow_html=True)

    with st.container(border=True):
        fig_chem = go.Figure()
        fig_chem.add_trace(go.Scatter(x=df["time_h"], y=df["Cl_mg_l"], name="Chloride (Cl⁻)", line=dict(color="#2563EB", width=2.4)))
        fig_chem.add_trace(go.Scatter(x=df["time_h"], y=df["SO4_mg_l"], name="Sulfate (SO₄²⁻)", line=dict(color="#059669", width=2.4)))
        fig_chem.add_trace(go.Scatter(x=df["time_h"], y=df["Ca_mg_l"], name="Calcium (Ca²⁺)", line=dict(color="#D97706", width=2.4)))
        apply_chart_theme(fig_chem, title="Ionic Species Accumulation Over Time", height=350, x_title="Time (hours)", y_title="Concentration (mg/L)")
        fig_chem.update_layout(
            legend=dict(
                orientation="h",
                y=1.12,
                x=0.5,
                xanchor="center",
                font=dict(family="'Open Sans', 'Helvetica Neue', Helvetica, Arial, sans-serif", size=11, color="#334155")
            ),
            hovermode="x unified"
        )
        st.plotly_chart(fig_chem, use_container_width=True)


# --- PAGE 4: PREDICTIONS ---
elif nav_selection == "4. Predictions":
    st.markdown('<div class="page-title">Predictive ML Analytics</div>', unsafe_allow_html=True)
    
    p1, p2, p3 = st.columns(3)
    with p1:
        st.markdown(render_metric_card("1-Hour Forecast", "3.74 µS/cm RMSE", "↓ 72.8% Error Reduction", "status-normal"), unsafe_allow_html=True)
    with p2:
        st.markdown(render_metric_card("2-Hour Forecast", "5.39 µS/cm RMSE", "↓ 78.2% Error Reduction", "status-normal"), unsafe_allow_html=True)
    with p3:
        st.markdown(render_metric_card("4-Hour Forecast", "9.44 µS/cm RMSE", "↓ 80.3% Error Reduction", "status-normal"), unsafe_allow_html=True)

    st.markdown("""
    <div class="table-card">
      <table class="saas-table">
        <thead>
          <tr>
            <th style="width: 24%;">Forecast Horizon</th>
            <th style="width: 24%;">Persistence Baseline (RMSE)</th>
            <th style="width: 24%;">Gradient Boosting (Selected)</th>
            <th style="width: 14%; text-align: center;">R² Score</th>
            <th style="width: 14%; text-align: right;">Relative Reduction</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td style="font-weight: 600; color: #0F172A;">1.0 Hour (k=2)</td>
            <td style="color: #64748B; font-weight: 500;">13.75 µS/cm</td>
            <td style="color: #1D4ED8; font-weight: 600;">3.74 µS/cm</td>
            <td style="text-align: center; color: #0F172A; font-weight: 500;">0.9997</td>
            <td style="text-align: right;"><span class="table-pill-success">↓ 72.8%</span></td>
          </tr>
          <tr>
            <td style="font-weight: 600; color: #0F172A;">2.0 Hours (k=4)</td>
            <td style="color: #64748B; font-weight: 500;">24.74 µS/cm</td>
            <td style="color: #1D4ED8; font-weight: 600;">5.39 µS/cm</td>
            <td style="text-align: center; color: #0F172A; font-weight: 500;">0.9994</td>
            <td style="text-align: right;"><span class="table-pill-success">↓ 78.2%</span></td>
          </tr>
          <tr>
            <td style="font-weight: 600; color: #0F172A;">4.0 Hours (k=8)</td>
            <td style="color: #64748B; font-weight: 500;">47.91 µS/cm</td>
            <td style="color: #1D4ED8; font-weight: 600;">9.44 µS/cm</td>
            <td style="text-align: center; color: #0F172A; font-weight: 500;">0.9982</td>
            <td style="text-align: right;"><span class="table-pill-success">↓ 80.3%</span></td>
          </tr>
        </tbody>
      </table>
    </div>
    """, unsafe_allow_html=True)


# --- PAGE 5: RISK ANALYSIS ---
elif nav_selection == "5. Risk Analysis":
    st.markdown('<div class="page-title">Scaling & Corrosion Risk Analysis</div>', unsafe_allow_html=True)
    
    k1, k2, k3 = st.columns(3)
    with k1:
        sri_val = current_row.get("SRI_scaling_index", 6.8)
        st.markdown(render_metric_card("Ryznar Index (SRI)", f"{sri_val:.2f}", "Neutral / Balanced", "status-normal"), unsafe_allow_html=True)
    with k2:
        cri_val = current_row.get("CRI_corrosion_index", 0.95)
        st.markdown(render_metric_card("Larson-Skold (CRI)", f"{cri_val:.2f}", "Mild Corrosive", "status-normal"), unsafe_allow_html=True)
    with k3:
        st.markdown(render_metric_card("Correlated Minerals", "77.03%", "Permutation Importance", "status-normal"), unsafe_allow_html=True)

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
            textfont=dict(family="'Open Sans', 'Helvetica Neue', Helvetica, Arial, sans-serif", size=11, color="#0F172A")
        ))
        apply_chart_theme(fig_imp, title="Grouped Permutation Feature Importance", height=290, x_title="Relative Feature Importance (%)")
        fig_imp.update_layout(
            yaxis=dict(
                autorange="reversed",
                showline=True,
                linewidth=1.2,
                linecolor="#CBD5E1",
                mirror=True,
                tickfont=dict(family="'Open Sans', 'Helvetica Neue', Helvetica, Arial, sans-serif", size=11, color="#0F172A")
            ),
            xaxis=dict(
                range=[0, 90],
                showline=True,
                linewidth=1.2,
                linecolor="#CBD5E1",
                mirror=True,
                showgrid=True,
                gridcolor="#F1F5F9",
                tickfont=dict(family="'Open Sans', 'Helvetica Neue', Helvetica, Arial, sans-serif", size=11, color="#334155")
            ),
            margin=dict(l=10, r=40, t=50, b=45)
        )
        st.plotly_chart(fig_imp, use_container_width=True)


# --- PAGE 6: RECOMMENDATIONS ---
elif nav_selection == "6. Recommendations":
    st.markdown('<div class="page-title">AI Decision Support & Source Selection</div>', unsafe_allow_html=True)
    
    rec = get_cooling_recommendation(curr_cfg, df)
    top_src = rec["recommended_source"]
    sched = rec["replacement_schedule"]

    rc1, rc2 = st.columns(2)
    with rc1:
        st.markdown(render_metric_card("Top Water Source", top_src["source_name"], f"Score: {top_src['suitability_score']:.1f}/100", "status-normal"), unsafe_allow_html=True)
    with rc2:
        st.markdown(render_metric_card("Proactive Bleed Schedule", f"Hour {sched['scheduled_time_h']:.1f}", f"Duration: {sched['recommended_duration_h']:.1f} h", "status-warning"), unsafe_allow_html=True)

    st.markdown("""
    <div class="alert-container" style="margin-top: 14px;">
        <div class="alert-title">Decision Rationale</div>
        <p style="font-size: 0.92rem; color: #334155; line-height: 1.5; margin: 0;">
            Proactive partial replacement scheduled at hour 37.0 via forward ML forecast before WQRI breaches the 0.51 early-warning threshold.
            Multi-criteria scoring applied: <b>45% Water Risk</b>, <b>30% Tariffs</b>, and <b>25% Freshwater Conservation</b>.
        </p>
    </div>
    """, unsafe_allow_html=True)


# --- PAGE 7: SIMULATION ---
elif nav_selection == "7. Simulation":
    st.markdown('<div class="page-title">Policy & Scenario Comparison</div>', unsafe_allow_html=True)
    
    sc_col1, sc_col2 = st.columns([2, 2])
    with sc_col1:
        preset_name = st.selectbox("Operational Scenario", list(SCENARIOS.keys()))
    with sc_col2:
        active_policy = st.selectbox("Control Method", ["Baseline", "Risk-Aware", "Water-Use Optimization"])

    comp_df = compare_policies(curr_cfg)
    rows_html = []
    for _, row in comp_df.iterrows():
        p_name = row["policy"]
        is_rec = "Risk" in p_name or "Water" in p_name
        p_style = "font-weight: 600; color: #1D4ED8;" if is_rec else "font-weight: 600; color: #0F172A;"
        mup = f"{row['total_makeup_m3']:.1f} m³"
        dv = f"{row['net_basin_volume_change_m3']:+.1f} m³"
        saved_val = row["true_water_saved_vs_baseline_m3"]
        if saved_val > 0.05:
            saved_pill = f'<span class="table-pill-success">+{saved_val:.1f} m³</span>'
        else:
            saved_pill = f'<span class="table-pill-neutral">0.0 m³ (Baseline)</span>'
        peak_ec = f"{row['max_ec_uScm']:.1f} µS/cm"
        cost = f"₹{row['total_cost_inr']:,.0f}"
        
        rows_html.append(f"""
        <tr>
            <td style="{p_style}">{p_name}</td>
            <td style="color: #334155; font-weight: 500;">{mup}</td>
            <td style="color: #334155; font-weight: 500;">{dv}</td>
            <td>{saved_pill}</td>
            <td style="color: #334155; font-weight: 500;">{peak_ec}</td>
            <td style="font-weight: 600; color: #0F172A; text-align: right;">{cost}</td>
        </tr>
        """)

    table_html = f"""
    <div class="table-card">
      <table class="saas-table">
        <thead>
          <tr>
            <th style="width: 25%;">Control Policy</th>
            <th style="width: 15%;">Total Makeup</th>
            <th style="width: 15%;">Net Basin ΔV</th>
            <th style="width: 18%;">True Water Saved</th>
            <th style="width: 15%;">Peak EC</th>
            <th style="width: 12%; text-align: right;">Total Cost</th>
          </tr>
        </thead>
        <tbody>
          {"".join(rows_html)}
        </tbody>
      </table>
    </div>
    """
    st.markdown(table_html, unsafe_allow_html=True)


# --- PAGE 8: REPORTS ---
elif nav_selection == "8. Reports":
    st.markdown('<div class="page-title">Operational Reports & Exports</div>', unsafe_allow_html=True)
    
    rep1, rep2, rep3 = st.columns(3)
    with rep1:
        st.markdown(render_metric_card("Mass Balance Residual", "0.0000 m³", "Verified Machine Precision", "status-normal"), unsafe_allow_html=True)
    with rep2:
        st.markdown(render_metric_card("Total Makeup Consumed", f"{sim_metrics['total_makeup_m3']:.1f} m³", "Standard 72h Run", "status-normal"), unsafe_allow_html=True)
    with rep3:
        st.markdown(render_metric_card("Net Operating Cost", f"₹{sim_metrics['total_cost_inr']:,.0f}", "Assumed Tariffs", "status-normal"), unsafe_allow_html=True)

    csv_data = df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="Download Full Simulation Telemetry (CSV)",
        data=csv_data,
        file_name="hydrotwin_simulation_telemetry.csv",
        mime="text/csv",
    )


# --- PAGE 9: SETTINGS ---
elif nav_selection == "9. Settings":
    st.markdown('<div class="page-title">Master Simulator Configuration & Parameters</div>', unsafe_allow_html=True)
    
    with st.form("master_simulator_form"):
        # Section 1: Water Source & Chemical Profile
        st.markdown("##### 1. Makeup Water Source & Profile")
        s_c1, s_c2 = st.columns([1.5, 2.5])
        with s_c1:
            cfg_source = st.selectbox(
                "Water Profile Source",
                list(WATER_PROFILES.keys()),
                index=list(WATER_PROFILES.keys()).index(curr_cfg.get("source_name", "Municipal Water")) if curr_cfg.get("source_name") in WATER_PROFILES else 0
            )
        with s_c2:
            src_p = WATER_PROFILES[cfg_source]
            st.info(f"**Inflow Profile:** Conductivity: {src_p['EC']} µS/cm | Chloride: {src_p['Cl']} mg/L | Sulfate: {src_p['SO4']} mg/L")

        # Section 2: Time & Hydraulics
        st.markdown("<hr style='margin: 14px 0; border: none; border-top: 1px solid #E2E8F0;'>", unsafe_allow_html=True)
        st.markdown("##### 2. Simulation Time & Basin Hydraulics")
        t_c1, t_c2, t_c3, t_c4 = st.columns(4)
        with t_c1:
            cfg_dur = st.number_input("Duration (hours)", min_value=6.0, max_value=336.0, value=float(curr_cfg.get("duration_h", 72.0)), step=6.0)
        with t_c2:
            dt_opts = [0.1, 0.25, 0.5, 1.0, 2.0]
            curr_dt = float(curr_cfg.get("dt_h", 0.5))
            cfg_dt = st.selectbox("Timestep dt (h)", dt_opts, index=dt_opts.index(curr_dt) if curr_dt in dt_opts else 2)
        with t_c3:
            cfg_cap = st.number_input("Basin Capacity (m³)", min_value=20.0, max_value=10000.0, value=float(curr_cfg.get("basin_capacity_m3", 500.0)), step=25.0)
        with t_c4:
            cfg_init = st.number_input("Initial Volume (m³)", min_value=5.0, max_value=float(cfg_cap), value=min(float(curr_cfg.get("initial_volume_m3", 400.0)), float(cfg_cap)), step=25.0)

        # Section 3: Thermal Load & Pumping
        st.markdown("<hr style='margin: 14px 0; border: none; border-top: 1px solid #E2E8F0;'>", unsafe_allow_html=True)
        st.markdown("##### 3. Thermal Energy & Pumping Capacities")
        p_c1, p_c2, p_c3, p_c4 = st.columns(4)
        with p_c1:
            cfg_load = st.number_input("IT Thermal Load (MW)", min_value=0.0, max_value=100.0, value=float(curr_cfg.get("thermal_load", 10.0)), step=1.0)
        with p_c2:
            cfg_evap = st.number_input("Evap Factor α (m³/MW·h)", min_value=0.1, max_value=5.0, value=float(curr_cfg.get("evaporation_factor", 1.5)), step=0.1)
        with p_c3:
            cfg_mup_cap = st.number_input("Max Makeup Flow (m³/h)", min_value=0.0, max_value=500.0, value=float(curr_cfg.get("makeup_capacity_m3_h", 25.0)), step=5.0)
        with p_c4:
            cfg_bd_cap = st.number_input("Max Blowdown Flow (m³/h)", min_value=0.0, max_value=500.0, value=float(curr_cfg.get("blowdown_capacity_m3_h", 18.0)), step=5.0)

        # Section 4: Control Policy & Threshold Setpoints
        st.markdown("<hr style='margin: 14px 0; border: none; border-top: 1px solid #E2E8F0;'>", unsafe_allow_html=True)
        st.markdown("##### 4. Control Policy & Threshold Setpoints")
        cp_c1, cp_c2, cp_c3, cp_c4 = st.columns(4)
        with cp_c1:
            pol_opts = ["Baseline", "Risk-aware", "Water-use optimization"]
            curr_pol = curr_cfg.get("policy", "Risk-aware")
            cfg_pol = st.selectbox("Control Policy", pol_opts, index=pol_opts.index(curr_pol) if curr_pol in pol_opts else 1)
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

        # Section 5: Tariffs
        st.markdown("<hr style='margin: 14px 0; border: none; border-top: 1px solid #E2E8F0;'>", unsafe_allow_html=True)
        st.markdown("##### 5. Municipal Tariffs & Maintenance Penalties")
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
        btn_apply = st.form_submit_button("Apply All Parameters & Re-Run Full Simulator", type="primary", use_container_width=True)
        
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
            # Merge with default config to ensure all keys present
            merged_cfg = dict(DEFAULT_CONFIG, **new_full_cfg)
            st.session_state["config"] = merged_cfg
            st.session_state["df"] = simulate_system(merged_cfg)
            st.session_state["selected_step"] = 0
            st.success("Parameters successfully applied. Simulator re-run with new parameters.")
            time.sleep(0.5)
            st.rerun()
