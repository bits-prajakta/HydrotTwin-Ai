# HYDROTWIN-AI: 6-Minute Live Presentation & Demonstration Script

**Document Purpose**: Step-by-step presenter walkthrough for technical defenses, academic evaluations, and project demonstrations. Follow this script minute-by-minute. Each section details the exact UI action, what number to point at, and what to say in clear, simple English.

---

## Pre-Demo Checklist (30 seconds before presentation)
1. Open PowerShell in the project directory.
2. Run: `.\run_demo.ps1`
3. Confirm the pre-flight checks pass (all 4 model files, 3 data exports, and 2 Three.js assets green).
4. Open the browser at `http://localhost:8501`.
5. Maximize browser window (F11 for full screen). Keep backup screenshots open in [docs/screenshots/](file:///c:/Users/Admin/OneDrive/Desktop/hydrotwin_ai/docs/screenshots/) just in case.

---

## Walkthrough Timeline (6 Minutes Total)

### Minute 0:00 – 1:00 | Tab 1: System Overview & Physical Conservation
- **Click**: Click the first tab: **`🏭 System Overview & Digital Twin`**.
- **What the audience sees**: The interactive 2D digital twin flow diagram, real-time gauges, and live mass balance summary.
- **Where to point**:
  - Point at the **Water Mass Balance Residual**: `0.0000 m³`.
  - Point at the **Basin Volume**: `497.5 m³` (within nominal capacity 500 m³).
  - Point at the **Evaporative Loop Status**: `Cooling: Evaporative Loop` and water age metric.
- **What to say**:
  > *"Good morning. Today I am presenting HYDROTWIN-AI, an explainable digital twin and predictive water quality platform for data center cooling.*
  >
  > *Data center cooling towers consume millions of liters of water. If you blow down too early, you waste freshwater; if you blow down too late, minerals accumulate, causing catastrophic scaling or corrosion.*
  >
  > *Here in Tab 1, we see the digital twin of a 10 MW hyperscale cooling loop. The entire physics engine satisfies strict first-principles conservation laws: the water mass balance residual is mathematically zero (0.0000 m³), and dissolved solute conservation is verified to within 10⁻¹⁰ mg.*
  >
  > *Next, let's examine the water chemistry and geochemical risk indices."*

---

### Minute 1:00 – 2:00 | Tab 2: Water Chemistry & Risk Indicators
- **Click**: Click the second tab: **`🧪 Water Chemistry & Indices`**.
- **What the audience sees**: Multi-parameter chemistry telemetry (EC, TDS, pH, Calcium, Sulfate, Chloride) and geochemical risk indices (SRI, CRI, LSI, Puckorius, WQRI).
- **Where to point**:
  - Point at **Derived TDS**: Notice the badge reading `TDS: Derived (0.65 × EC)`.
  - Point at **SRI (Scaling Risk Index)** and **CRI (Corrosion Risk Index)**.
  - Point at **WQRI (Water Quality Risk Index)**: `0.439` (Safe / Normal operating band, well below 0.60 early warning).
  - Point at the model estimate disclaimer: `"Scaling and corrosion rates are empirical model estimates"`.
- **What to say**:
  > *"In Tab 2, we track ionic concentration and geochemical risk.*
  >
  > *Notice that we explicitly label TDS as a derived parameter equal to 0.65 times conductivity, rather than claiming an artificial independent forecast.*
  >
  > *Instead of relying on single thresholds, we compute the multi-criteria Water Quality Risk Index (WQRI), alongside Ryznar (SRI) and Larson-Skold (CRI) indices. The model estimates indicate whether the circulating water is scaling-prone or corrosive. Currently, at WQRI = 0.439, the water is in the safe zone.*
  >
  > *Now, let's see how machine learning forecasts these dynamics hours before risks materialize."*

---

### Minute 2:00 – 3:00 | Tab 3: Predictive ML Analytics & Explainable AI
- **Click**: Click the third tab: **`🤖 Predictive ML Analytics`**.
- **What the audience sees**: The multi-horizon forecasting benchmark table (1h, 2h, 4h horizons) and Grouped Permutation Feature Importance chart.
- **Where to point**:
  - Point at the **Forecast Benchmark Table**:
    - **1-Hour Horizon**: Point to Gradient Boosting RMSE `3.74 µS/cm` vs Persistence Baseline `13.75 µS/cm` (**72.8% error reduction**).
    - **2-Hour Horizon**: Point to `5.39 µS/cm` vs `24.74 µS/cm` (**78.2% error reduction**).
    - **4-Hour Horizon**: Point to `9.44 µS/cm` vs `47.91 µS/cm` (**80.3% error reduction**).
  - Point at the **Grouped Feature Importance Chart**:
    - Top bar: `Correlated Mineral Cluster (EC, TDS, Cl, Hardness, Ca)` at **77.0%**.
  - Point at the partition notice: `Strict train/val/test split by whole operational run (12 train / 3 val / 3 test)`.
- **What to say**:
  > *"Tab 3 showcases our predictive ML pipeline. A major pitfall in time-series water quality models is data leakage. We eliminated leakage by partitioning strictly by whole 72-hour operational runs: 12 runs for training, 3 for validation hyperparameter tuning, and 3 held-out runs for single-pass test reporting.*
  >
  > *We evaluated every model against the industry persistence baseline. Our Gradient Boosting regressor achieves a 72.8% error reduction at 1 hour, and over 80% error reduction at 4 hours.*
  >
  > *Furthermore, because minerals co-vary, standard feature importance produces misleading attributions. We implemented grouped permutation importance, which reveals that the collinear mineral cluster accounts for 77% of predictive importance.*
  >
  > *Now let's see how this predictive foresight improves control policies."*

---

### Minute 3:00 – 4:00 | Tab 4: Multi-Policy Comparison & True Water Accounting
- **Click**: Click the fourth tab: **`⚖️ Control Policy Comparison`**.
- **What the audience sees**: Side-by-side performance table and time-series traces comparing `Baseline (Threshold-Reactive)`, `Risk-Aware`, and `Water-Use Optimization`.
- **Where to point**:
  - In the Default Scenario table:
    - Point at **Freshwater Makeup**: `810.0 m³`.
    - Point at **Net Basin ΔV**: `+97.5 m³`.
    - Point at **True Water Saved**: `0.0 m³`.
    - Point at the **Explanatory Note**: *"Under default 10 MW load with high-quality intake, WQRI never crosses 0.60, so reactive and risk-aware policies behave identically."*
- **Action**: In the sidebar or scenario dropdown, select the preset: **`"High Thermal Load (20 MW - Baseline vs Risk-Aware Differ)"`**.
- **Where to point**:
  - Point at the diverging table:
    - Baseline Makeup: `1,440.0 m³` | Blowdown: `325.0 m³` | Peak EC: `1412.2 µS/cm`
    - Risk-Aware Makeup: `1,477.5 m³` | Blowdown: `362.5 m³` | Peak EC: `1348.2 µS/cm`
    - Point at **Net Basin ΔV** (`-325.0 m³`) shown next to water savings.
- **What to say**:
  > *"Tab 4 compares control policies. In prior literature, water savings are frequently inflated by simply running down the basin inventory. We enforce honest water accounting by reporting Net Basin Volume Change next to every water metric.*
  >
  > *In the default scenario, the note explains that both policies yield identical results because the cooling water never crosses the safety threshold. But when we switch to the 20 MW thermal stress preset, the policies diverge.*
  >
  > *Under high load, the Risk-Aware policy initiates controlled bleeds earlier, keeping peak conductivity down to 1348 µS/cm compared to 1412 µS/cm in the baseline, successfully averting precipitation.*
  >
  > *Let's see how our Prescriptive Recommender turns these predictions into actionable decisions."*

---

### Minute 4:00 – 5:00 | Tab 5: Prescriptive AI Recommender
- **Click**: Click the fifth tab: **`💡 Prescriptive AI Recommender`**.
- **What the audience sees**: Ranked alternative water sources, proactive replacement schedule with timeline, plain-text explanation, and real-weight factor contribution radar/bar chart.
- **Where to point**:
  - Point at **Top-Ranked Source**: e.g., `RO Permeate / Rainwater` (Score: 88.5/100).
  - Point at **Proactive Replacement Trigger**: `"Proactive bleed scheduled at hour 37.0 via ML forecast (approximate forecast)"`.
  - Point at **Real Scoring Weights**: `45% WQRI, 30% Assumed Tariffs, 25% Water Consumption`.
  - Point at the plain-text reasoning summary box.
- **What to say**:
  > *"Tab 5 bridges predictive modeling and facility operations. Instead of waiting for water quality to breach regulatory limits, the recommender uses the ML forecast to look ahead.*
  >
  > *At hour 37, the forecast predicts WQRI will cross the 0.51 early-warning threshold. The recommender automatically schedules a proactive 2.0-hour partial replacement, preventing an emergency blowdown.*
  >
  > *It also evaluates 5 alternative water sources using transparent, verified scoring weights: 45% water quality risk, 30% cost under local tariffs, and 25% volumetric consumption.*
  >
  > *Finally, let's verify where our data comes from in Tab 6."*

---

### Minute 5:00 – 6:00 | Tab 6: Real-Input-Driven Simulation & Provenance
- **Click**: Click the sixth tab: **`📂 Real-Input-Driven Simulation Datasets & Provenance`**.
- **What the audience sees**: Dataset provenance cards, USGS intake chemistry station details, ASHRAE load profiles, and AquaSPICE pilot range comparison.
- **Where to point**:
  - Point at **Real-World Empirical Inputs**:
    1. ASHRAE Building Data Genome 2 (real data center chilled-water meter telemetry).
    2. USGS Station 03431083 (real continuous river water chemistry).
  - Point at the **AquaSPICE Mendeley Pilot Envelope**:
    - Note the explicit wording: *"Simulated ranges overlap the pilot tower operating ranges (range check only; the pilot is a treatment pilot, not a data center)."*
  - Point at the **Research Integrity Statement**: Clear distinction between real driving inputs and simulated basin kinetics.
- **What to say**:
  > *"In Tab 6, we emphasize research integrity and provenance.*
  >
  > *We do not claim our results are measured from an operational hyperscale data center. Instead, this is a real-input-driven digital twin. The thermal load is driven by real chilled-water meter kW from the ASHRAE Building Data Genome 2 project, and intake water chemistry is driven by real river telemetry from USGS Station 03431083.*
  >
  > *We performed an empirical range check against the AquaSPICE industrial pilot cooling tower dataset to confirm our simulated ranges fall within practical operating bounds.*
  >
  > *All 43 automated unit tests pass, and all figures cited are mathematically verified. Thank you, and I welcome your questions."*

---

## Quick Navigation Reference (Presenter Click Order)
1. Tab 1: `🏭 System Overview & Digital Twin` -> Verify 0.0000 m³ mass balance residual.
2. Tab 2: `🧪 Water Chemistry & Indices` -> Point at Derived TDS (0.65 × EC) and WQRI.
3. Tab 3: `🤖 Predictive ML Analytics` -> Point at 72.8%–80.3% RMSE reduction and grouped feature importance.
4. Tab 4: `⚖️ Control Policy Comparison` -> Point at Net Basin ΔV, select 20 MW preset to show divergence.
5. Tab 5: `💡 Prescriptive AI Recommender` -> Point at ML forecast scheduled replacement (hour 37) and real weights.
6. Tab 6: `📂 Real-Input-Driven Simulation Datasets & Provenance` -> Show ASHRAE/USGS citations and pilot range check.
