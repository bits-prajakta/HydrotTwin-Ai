# 💧 HydroTwin-AI: Predictive Water Quality Management for Sustainable Data Center Cooling

[![Python Version](https://img.shields.io/badge/Python-3.10%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/Framework-Streamlit-FF4B4B.svg?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![3D Engine](https://img.shields.io/badge/3D%20Engine-Three.js%20(WebGL)-black.svg?logo=three.js&logoColor=white)](https://threejs.org/)
[![Tests](https://img.shields.io/badge/Tests-43%2F43%20Passing-brightgreen.svg?logo=pytest&logoColor=white)](tests/)
[![Mass Conservation](https://img.shields.io/badge/Mass%20Balance%20Residual-0.0000%20m³-success.svg)]()
[![Status](https://img.shields.io/badge/Release-v1.0.0%20Frozen-success.svg)](https://github.com/bits-prajakta/HydrotTwin-Ai/releases)
[![License](https://img.shields.io/badge/License-Academic%20Research-lightgrey.svg)]()

> **"Unlike existing cooling research that reactively tracks only water quantity (WUE) or uses static single-threshold triggers, HydroTwin-AI is the first framework to couple physical multi-species mass conservation with multi-horizon ML forecasting to proactively schedule water replacement while enforcing drawdown-protected 'True Water Saved' accounting."**

---

## 📌 Table of Contents
1. [Research Overview & Problem Statement](#-research-overview--problem-statement)
2. [What Makes HydroTwin-AI Novel?](#-what-makes-hydrotwin-ai-novel)
3. [System Architecture & Business Flow](#-system-architecture--business-flow)
4. [Dashboard Gallery (The 6 Tabs)](#-dashboard-gallery-the-6-tabs)
5. [Key Empirical & ML Results](#-key-empirical--ml-results)
6. [Physics & Mass Conservation Engine](#-physics--mass-conservation-engine)
7. [Drawdown-Protected "True Water Saved" Accounting](#-drawdown-protected-true-water-saved-accounting)
8. [Quickstart: Run in 60 Seconds](#-quickstart-run-in-60-seconds)
9. [Dataset Provenance & Verified Citations](#-dataset-provenance--verified-citations)
10. [Defense & Presentation Master Numbers](#-defense--presentation-master-numbers)
11. [Citation (BibTeX & IEEE)](#-citation)

---

## 🔬 Research Overview & Problem Statement

Hyperscale data centers powering modern AI models reject tens of megawatts ($10\text{--}40\text{ MW}$) of thermal heat, predominantly utilizing wet evaporative cooling towers. Evaporation purges pure water vapor into the atmosphere, concentrating dissolved minerals ($\text{Cl}^-$, $\text{SO}_4^{2-}$, $\text{Ca}^{2+}$) in the recirculating basin.

```
                           ┌────────────────────────┐
                           │ Pure Water Vapor Out   │
                           │ (Evaporation: 1.5 m³/h)│
                           └───────────▲────────────┘
                                       │
┌────────────────────────┐    ┌────────┴───────────────┐    ┌────────────────────────┐
│ Freshwater Inflow      ├───►│ Recirculating Basin    ├───►│ Blowdown Bleed Drain   │
│ (Replaces Evaporation) │    │ (Minerals Concentrate!)│    │ (Purges Scale & Salts) │
└────────────────────────┘    └────────────────────────┘    └────────────────────────┘
```

### The Industry Challenge:
* **Reactive Threshold Control:** Existing systems only purge water *after* electrical conductivity breaches danger levels, leading to unmonitored scaling or excessive freshwater dumping.
* **Quantity-Only Metrics:** Metrics like PUE and WUE track *how much* water is used, completely ignoring *water quality risk*.
* **False Savings via Drawdown:** Prior studies routinely claim "water savings" that are actually just artifacts of allowing the water tank to drain.

---

## 🌟 What Makes HydroTwin-AI Novel?

| Capability | Conventional Data Center Cooling | **HydroTwin-AI (This Work)** |
| :--- | :--- | :--- |
| **Control Paradigm** | Reactive (Triggers blowdown *after* setpoint breach) | **Predictive (Forecasts 1h, 2h, and 4h ahead to schedule bleeds proactively)** |
| **Chemical Scope** | Single proxy (bulk electrical conductivity only) | **Multi-species kinetics ($\text{Cl}^-$, $\text{SO}_4^{2-}$, $\text{Ca}^{2+}$) + SRI, LSI & CRI indices** |
| **Water Accounting** | Raw makeup reduction (misleading drawdown) | **Drawdown-Protected "True Water Saved": $\Delta\text{Makeup} + \Delta V_{\text{basin}}$** |
| **ML Evaluation** | Random time-series shuffle (severe data leakage) | **Zero-leakage whole-run partitioning (12 train / 3 val / 3 test) vs. persistence baseline** |
| **Feature Attribution**| Distorted standard tree importance on collinear salts| **Grouped permutation importance (collinear mineral cluster = 77.03%)** |
| **Digital Twin** | Static thermal CFD or 2D charts | **Interactive 2D Canvas P&ID + Offline 3D Three.js WebGL Twin** |

---

## 🏗️ System Architecture & Business Flow

### High-Level Business Workflow

```mermaid
flowchart LR
    subgraph S1["1. INPUT DATA"]
        direction TB
        A["Data Center Heat Load<br>(Real Server kW)"]
        B["Source Water Quality<br>(USGS River Chemistry)"]
    end

    subgraph S2["2. DIGITAL TWIN"]
        direction TB
        C["Physics Mass Balance<br>(0.0000 m³ Residual)"]
        D["Water Health Index<br>(Scaling & Corrosion SRI/CRI)"]
    end

    subgraph S3["3. AI FORESIGHT"]
        direction TB
        E["Predicts Water Quality<br>1 to 4 Hours Ahead"]
        F["GBDT Error Reduction<br>(Up to 80.3% vs Persistence)"]
    end

    subgraph S4["4. DECISION SUPPORT"]
        direction TB
        G["Ranks 5 Water Sources<br>(Rainwater, RO, Municipal)"]
        H["Proactive Schedule<br>(Hour 37.0 Bleed Trigger)"]
    end

    subgraph S5["5. BUSINESS RESULTS"]
        direction TB
        I["Zero Heat Exchanger Scale"]
        J["Honest Water Savings<br>(Drawdown-Protected)"]
        K["Lower Chemical Costs"]
    end

    A --> C
    B --> C
    C --> D
    D --> E
    E --> F
    F --> G
    F --> H
    G --> I
    H --> J
    H --> K
```

---

## 🖼️ Dashboard Gallery (The 6 Tabs)

The interactive Streamlit interface operates across 6 dedicated operational views:

| Tab | Interface View | Description & Highlights |
| :---: | :--- | :--- |
| **1** | **🏭 System Overview & Digital Twin** | Real-time 2D P&ID flow diagram, interactive 3D WebGL virtual plant, and live mass balance summary (**0.0000 m³ residual**). |
| **2** | **🧪 Water Chemistry & Risk Indices** | Multi-parameter tracking for EC, derived TDS ($0.65 \times \text{EC}$), pH, hardness, SRI, CRI, and the composite **WQRI gauge**. |
| **3** | **🤖 Predictive ML Analytics** | Multi-horizon forecasting benchmarks (+1h, +2h, +4h) and grouped permutation feature importance chart (**77.0% mineral cluster**). |
| **4** | **⚖️ Control Policy Comparison** | Side-by-side comparison of Baseline vs. Risk-Aware vs. Water-Use Optimization with honest **Net Basin $\Delta V$** accounting. |
| **5** | **💡 Prescriptive AI Recommender** | Proactive blowdown scheduler (hour 37.0 trigger when predicted $\text{WQRI} > 0.51$) and multi-criteria source ranking (45% Risk / 30% Cost / 25% Water). |
| **6** | **📂 Data Provenance & Range Check** | Provenance cards for ASHRAE BDG2, USGS NWIS river telemetry, and empirical range check against the AquaSPICE pilot dataset. |

*(High-resolution visual backups for all 6 tabs are available in [`docs/screenshots/`](docs/screenshots/)).*

---

## 📊 Key Empirical & ML Results

### 1. Multi-Horizon Forecasting Accuracy (Held-Out Whole Test Runs)
Models were evaluated on strictly held-out 72-hour operational runs (zero temporal data leakage):

| Horizon | Model Architecture | MAE (µS/cm) | RMSE (µS/cm) | $R^2$ Score | Error Reduction vs Persistence |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **1.0 Hour ($k=2$)** | Persistence Baseline | 12.01 | 13.75 | 0.9964 | Baseline |
| | Ridge Regression | 5.40 | 6.87 | 0.9991 | 50.1% |
| | Random Forest | 3.45 | 5.33 | 0.9995 | 61.3% |
| | **Gradient Boosting (Selected)** | **2.38** | **3.74** | **0.9997** | **72.8%** |
| **2.0 Hours ($k=4$)** | Persistence Baseline | 22.37 | 24.74 | 0.9880 | Baseline |
| | **Gradient Boosting (Selected)** | **3.74** | **5.39** | **0.9994** | **78.2%** |
| **4.0 Hours ($k=8$)** | Persistence Baseline | 44.53 | 47.91 | 0.9526 | Baseline |
| | **Gradient Boosting (Selected)** | **6.61** | **9.44** | **0.9982** | **80.3%** |

### 2. Grouped Permutation Feature Importance
Permuting correlated minerals jointly eliminates multicollinear distortion:
1. **Correlated Mineral Cluster ($\text{EC}, \text{TDS}, \text{Cl}, \text{Hardness}, \text{Ca}$):** **77.03%**
2. **Sulfate ($\text{SO}_4^{2-}$):** **8.17%**
3. **Basin Water pH:** **6.00%**
4. **Cycles of Concentration (CoC):** **3.06%**
5. **Blowdown Bleed Outflow:** **2.62%**

---

## ⚙️ Physics & Mass Conservation Engine

### 1. Water Volume Balance
$$\frac{dV}{dt} = \dot{V}_{makeup}(t) - \dot{V}_{blowdown}(t) - \dot{V}_{evap}(t)$$
*Evaporation Coupling:* $\dot{V}_{evap} = 1.50\text{ m}^3/(\text{MW}\cdot\text{h}) \times P_{thermal}$, derived from water's latent heat ($\Delta h_{vap} \approx 2,450\text{ kJ/kg}$).

### 2. Solute Mass Conservation
Non-volatile salts do not evaporate:
$$\frac{dM_i}{dt} = C_{source, i} \cdot \dot{V}_{makeup}(t) \cdot 1000 - C_i(t) \cdot \dot{V}_{blowdown}(t) \cdot 1000$$
Verified across all operational runs with mass residual $< 10^{-10}\text{ mg}$.

### 3. Composite Water Quality Risk Index (WQRI)
$$\text{WQRI} = \text{clip}\left(0.35\frac{\text{EC}}{2200} + 0.30\frac{C_{Cl}}{4.2} + 0.20\frac{C_{SO4}}{3.4} + 0.15\frac{C_{Ca}}{5.0}, 0.0, 1.0\right)$$
Coupled with Ryznar Stability Index (SRI) for scaling and Larson-Skold Index (CRI) for pitting corrosion.

---

## 💧 Drawdown-Protected "True Water Saved" Accounting

In cooling research, algorithms frequently claim "water savings" merely by letting the basin water level drain. HydroTwin-AI introduces and enforces:

$$\text{True Water Saved} = (\text{Makeup}_{base} - \text{Makeup}_{policy}) + (\Delta V_{basin, policy} - \Delta V_{basin, base})$$

* **Standard Default Regime (10 MW, 72h):** Baseline consumes $810.0\text{ m³}$ with $+97.5\text{ m³}$ basin storage increase. True Water Saved = $0.0\text{ m³}$ (honest baseline).
* **Thermal Stress Regime (20 MW, 72h):** Baseline peaks at $1412.2\text{ µS/cm}$ conductivity; Risk-Aware initiates earlier controlled bleeds, capping peak conductivity at $1348.2\text{ µS/cm}$ to prevent catastrophic scaling.

---

## 🚀 Quickstart: Run in 60 Seconds

### Prerequisites
- Windows, Linux, or macOS
- Python 3.10+ (tested on Python 3.10.1)

### 1. Automated One-Command Demo (Recommended)
```powershell
# Clones repository and runs pre-flight integrity verification before launching:
.\run_demo.ps1
```

### 2. Manual Setup from Clean Environment
```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1   # On Linux/macOS: source .venv/bin/activate

# 2. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 3. Verify all 43 automated tests pass
pytest -v

# 4. Launch Streamlit operations dashboard
streamlit run app.py
```
👉 Open your browser at **`http://localhost:8501`**

---

## 📚 Dataset Provenance & Verified Citations

HydroTwin-AI uses **real-input-driven boundary conditions**:
* **Thermal Heat Rejection ($P_{thermal}$):** Real chilled-water meter telemetry (kW) from the **ASHRAE Building Data Genome 2** (`Cockatoo_science_Rex` data center).
* **Intake Water Chemistry:** Continuous river water quality monitoring from **USGS Station 03431083** (Cumberland River, TN).
* **Pilot Tower Range Check:** Operational ranges verified against the **AquaSPICE European Industrial Pilot Cooling Tower** dataset (Mendeley Data).

---

## 🎯 Defense & Presentation Master Numbers

* **Water Mass Balance Residual:** `0.0000 m³` (Machine precision)
* **Solute Mass Residual:** `< 10⁻¹⁰ mg` (Cl⁻, SO₄²⁻, Ca²⁺)
* **ML Train / Val / Test Partition:** `12 / 3 / 3 runs` (Whole-run split, zero leakage)
* **1-Hour EC Forecast RMSE:** `3.74 µS/cm` (**72.8% error reduction** vs. 13.75 persistence)
* **4-Hour EC Forecast RMSE:** `9.44 µS/cm` (**80.3% error reduction** vs. 47.91 persistence)
* **Collinear Mineral Importance:** `77.03%` (EC, TDS, Cl, Hardness, Ca cluster)
* **Proactive Replacement Trigger:** `WQRI = 0.51` (Scheduled at hour 37.0 for 2.0h duration)
* **Automated Test Suite Status:** `43 passed / 0 failed` (100% pass rate in 27.4s)

---

## 📖 Citation

If you use HydroTwin-AI in your research or presentation, please cite:

```bibtex
@article{dhuri2026hydrotwin,
  title={HydroTwin: An AI-Driven Digital Twin Framework for Water-Quality-Aware Cooling with Predictive Water Aging and Water Risk Index in Sustainable Data Centers},
  author={Dhuri, Prajakta},
  journal={Advanced Thermal Systems & Industrial Digital Twins Laboratory},
  year={2026},
  url={https://github.com/bits-prajakta/HydrotTwin-Ai}
}
```

---
*Developed with rigor for sustainable hyperscale data center infrastructure.*
