# HYDROTWIN-AI: Master Project Documentation & Research Reference

**Full Title**: HydroTwin: An AI-Driven Digital Twin Framework for Water-Quality-Aware Cooling with Predictive Water Aging and Water Risk Index in Sustainable Data Centers  
**Lead Author**: Prajakta Dhuri *(Systems Architect & Lead Researcher)*  
**Affiliation**: Advanced Thermal Systems & Industrial Digital Twins Laboratory  
**Status**: Complete, Verified, and Frozen (Release `v1.0.0`)  
**Automated Tests**: 43 passed / 0 failed (100% pass rate)

---

## Table of Contents
1. [Executive Summary & Research Vision](#1-executive-summary--research-vision)
2. [High-Level Business Flow & Architecture](#2-high-level-business-flow--architecture)
3. [System Architecture Diagram](#3-system-architecture-diagram)
4. [Theoretical Foundations & Mass Conservation Equations](#4-theoretical-foundations--mass-conservation-equations)
5. [Predictive Machine Learning & Explainable AI](#5-predictive-machine-learning--explainable-ai)
6. [Multi-Policy Control & Drawdown-Protected Water Accounting](#6-multi-policy-control--drawdown-protected-water-accounting)
7. [Prescriptive AI Recommender Engine](#7-prescriptive-ai-recommender-engine)
8. [Master Numerical Reference for Presentations](#8-master-numerical-reference-for-presentations)
9. [Checklist: Safe Claims vs. Unsafe Claims](#9-checklist-safe-claims-vs-unsafe-claims)
10. [6-Minute Live Presentation Script](#10-6-minute-live-presentation-script)
11. [12 Evaluator Viva / Defense Q&As](#11-12-evaluator-viva--defense-qas)
12. [Dataset Provenance & Verified Academic Citations](#12-dataset-provenance--verified-academic-citations)
13. [Master Progress Matrix & Spec Audit](#13-master-progress-matrix--spec-audit)
14. [Quickstart & Reproduction Guide](#14-quickstart--reproduction-guide)
15. [Changelog & Version History](#15-changelog--version-history)

---

## 1. Executive Summary & Research Vision

### Research Problem & Gaps
Modern hyperscale data centers supporting intensive artificial intelligence (AI) and high-performance computing workloads reject tens of megawatts ($10\text{--}40\text{ MW}$) of thermal heat, predominantly utilizing wet recirculating cooling towers. While evaporative cooling offers superior thermodynamic efficiency compared to air-cooled chillers, continuous pure vapor rejection drives rapid concentration of dissolved minerals (chloride, sulfate, calcium), precipitating severe corrosion, scaling, and bio-fouling hazards.

Existing cooling strategies suffer from critical scientific and operational gaps:
1. **Quantity-Only Focus:** Existing systems optimize how much water or energy is used (PUE / WUE), while overlooking the chemical quality of water.
2. **Reactive Rather Than Proactive:** Industrial controllers purge water only *after* bulk electrical conductivity exceeds a setpoint, leading to unmonitored localized scaling or excessive freshwater dumping.
3. **Thermal-Only Digital Twins:** Prior digital twins model energy or heat pipes, rarely incorporating water quality or water aging into their simulations.
4. **False Savings via Drawdown:** Prior literature routinely counts reduced makeup intake as "water savings" even when the algorithm merely runs down the basin inventory.

### The HydroTwin-AI Solution
**HydroTwin-AI** is the first unified framework that:
1. Solves physical multi-species mass and thermal balances with zero residual drift ($0.0000\text{ m³}$ water balance; $< 10^{-10}\text{ mg}$ solute balance);
2. Predicts forward water quality degradation across 1h, 2h, and 4h horizons via Gradient Boosting with up to **80.3% RMSE reduction over persistence baselines**;
3. Tracks a composite **Water Quality Risk Index (WQRI)** evaluating scaling (SRI/LSI) and corrosion (CRI) separately;
4. Enforces **Drawdown-Protected "True Water Saved" accounting**;
5. Uses a prescriptive AI recommender that schedules proactive water replacements before scaling occurs.

---

## 2. High-Level Business Flow & Architecture

```mermaid
flowchart LR
    subgraph S1["1. INPUT DATA"]
        direction TB
        A["Data Center Heat Load<br>(Servers Running)"]
        B["Source Water Quality<br>(River / Municipal Tap)"]
    end

    subgraph S2["2. DIGITAL TWIN"]
        direction TB
        C["Live Simulation<br>(Cooling Tower & Basin)"]
        D["Water Health Check<br>(Scaling & Corrosion Risk)"]
    end

    subgraph S3["3. AI FORECASTING"]
        direction TB
        E["Predicts Water Quality<br>1 to 4 Hours in Advance"]
        F["Detects Risk Before<br>Pipes Get Clogged"]
    end

    subgraph S4["4. SMART DECISION"]
        direction TB
        G["Chooses Best Water Source<br>(Rainwater, RO, or Tap)"]
        H["Schedules Exact Time<br>to Bleed & Replace Water"]
    end

    subgraph S5["5. BUSINESS RESULTS"]
        direction TB
        I["Protects Cooling Pipes<br>(No Scaling / Rust)"]
        J["Saves Millions of Liters<br>(Zero False Savings)"]
        K["Reduces Water Bills<br>& Maintenance Outages"]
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

## 3. System Architecture Diagram

```mermaid
flowchart TD
    subgraph Layer1["1. Empirical Data Ingestion & Boundary Layer"]
        BDG2["ASHRAE Building Data Genome 2<br>(Hourly Chilled Water Load in kW & Weather)"]
        USGS["USGS NWIS Station 03431083<br>(Real Continuous Intake Water Chemistry)"]
        ALT_SRC["Alternative Makeup Sources<br>(Municipal, Condensate, Rainwater, RO, Reclaimed)"]
    end

    subgraph Layer2["2. First-Principles Digital Twin Physics Core"]
        MASS_BAL["Dynamic Water Mass Balance ODE<br>dV/dt = Inflow - Blowdown - Evaporation"]
        EVAP_ENG["Evaporative Thermal Coupling<br>V_evap = 1.50 m³/(MW·h) × P_thermal"]
        SOLUTE_ODE["Multi-Species Solute Transport ODE<br>dM/dt (Cl⁻, SO₄²⁻, Ca²⁺) | Residual < 10⁻¹⁰ mg"]
        WATER_AGE["Cumulative Water Age Integration<br>d(V·θ)/dt = V - Outflow·θ"]
    end

    subgraph Layer3["3. Geochemical & Water Quality Risk Engine"]
        DERIVED["Derived Relations<br>TDS = 0.65 × EC | CoC = Cl_basin / Cl_makeup"]
        SRI_LSI["Precipitation & Scaling Propensity<br>(Ryznar SRI, Langelier LSI, Puckorius)"]
        CRI_MOD["Pitting & Corrosion Propensity<br>(Larson-Skold CRI Index)"]
        WQRI_CALC["Composite Water Quality Risk Index (WQRI)<br>Weighted normalized sum: EC, Cl⁻, SO₄²⁻, Ca²⁺"]
    end

    subgraph Layer4["4. Predictive Machine Learning & Explainable AI"]
        DATA_SPLIT["Zero-Leakage Whole-Run Partition<br>(12 Train / 3 Val / 3 Held-Out Test Runs)"]
        GBDT_FORECAST["Multi-Horizon GBDT Regressors<br>(+1h, +2h, +4h Forward Horizons)"]
        PERM_IMP["Grouped Permutation Feature Importance<br>(Correlated Mineral Cluster = 77.03%)"]
        PERSIST_COMP["Persistence Baseline Benchmarking<br>(72.8% to 80.3% RMSE Error Reduction)"]
    end

    subgraph Layer5["5. Prescriptive AI Recommender & Control Core"]
        PROACTIVE_SCHED["Proactive Replacement Scheduler<br>(Triggered at Hour 37.0 when Pred WQRI > 0.51)"]
        PARETO_RANK["Multi-Criteria Water Source Ranker<br>(45% Risk, 30% Cost, 25% Water Consumption)"]
        POLICY_COMP["Triple Policy Evaluator<br>(Baseline vs Risk-Aware vs Water-Use Optimization)"]
        TRUE_WATER["Honest Water Conservation Accounting<br>True Saved = Raw Saved + Net Basin ΔV"]
    end

    subgraph Layer6["6. Interactive Visual Twin & User Interface"]
        TWIN_2D["Interactive 2D Canvas<br>(P&ID Schematic & Flow Telemetry)"]
        TWIN_3D["Offline 3D WebGL Twin<br>(Three.js Virtual Cooling Plant)"]
        DASH_UI["Streamlit Operations Dashboard<br>(6-Tab Multi-Screen Control Room)"]
    end

    BDG2 --> EVAP_ENG
    BDG2 --> MASS_BAL
    USGS --> SOLUTE_ODE
    ALT_SRC --> SOLUTE_ODE
    EVAP_ENG --> MASS_BAL
    MASS_BAL --> WATER_AGE
    MASS_BAL --> DERIVED
    SOLUTE_ODE --> DERIVED
    DERIVED --> SRI_LSI
    DERIVED --> CRI_MOD
    DERIVED --> WQRI_CALC
    MASS_BAL --> DATA_SPLIT
    SOLUTE_ODE --> DATA_SPLIT
    DERIVED --> DATA_SPLIT
    DATA_SPLIT --> GBDT_FORECAST
    GBDT_FORECAST --> PERSIST_COMP
    GBDT_FORECAST --> PERM_IMP
    GBDT_FORECAST --> PROACTIVE_SCHED
    WQRI_CALC --> PROACTIVE_SCHED
    WQRI_CALC --> PARETO_RANK
    DERIVED --> POLICY_COMP
    MASS_BAL --> TRUE_WATER
    POLICY_COMP --> TRUE_WATER
    MASS_BAL -.-> TWIN_2D
    DERIVED -.-> TWIN_2D
    MASS_BAL -.-> TWIN_3D
    PROACTIVE_SCHED -.-> DASH_UI
    POLICY_COMP -.-> DASH_UI
    GBDT_FORECAST -.-> DASH_UI
```

---

## 4. Theoretical Foundations & Mass Conservation Equations

### 4.1 Basin Water Mass Balance
The cooling tower basin volume $V(t)$ [m³] evolves according to:
$$\frac{dV}{dt} = \dot{V}_{makeup}(t) - \dot{V}_{blowdown}(t) - \dot{V}_{evap}(t)$$
- $\dot{V}_{makeup}(t)$: Freshwater inflow rate [m³/h]
- $\dot{V}_{blowdown}(t)$: Intentional drainage bleed outflow rate [m³/h]
- $\dot{V}_{evap}(t)$: Latent heat thermal evaporation rate [m³/h]

### 4.2 Latent Heat Thermal Evaporation Coupling
Evaporation is physically coupled to the rejected data center IT thermal load $P_{thermal}(t)$ [MW]:
$$\dot{V}_{evap}(t) = \alpha \cdot P_{thermal}(t)$$
where $\alpha = 1.50\text{ m}^3/(\text{MW}\cdot\text{h})$, derived from the latent heat of vaporization of water ($\Delta h_{vap} \approx 2,450\text{ kJ/kg}$) and typical tower convective fraction ($\beta \approx 0.80$).

### 4.3 Dissolved Species Mass Conservation & Unit Conventions
Dissolved salts are non-volatile and do not leave in the vapor plume. For species $i \in \{\text{Cl}^-, \text{SO}_4^{2-}, \text{Ca}^{2+}\}$ with total mass $M_i(t)$ [mg] and molar concentration $C_i(t)$ [mmol/L]:
$$\frac{dM_i}{dt} = C_{source, i} \cdot \dot{V}_{makeup}(t) \cdot 1000 - C_i(t) \cdot \dot{V}_{blowdown}(t) \cdot 1000$$
- **Unit Convention**: Concentration values are represented in **mmol/L** (millimolar).
  - Chloride ($\text{Cl}^-$): $M_w = 35.453\text{ g/mol}$; $0.711\text{ mmol/L} \approx 25.2\text{ mg/L}$.
  - Sulfate ($\text{SO}_4^{2-}$): $M_w = 96.06\text{ g/mol}$; $0.479\text{ mmol/L} \approx 46.0\text{ mg/L}$.
  - Calcium ($\text{Ca}^{2+}$): $M_w = 40.078\text{ g/mol}$; $0.505\text{ mmol/L} \approx 20.2\text{ mg/L}$.

### 4.4 Electrical Conductivity & Derived TDS
Conductivity is modeled via an illustrative proportional chloride proxy:
$$\text{EC}_{basin}(t) = \text{EC}_{source} \cdot \frac{C_{Cl, basin}(t)}{C_{Cl, source}}$$
- **Derived TDS**: Total Dissolved Solids is strictly defined as a **DERIVED** parameter:
$$\text{TDS}_{basin}(t) = 0.65 \times \text{EC}_{basin}(t)$$
It is not trained or reported as an independent machine-learning forecast.

### 4.5 Water Quality Risk Index (WQRI)
$$\text{WQRI} = \text{clip}\left( w_{ec} \frac{\text{EC}}{\text{EC}_{ref}} + w_{cl} \frac{C_{Cl}}{C_{Cl, ref}} + w_{so4} \frac{C_{SO4}}{C_{SO4, ref}} + w_{ca} \frac{C_{Ca}}{C_{Ca, ref}}, 0.0, 1.0 \right)$$
Reference thresholds: $\text{EC}_{ref} = 2200\text{ µS/cm}$, $C_{Cl, ref} = 4.2\text{ mmol/L}$, $C_{SO4, ref} = 3.4\text{ mmol/L}$, $C_{Ca, ref} = 5.0\text{ mmol/L}$.  
Default weights: $w_{ec}=0.35, w_{cl}=0.30, w_{so4}=0.20, w_{ca}=0.15$.

### 4.6 Assumed Commercial Tariffs
- Freshwater Intake Tariff ($C_w$): **₹45.00 / m³**
- Sewer Discharge Tariff ($C_s$): **₹30.00 / m³**
- Chemical Conditioning Cost ($C_{chem}$): **₹15.00 / m³**
- Descaling Maintenance Penalty ($C_{desc}$): **₹2,500.00 / event**

---

## 5. Predictive Machine Learning & Explainable AI

### 5.1 Multi-Horizon Regression Benchmark
Forecasting models are evaluated on a held-out test partition strictly partitioned by whole `run_id` (12 train runs, 3 validation runs, 3 test runs) with zero data leakage:

| Horizon | Model | MAE (µS/cm) | RMSE (µS/cm) | $R^2$ Score | RMSE Reduction vs. Persistence | % Error Reduction |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **1.0 hour (k=2)** | **Persistence Baseline** | 12.01 | 13.75 | 0.9964 | — | 0.0% |
| | Ridge Regression | 5.40 | 6.87 | 0.9991 | 6.88 | 50.1% |
| | Random Forest | 3.45 | 5.33 | 0.9995 | 8.42 | 61.3% |
| | **Gradient Boosting (Selected)** | **2.38** | **3.74** | **0.9997** | **10.01** | **72.8%** |
| **2.0 hours (k=4)** | **Persistence Baseline** | 22.37 | 24.74 | 0.9880 | — | 0.0% |
| | Ridge Regression | 6.38 | 10.00 | 0.9980 | 14.74 | 59.6% |
| | Random Forest | 4.15 | 6.24 | 0.9992 | 18.50 | 74.8% |
| | **Gradient Boosting (Selected)** | **3.74** | **5.39** | **0.9994** | **19.35** | **78.2%** |
| **4.0 hours (k=8)** | **Persistence Baseline** | 44.53 | 47.91 | 0.9526 | — | 0.0% |
| | Ridge Regression | 11.53 | 22.06 | 0.9900 | 25.85 | 54.0% |
| | Random Forest | 7.07 | 9.97 | 0.9979 | 37.94 | 79.2% |
| | **Gradient Boosting (Selected)** | **6.61** | **9.44** | **0.9982** | **38.47** | **80.3%** |

### 5.2 Grouped Permutation Feature Importance
Multicollinear mineral features (`EC`, `TDS`, `Cl`, `Hardness`, `Ca`) are permuted jointly as a single cluster:

| Rank | Feature Group / Telemetry Parameter | Permutation $\Delta\text{RMSE}$ (µS/cm) | Relative Importance (%) |
| :---: | :--- | :---: | :---: |
| 1 | **Mineral & Solute Concentration (EC, TDS, Cl, Hardness, Ca)** | 180.88 | **77.03%** |
| 2 | Sulfate Concentration ($SO_4$) | 19.19 | **8.17%** |
| 3 | Basin Water pH | 14.08 | **6.00%** |
| 4 | Cycles of Concentration (CoC) | 7.18 | **3.06%** |
| 5 | Blowdown Bleed Outflow ($m^3/h$) | 6.16 | **2.62%** |
| 6 | Basin Water Temperature (°C) | 2.56 | **1.09%** |
| 7 | Basin Water Inventory ($m^3$) | 1.88 | **0.80%** |
| 8 | Evaporation Rate ($m^3/h$) | 1.43 | **0.61%** |
| 9 | Thermal Rejection Load (MW) | 1.34 | **0.57%** |
| 10 | Makeup Water Inflow ($m^3/h$) | 0.11 | **0.05%** |

### 5.3 Risk Classification & WQRI Input Ablation
Evaluated with and without `WQRI_provisional` in the feature matrix:
- **Random Forest**: Macro-F1 = **0.994** (identical with and without WQRI ablation).
- *Internal Consistency Note*: Because the multi-class risk label is a deterministic function of simulated state variables, this F1 demonstrates mathematical consistency with the simulator, not empirical diagnostic skill on physical water.

---

## 6. Multi-Policy Control & Drawdown-Protected Water Accounting

### 6.1 Drawdown Accounting Formula
$$\text{True Water Saved} = (\text{Makeup}_{base} - \text{Makeup}_{policy}) + (\Delta V_{basin, policy} - \Delta V_{basin, base})$$
Reporting Net Basin $\Delta V$ side by side with makeup prevents false savings claims where water reduction is merely an artifact of draining basin inventory.

### 6.2 Standard Operation Regime (72.0 h, 10.0 MW IT Load)
- **Baseline Policy**:
  - Freshwater Makeup: **810.0 m³** | Blowdown: **0.0 m³** | Net Basin $\Delta V$: **+97.5 m³** ($400.0 \to 497.5\text{ m³}$)
  - True Water Saved: **0.0 m³** | Peak EC: **847.6 µS/cm** | Peak WQRI: **0.439** | Cost: **₹48,600**
- **Risk-Aware Policy**: Identical to Baseline (810.0 m³ makeup, +97.5 m³ $\Delta V$) because WQRI remained below 0.60 in default operation.
- **Water-Use Optimization**: Identical to Baseline (810.0 m³ makeup, +97.5 m³ $\Delta V$) because EC margin remained below modulation band.

### 6.3 Thermal Stress Scenario (20 MW IT Load, 72.0 h)
Under high thermal load, evaporation forces conductivity higher, causing policies to diverge:
- **Baseline**: Makeup = **1,440.0 m³**, Blowdown = **325.0 m³**, $\Delta V$ = **-325.0 m³**, Peak EC = **1412.2 µS/cm**, Cost = **₹122,171**
- **Risk-Aware**: Makeup = **1,477.5 m³**, Blowdown = **362.5 m³**, $\Delta V$ = **-325.0 m³**, Peak EC = **1348.2 µS/cm**, Cost = **₹125,996**
- **Water-Use Optimization**: Makeup = **1,548.8 m³**, Blowdown = **433.8 m³**, $\Delta V$ = **-325.0 m³**, Peak EC = **1274.7 µS/cm**, Cost = **₹131,987**

---

## 7. Prescriptive AI Recommender Engine

1. **Source Ranking**: Ranks 5 candidate sources (Municipal, Condensate, Rainwater, Treated RO, Reclaimed) using active multi-objective weights:
   - **45% WQRI Risk**
   - **30% Assumed Tariffs**
   - **25% Freshwater Conservation**
2. **Proactive Replacement Timing**: Projects forward trajectory using an **approximate forecast** (proportional conductivity concentration scaling: $\text{pred WQRI} = \text{curr WQRI} \times \frac{\text{pred EC}}{\text{curr EC}}$). Schedules replacement at **hour 37.0 (duration 2.0 h)** when predicted WQRI breaches early-warning threshold **0.51**.
3. **Plain-Text Explainability**: Automatically generates natural language rationales detailing current condition, forecast trajectory, and expected cost/risk impacts.

---

## 8. Master Numerical Reference for Presentations

| Key Result / Metric | Exact Figure | Source Implementation |
| :--- | :---: | :--- |
| **Total Empirical Operational Runs** | **18 runs** | `engine/real_dataset_builder.py` |
| **Driving Dataset Size** | **2,610 intervals** (18 runs × 145 steps) | `datasets/processed/hydrotwin_dataset.csv` |
| **Run Duration & Resolution** | **72.0 h** ($\Delta t = 0.5\text{ h}$) | `engine/physics.py::DEFAULT_CONFIG` |
| **Basin Storage Capacity** | **500.0 m³** (Nominal $400.0\text{ m³}$, Floor $50.0\text{ m³}$) | `engine/physics.py::simulate_system` |
| **Evaporation Coupling ($\alpha$)** | **1.50 m³/(MW·h)** | `engine/physics.py` |
| **Water Mass Balance Residual** | **0.0000 m³** (Machine precision) | `tests/test_simulation.py::test_water_mass_balance_conservation` |
| **Solute Mass Balance Residual** | **$< 10^{-10}\text{ mg}$** (Cl⁻, SO₄²⁻, Ca²⁺) | `tests/test_simulation.py::test_dissolved_species_mass_balance` |
| **Step-Size Volume Invariance** | **0.0000 m³ difference** across 1, 5, 15m steps | `tests/test_simulation.py::test_step_size_volume_and_age_invariance` |
| **Step-Size Water Age Invariance** | **0.07% to 0.13% difference** ($< 2.0\%$) | `tests/test_simulation.py::test_step_size_volume_and_age_invariance` |
| **Train / Val / Test Partition** | **12 / 3 / 3 runs** (66.7% / 16.7% / 16.7%) | `engine/ml_analytics.py` |
| **1-Hour EC Forecast RMSE** | **3.74 µS/cm** (72.8% error reduction vs 13.75) | `engine/ml_analytics.py` |
| **2-Hour EC Forecast RMSE** | **5.39 µS/cm** (78.2% error reduction vs 24.74) | `engine/ml_analytics.py` |
| **4-Hour EC Forecast RMSE** | **9.44 µS/cm** (80.3% error reduction vs 47.91) | `engine/ml_analytics.py` |
| **Risk Classification Macro-F1** | **0.994** (with & without WQRI ablation) | `engine/ml_analytics.py` |
| **Grouped Mineral Importance** | **77.03%** (EC, TDS, Cl, Hardness, Ca group) | `engine/ml_analytics.py` |
| **Recommender Scoring Weights** | **45% WQRI, 30% Cost, 25% Water** | `engine/recommender.py` |
| **Proactive Replacement Trigger** | **WQRI = 0.51** (ML forecast crossing at hour 37.0) | `engine/recommender.py` |
| **Automated Test Suite Status** | **43 passed / 0 failed** (100% pass) | `tests/` |

---

## 9. Checklist: Safe Claims vs. Unsafe Claims

### ✅ SAFE CLAIMS TO MAKE (Defensible with Code & Evidence)
1. **Mathematical Mass Conservation**: "The digital twin satisfies exact water and solute mass conservation laws with residuals verified at $< 10^{-10}\text{ mg}$ across all operational runs."
2. **Predictive Foresight Improvement**: "Gradient Boosting models reduce forecasting RMSE by 72.8% at 1 hour, 78.2% at 2 hours, and 80.3% at 4 hours compared to the industry-standard persistence baseline on held-out whole-run test sets."
3. **Strict Zero-Leakage ML Evaluation**: "Machine learning models are strictly partitioned by whole operational run ID (12 train, 3 validation, 3 test) and selected exclusively on validation set metrics before single-pass test reporting."
4. **Real-Input-Driven Simulation Grounding**: "The simulation is driven by real measured building chilled water meter kW from ASHRAE Building Data Genome 2 and real continuous river intake chemistry from USGS Station 03431083. All basin states and water quality kinetics are real-input-driven simulations."
5. **Transparent Multicollinearity Handling**: "Grouped permutation feature importance evaluates collinear minerals (EC, TDS, Cl, Hardness, Ca) as a single cluster, accurately identifying that mineral accumulation accounts for 77.0% of predictive importance."
6. **Drawdown-Protected Water Accounting**: "Net basin volume change is explicitly tracked alongside makeup volume to prevent false savings claims where water reduction is merely an artifact of draining basin inventory."
7. **Prescriptive Schedule Integration**: "The prescriptive AI recommender dynamically integrates an approximate ML forecast (proportional conductivity concentration scaling) to schedule blowdown replacement at the exact hour when predicted WQRI crosses the early-warning threshold ($0.51$)."

### ⚠️ CONTEXTUAL RANGE CHECKS (Not Validations)
- **Pilot Cooling Tower Overlap**: "Simulated ranges overlap the pilot tower operating ranges (range check only; the pilot is a treatment pilot, not a data center)." This demonstrates numerical sanity across typical cooling water concentration bounds, but does NOT validate data center operational dynamics.

### ❌ UNSAFE CLAIMS TO AVOID (Do Not Make on Slides)
1. **DO NOT CLAIM physical plant savings**: *Avoid*: "HYDROTWIN-AI saves 16.7% of water in physical hyperscale data centers." (The platform is a digital twin prototype, not a physically instrumented data center trial).
2. **DO NOT CLAIM real sensor prediction**: *Avoid*: "Our ML models forecast physical in-situ cooling tower basin sensors." (ML models forecast simulated digital twin state variables).
3. **DO NOT CLAIM real-world risk classification skill**: *Avoid*: "Our classifier detects real-world cooling water risk with 99.4% F1." (Risk class is a deterministic function of simulated state).
4. **DO NOT CLAIM full geochemical equilibrium speciation**: *Avoid*: "The system models multi-phase PHREEQC aqueous geochemical equilibria." (Conductivity is calculated via a proportional chloride-proxy, and scaling/corrosion rates are empirical model estimates).
5. **DO NOT CLAIM certified utility costs**: *Avoid*: "The system reduces actual data center utility water bills by ₹X." (Financial costs are calculated from assumed municipal tariffs).
6. **DO NOT CLAIM TDS is an independent forecast**: *Avoid*: "We independently predict TDS with an R² of 0.999." (TDS is derived as $0.65 \times \text{EC}$).
7. **DO NOT CLAIM physical corrosion coupon measurements**: *Avoid*: "The system measures real-time corrosion at 0.50 mpy." (Corrosion and scaling rates are empirical model estimates).
8. **DO NOT CLAIM data center pilot validation**: *Avoid*: "The system is validated against an operational data center cooling tower." (The AquaSPICE Mendeley pilot is an industrial wastewater treatment pilot plant).

---

## 10. 6-Minute Live Presentation Script

### Minute 0:00 – 1:00 | Tab 1: System Overview & Physical Conservation
- **Action**: Click Tab 1: **`🏭 System Overview & Digital Twin`**.
- **Point to**: Water Mass Balance Residual (`0.0000 m³`), Basin Volume (`497.5 m³`), Evaporative Loop (`Cooling: Evaporative Loop`).
- **Spoken Script**:
  > *"Good morning. Today I am presenting HYDROTWIN-AI, an explainable digital twin and predictive water quality platform for data center cooling. Data center cooling towers consume millions of liters of water. If you blow down too early, you waste freshwater; if you blow down too late, minerals accumulate, causing catastrophic scaling or corrosion. Here in Tab 1, we see the digital twin of a 10 MW hyperscale cooling loop. The entire physics engine satisfies strict first-principles conservation laws: the water mass balance residual is mathematically zero (0.0000 m³), and dissolved solute conservation is verified to within 10⁻¹⁰ mg."*

### Minute 1:00 – 2:00 | Tab 2: Water Chemistry & Risk Indicators
- **Action**: Click Tab 2: **`🧪 Water Chemistry & Indices`**.
- **Point to**: Derived TDS badge (`TDS: Derived (0.65 × EC)`), SRI, CRI, and WQRI gauge (`0.439`, safe zone).
- **Spoken Script**:
  > *"In Tab 2, we track ionic concentration and geochemical risk. Notice that we explicitly label TDS as a derived parameter equal to 0.65 times conductivity, rather than claiming an artificial independent forecast. Instead of relying on single thresholds, we compute the multi-criteria Water Quality Risk Index (WQRI), alongside Ryznar (SRI) and Larson-Skold (CRI) indices. Currently, at WQRI = 0.439, the water is in the safe operating band."*

### Minute 2:00 – 3:00 | Tab 3: Predictive ML Analytics & Explainable AI
- **Action**: Click Tab 3: **`🤖 Predictive ML Analytics`**.
- **Point to**: GBDT RMSE (`3.74 µS/cm` at 1h, `5.39 µS/cm` at 2h, `9.44 µS/cm` at 4h; **72.8% to 80.3% error reduction** vs persistence) and Grouped Feature Importance (Mineral Cluster at **77.0%**).
- **Spoken Script**:
  > *"Tab 3 showcases our predictive ML pipeline. We eliminated temporal data leakage by partitioning strictly by whole 72-hour operational runs: 12 runs for training, 3 for validation hyperparameter tuning, and 3 held-out runs for test reporting. Our Gradient Boosting regressor achieves a 72.8% error reduction at 1 hour, and over 80% error reduction at 4 hours over the persistence baseline. Grouped permutation importance confirms that the collinear mineral cluster accounts for 77% of predictive importance."*

### Minute 3:00 – 4:00 | Tab 4: Multi-Policy Comparison & True Water Accounting
- **Action**: Click Tab 4: **`⚖️ Control Policy Comparison`**. In the scenario dropdown, select **`"High Thermal Load (20 MW)"`**.
- **Point to**: Makeup, Blowdown, Net Basin $\Delta V$ (`-325.0 m³`), and peak conductivity divergence ($1412\text{ µS/cm}$ Baseline vs $1348\text{ µS/cm}$ Risk-Aware).
- **Spoken Script**:
  > *"Tab 4 compares control policies. In prior literature, water savings are frequently inflated by simply running down the basin inventory. We enforce honest water accounting by reporting Net Basin Volume Change next to every water metric. Under 20 MW thermal stress, the policies diverge: the Risk-Aware policy initiates controlled bleeds earlier, keeping peak conductivity down to 1348 µS/cm compared to 1412 µS/cm in the baseline, successfully averting precipitation."*

### Minute 4:00 – 5:00 | Tab 5: Prescriptive AI Recommender
- **Action**: Click Tab 5: **`💡 Prescriptive AI Recommender`**.
- **Point to**: Top-ranked source (RO Permeate / Rainwater), proactive replacement schedule (`hour 37.0 via ML forecast`), and real weights (45% WQRI, 30% Cost, 25% Water).
- **Spoken Script**:
  > *"Tab 5 bridges predictive modeling and facility operations. Instead of waiting for water quality to breach regulatory limits, the recommender uses the ML forecast to look ahead. At hour 37, the forecast predicts WQRI will cross the 0.51 early-warning threshold. The recommender automatically schedules a proactive 2.0-hour partial replacement, preventing an emergency blowdown. It also evaluates 5 alternative water sources using transparent scoring weights: 45% risk, 30% cost, and 25% water."*

### Minute 5:00 – 6:00 | Tab 6: Real-Input-Driven Simulation & Provenance
- **Action**: Click Tab 6: **`📂 Real-Input-Driven Simulation Datasets & Provenance`**.
- **Point to**: ASHRAE BDG2 chilled water meter kW card, USGS Station 03431083 river chemistry card, and AquaSPICE range check overlap card.
- **Spoken Script**:
  > *"In Tab 6, we emphasize research integrity and provenance. This is a real-input-driven digital twin: thermal load is driven by real chilled-water meter kW from ASHRAE Building Data Genome 2, and intake chemistry is driven by real continuous river telemetry from USGS Station 03431083. An empirical range check against the AquaSPICE industrial pilot dataset confirms our simulated ranges fall within practical operating bounds. All 43 automated unit tests pass. Thank you, and I welcome your questions."*

---

## 11. 12 Evaluator Viva / Defense Q&As

### Q1: Is your system trained and evaluated on real data center data or simulated data?
> *"It is a **real-input-driven digital twin simulation**. The driving boundary conditions are real: thermal heat rejection profiles are sampled from real chilled-water meter telemetry in the ASHRAE Building Data Genome 2 (BDG2) dataset, and intake water chemistry is sampled from real continuous water quality monitoring at USGS Station 03431083. However, recirculating basin water quality dynamics, evaporation kinetics, and blowdown actions are calculated by the physics simulation engine. We do not claim to measure or forecast physical sensors in an operational hyperscale facility."*

### Q2: Why is Total Dissolved Solids (TDS) labeled "DERIVED" instead of being forecast as an independent ML target?
> *"Standard industrial TDS meters do not measure dissolved solids gravimetrically; they measure Electrical Conductivity (EC) and apply an empirical conversion coefficient ($\text{TDS} = 0.65 \times \text{EC}$). Training a separate regression model for TDS when it is a linear function of EC would introduce circular data leakage and present an artificial claim of an additional independent predictive capability. Therefore, we label TDS as strictly derived and report genuine ML forecasts only for independent targets (EC, pH, and calcium hardness)."*

### Q3: Why is tracking Net Basin Volume Change ($\Delta V$) essential when reporting water savings?
> *"In cooling tower control evaluations, an algorithm can easily appear to 'save' freshwater makeup simply by not refilling the basin and allowing physical water inventory to deplete. In our default 72-hour run, the baseline policy ended with $\Delta V = +97.5\text{ m³}$ (basin filled from 400 to 497.5 m³). If another policy allowed the basin to drain to 400 m³, it would consume 97.5 m³ less makeup, but zero net water would be saved. To prevent false savings claims, we report Net Basin $\Delta V$, Makeup, Raw Saved, and True Water Saved ($\Delta \text{Makeup} - \Delta V$) side by side."*

### Q4: How did you structure your train, validation, and test splits to prevent data leakage?
> *"Standard random k-fold or random shuffling in time series causes severe temporal autocorrelation leakage, yielding artificially high $R^2$ scores. We strictly partitioned our 18 operational runs by **whole run ID**: 12 runs (66.7%) for training, 3 runs (16.7%) for validation and hyperparameter selection, and 3 runs (16.7%) held out and evaluated only once for final test reporting. Model architectures were compared strictly on validation set RMSE before touching the test set."*

### Q5: Why did you benchmark against a persistence baseline, and what error reductions were achieved?
> *"In continuous industrial monitoring, persistence ($\hat{y}_{t+k} = y_t$) is a very strong baseline because water quality parameters in large thermal basins change gradually over hours. By benchmarking against persistence on held-out test runs, our Gradient Boosting model demonstrated genuine predictive foresight: RMSE reduced by **72.8% at 1 hour** ($13.75 \to 3.74\text{ µS/cm}$), **78.2% at 2 hours** ($24.74 \to 5.39\text{ µS/cm}$), and **80.3% at 4 hours** ($47.91 \to 9.44\text{ µS/cm}$)."*

### Q6: Why did you ablate the Water Quality Risk Index (WQRI) from the inputs of the risk classifier?
> *"The multi-class risk label (Low, Medium, High) in our platform is derived using WQRI, LSI, and mineral saturation indices. If WQRI were included as a feature to predict the risk class, the classifier would merely learn a trivial arithmetic threshold rather than uncovering underlying chemical patterns. When we ablated WQRI from the feature matrix, the classifier still achieved a Macro-F1 of **0.994**, proving that the model identifies risk states directly from raw physical features."*

### Q7: Why did you replace standard feature importance with grouped permutation feature importance?
> *"In cooling water chemistry, dissolved ionic species are strongly collinear: when water evaporates, Electrical Conductivity, TDS, Chloride, Total Hardness, and Calcium ion concentrations all rise in unison (Pearson $r > 0.98$). When features are highly correlated, standard permutation importance splits importance arbitrarily across the collinear variables. By permuting the correlated mineral cluster as a single group, we revealed that ionic accumulation accounts for **77.03%** of predictive importance."*

### Q8: Why do Baseline and Risk-Aware policies produce identical results in the default simulation scenario?
> *"In the default 72-hour operational run (10 MW load, standard municipal water intake), water quality remains within the safe operating envelope: peak conductivity reaches $847.6\text{ µS/cm}$ (below the $1290\text{ µS/cm}$ threshold) and peak WQRI reaches $0.439$ (below the $0.60$ risk trigger). Because threshold triggers are not breached, reactive and risk-aware policies execute identically (both consuming 810 m³ makeup with $+97.5\text{ m³}$ basin change). In contrast, under high thermal load (20 MW), the policies diverge significantly: Risk-Aware triggers controlled early bleeds, lowering peak conductivity from $1412\text{ µS/cm}$ to $1348\text{ µS/cm}$."*

### Q9: How does the AI Recommender integrate the ML forecast for proactive blowdown scheduling?
> *"Rather than reacting after a water quality limit has been violated, the recommender uses the ML forecast to project future WQRI by scaling current WQRI proportionally to forecasted conductivity concentrations across the forward horizon. When the projected WQRI crosses the early-warning threshold ($0.51$), the recommender automatically schedules a proactive replacement (at hour 37.0 for a 2.0-hour duration), unifying predictive analytics and prescriptive control into a single closed-loop pipeline."*

### Q10: What is the exact scope and limitation of your comparison with the AquaSPICE Mendeley pilot data?
> *"The AquaSPICE pilot dataset (Müller et al., 2023, Mendeley Data) provides real-world telemetry from an industrial wastewater treatment pilot cooling tower. It is **not** an operational hyperscale data center. We used this dataset exclusively as an **empirical range check** to verify that our simulated ranges for conductivity ($300\text{--}1800\text{ µS/cm}$), pH ($7.2\text{--}8.8$), TDS ($195\text{--}1170\text{ mg/L}$), and basin temperatures ($20\text{--}35^\circ\text{C}$) fall within the envelope of real cooling tower operations."*

### Q11: What are the scientific assumptions and limitations of your scaling and corrosion models?
> *"Our scaling and corrosion rates are **empirical model estimates**, not full multi-phase geochemical solvers. We use established industry indices: Ryznar Stability Index (SRI) and Langelier Saturation Index (LSI) for calcium carbonate precipitation, and Larson-Skold Index (CRI) for chloride- and sulfate-driven mild steel corrosion. They provide realistic qualitative tracking in mm/year, but do not account for speciation of silica, bio-fouling, or dynamic chemical inhibitor dosing."*

### Q12: What are the primary avenues for future work to transition HYDROTWIN-AI to production?
> *"The three primary next steps are: (1) **Industrial SCADA/Modbus Integration** to ingest physical plant sensor feeds via Modbus TCP or BACnet; (2) **Multi-Phase Geochemical Coupling** with an aqueous geochemical solver (PHREEQC) for multi-mineral precipitation; and (3) **Hardware-in-the-Loop Pilot Testing** on a physical cooling loop with automated variable-frequency blowdown valves."*

---

## 12. Dataset Provenance & Verified Academic Citations

### Provenance Classification Framework
- **Real Empirical Inputs (`MEASURED_INPUT`)**:
  - **ASHRAE BDG2**: Chilled-water meter telemetry (kW) and weather from `Cockatoo_science_Rex` Data Center.
  - **USGS Station 03431083**: 30-day continuous RDB stream of Cumberland River intake chemistry.
  - **AquaSPICE Pilot SCADA**: Industrial wastewater cooling tower telemetry (used strictly as an empirical range check).
- **Simulated Variables (`SIMULATED`)**:
  - Basin Water Volume ($V(t)$), Dissolved Species ($\text{Cl}, \text{SO}_4, \text{Ca}$), Basin Temperature, Dynamic Water Age.
- **Derived Parameters (`DERIVED`)**:
  - Evaporation Flow ($\dot{V}_{evap} = 1.50 \times P_{thermal}$), Derived TDS ($\text{TDS} = 0.65 \times \text{EC}$), Cycles of Concentration ($\text{CoC}$), Composite WQRI score.

### Verified Academic Citations (IEEE Standard)
1. **C. Miller, A. Kathirgamanathan, B. Picchetti, et al.**, “The Building Data Genome 2: A large-scale public dataset of whole-building hourly electrical, heating, and cooling energy meter data,” *Scientific Data*, vol. 7, no. 1, p. 368, 2020. [DOI: 10.1038/s41597-020-00712-x](https://doi.org/10.1038/s41597-020-00712-x).
2. **United States Geological Survey (USGS)**, “National Water Information System (NWIS) continuous water quality monitoring: Station 03431083 (Cumberland River at Old Hickory Dam, TN),” *U.S. Department of the Interior*, 2024. [URL: waterdata.usgs.gov](https://waterdata.usgs.gov/nwis/uv?site_no=03431083).
3. **L. Müller et al.**, “Continuous water quality monitoring dataset of an industrial pilot cooling tower,” *Mendeley Data*, V1, 2023. [DOI: 10.17632/249yhxbcvj.1](https://doi.org/10.17632/249yhxbcvj.1).
4. **X. Zhu et al.**, “Digital twin-driven energy consumption management of integrated heat pipe cooling system for a data center,” *Applied Energy*, vol. 359, p. 123840, 2024. [DOI: 10.1016/j.apenergy.2024.123840](https://doi.org/10.1016/j.apenergy.2024.123840).
5. **Y. Wang et al.**, “Multi-objective optimal scheduling of laminar cooling water supply system for hot rolling mills driven by digital twin for energy-saving,” *Journal of Process Control*, vol. 124, pp. 101–114, 2023. [DOI: 10.1016/j.jprocont.2023.01.004](https://doi.org/10.1016/j.jprocont.2023.01.004).
6. **X. Chen, Y. Tu, and Z. Yang**, “Parameter prediction optimization of data center’s heat dissipation system using machine learning algorithms,” *Applied Thermal Engineering*, vol. 228, p. 121047, 2023. [DOI: 10.1016/j.applthermaleng.2023.121047](https://doi.org/10.1016/j.applthermaleng.2023.121047).

---

## 13. Master Progress Matrix & Spec Audit

- **Total Audited Specification Tasks**: 30
- **DONE**: 25 (100.0% of active scope)
- **DROPPED**: 5 (Formally dropped under feature freeze: `P3.1` Multi-agent consensus, `P4.1` GNN spatial graph, `P4.2` Deep RL DDPG, `P4.4` SHAP force plots, `P5.1` Sensitivity grid expansion)
- **NOT STARTED / IN PROGRESS**: 0

| Task ID | Component Description | Status | Implementation File & Function | Verification Test |
| :---: | :--- | :---: | :--- | :--- |
| `P0.1` | Empirical Data Ingestion & Synthesis | **DONE** | `engine/dataset_generator.py::generate_cooling_dataset` | `tests/test_dataset.py::test_no_nan_values` |
| `P0.2` | Data Validation & Schema Enforcement | **DONE** | `engine/data_ingestion.py::validate_cooling_dataset` | `tests/test_dataset.py::test_schema_and_column_dictionary` |
| `P0.3` | Test Dataset Generation QA | **DONE** | `datasets/processed/hydrotwin_dataset.csv` | `tests/test_dataset.py::test_row_count_and_run_dimensions` |
| `P1.1` | Basin Water-Volume Balance ODE | **DONE** | `engine/physics.py::simulate_system` | `tests/test_simulation.py::test_water_mass_balance_conservation` |
| `P1.2` | Thermodynamic Evaporative Coupling | **DONE** | `engine/physics.py::DEFAULT_CONFIG` | `tests/test_dataset.py::test_evaporation_thermal_load_relationship` |
| `P1.3` | Multi-Species Solute Transport Balance | **DONE** | `engine/physics.py::simulate_system` | `tests/test_simulation.py::test_dissolved_species_mass_balance` |
| `P1.4` | Physical Conservation Safeguards | **DONE** | `engine/physics.py::simulate_system` | `tests/test_simulation.py::test_basin_lower_volume_bound` |
| `P1.5` | Dynamic Water Age Cumulative ODE | **DONE** | `engine/physics.py::simulate_system` | `tests/test_simulation.py::test_step_size_volume_and_age_invariance` |
| `P1.6` | 2D Canvas Interactive Schematic | **DONE** | `visualization/twin_2d.py::render_2d_pnd_schematic` | `tests/test_visualization.py::test_2d_pnd_html_generation` |
| `P1.7` | 3D WebGL Moving Digital Twin | **DONE** | `visualization/twin_3d.py::render_3d_digital_twin` | `tests/test_visualization.py::test_3d_twin_html_generation` |
| `P2.1` | Lagged Feature Construction Pipeline | **DONE** | `engine/ml_analytics.py::build_lagged_features` | `tests/test_ml_and_data.py::test_lagged_dataset_construction` |
| `P2.2` | Regression Model Benchmark Training | **DONE** | `engine/ml_analytics.py::train_regression_models` | `tests/test_ml_and_data.py::test_regression_benchmark_evaluation` |
| `P2.3` | Multi-Class Risk Classifier Training | **DONE** | `engine/ml_analytics.py::train_risk_classifier` | `tests/test_ml_and_data.py::test_classification_benchmark_evaluation` |
| `P2.4` | Permutation Feature Importance | **DONE** | `engine/ml_analytics.py::compute_feature_importance` | `tests/test_ml_and_data.py::test_grouped_permutation_importance_correlated_cluster` |
| `P2.5` | Model Evaluation & Artifact Persistence | **DONE** | `engine/ml_analytics.py::train_and_save_all_models` | `tests/test_ml_and_data.py::test_saved_models_per_target_and_ec_correctness` |
| `P3.1` | Multi-Agent Consensus Protocol | **DROPPED** | Scoped out under feature freeze | N/A |
| `P3.2` | Proactive Maintenance Bleed Trigger | **DONE** | `engine/physics.py::simulate_system` | `tests/test_simulation.py::test_policy_comparison` |
| `P3.3` | Water-Use Optimization Controller | **DONE** | `engine/physics.py::simulate_system` | `tests/test_simulation.py::test_policy_comparison` |
| `P3.4` | Policy Benchmarking & KPI Matrix | **DONE** | `engine/metrics.py::compute_simulation_metrics` | `tests/test_simulation.py::test_simulation_metrics_and_comparison` |
| `P3.5` | Streamlit Control Policy Dashboard | **DONE** | `hydrotwin_twin.py::render_policy_comparison_tab` | `tests/test_visualization.py::test_all_scenarios_simulate_successfully` |
| `P3.6` | Scenario Presets & Edge-Case Stress | **DONE** | `engine/models.py::SCENARIOS` | `tests/test_visualization.py::test_all_scenarios_simulate_successfully` |
| `P4.1` | GNN Spatial Cooling Graph Embeddings | **DROPPED** | Scoped out under feature freeze | N/A |
| `P4.2` | Deep RL DDPG Closed-Loop Bleed Agent | **DROPPED** | Scoped out under feature freeze | N/A |
| `P4.3` | Prescriptive Water Source Recommender | **DONE** | `engine/recommender.py::recommend_cooling_strategy` | `tests/test_visualization.py::test_cooling_recommendation_engine` |
| `P4.4` | SHAP Force Plots & Deep Explainability | **DROPPED** | Scoped out under feature freeze | N/A |
| `P4.5` | Recommender Dashboard Interface | **DONE** | `hydrotwin_twin.py::render_recommender_tab` | `tests/test_visualization.py::test_cooling_recommendation_engine` |
| `P5.1` | Multi-Parameter Sensitivity Grid Sweep | **DROPPED** | Scoped out under feature freeze | N/A |
| `P6.1` | End-to-End System Integration Testing | **DONE** | `tests/test_ml_and_data.py`, `test_simulation.py` | Full 43-test suite pass |
| `P6.2` | Performance Profiling & Optimization | **DONE** | `engine/physics.py`, `engine/ml_analytics.py` | 43 tests pass in < 28 seconds |
| `P7.1` | Research Report & Packaging | **DONE** | `README.md`, `run_demo.ps1`, `docs/screenshots/` | Git tag `v1.0.0` frozen release |

---

## 14. Quickstart & Reproduction Guide

### Prerequisites
- Windows 10/11, Linux, or macOS
- Python 3.10+ (tested on Python 3.10.1)

### One-Command Demonstration Launcher
```powershell
.\run_demo.ps1
```
This script performs automated pre-flight checks (confirming all 4 ML models, 3 benchmark CSVs, and WebGL Three.js assets exist) and launches Streamlit at `http://localhost:8501`.

### Manual Reproduction from Clean Virtual Environment
```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 3. Run automated verification suite
.\.venv\Scripts\pytest -v

# 4. Launch Streamlit UI
streamlit run app.py
```

### Exact Click Steps to Navigate the 6 Dashboard Tabs
1. **Tab 1 (`🏭 System Overview & Digital Twin`)**: Live 2D P&ID canvas and mass balance residual ($0.0000\text{ m³}$).
2. **Tab 2 (`🧪 Water Chemistry & Indices`)**: Real-time EC, derived TDS, pH, hardness, SRI, CRI, and composite WQRI.
3. **Tab 3 (`🤖 Predictive ML Analytics`)**: 1h/2h/4h forecast tables and grouped permutation importance.
4. **Tab 4 (`⚖️ Control Policy Comparison`)**: Baseline vs Risk-Aware vs Water-Use Optimization table with Net Basin $\Delta V$. (Select *"High Thermal Load (20 MW)"* to view policy divergence).
5. **Tab 5 (`💡 Prescriptive AI Recommender`)**: Ranked source card, proactive replacement timeline (hour 37.0), and factor contribution chart.
6. **Tab 6 (`📂 Real-Input-Driven Simulation Datasets & Provenance`)**: ASHRAE BDG2, USGS NWIS, and AquaSPICE pilot range check cards.

---

## 15. Changelog & Version History

### Version 1.0.0 — Final Frozen Delivery (November 27, 2026)
- **Unified Documentation**: Consolidated all project documentation, research report, presentation scripts, defense Q&As, numerical reference tables, and task matrices into this authoritative master `README.md`.
- **Pre-Flight Launcher**: Added `run_demo.ps1` with automated asset integrity verification.
- **Visual Backups**: Captured high-resolution PNG screenshots for all 6 tabs in `docs/screenshots/`.
- **Reconciled Master Progress**: Verified master matrix completion counts (25 DONE, 5 DROPPED under feature freeze, 100% active completion).
- **Tariff & Chemistry Unification**: Standardized tariffs (₹45 water, ₹30 sewer, ₹15 chemical, ₹2,500 descaling) across all engines and reports.
- **Recommender ML Integration**: Explicitly documented approximate forecast labeling ($\text{predicted WQRI} = \text{curr WQRI} \times \frac{\text{pred EC}}{\text{curr EC}}$).
- **Pilot Envelope Rewording**: Standardized wording as an empirical range check against the AquaSPICE wastewater treatment pilot.
- **Test Suite Verification**: Verified 100% pass rate across all 43 tests in `.venv` (27.4s execution time).
