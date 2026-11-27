# HYDROTWIN-AI — Water-Quality-Aware Digital Twin for Data-Center Cooling Management

An advanced, presentation-ready scientific digital-twin research prototype combining **physical mass-balance simulation**, **predictive machine learning (Random Forest, Gradient Boosting)**, **explainable AI (XAI)**, **multi-objective water conservation control**, and an **interactive moving 3D/2D digital twin**.

---

## 🌟 Key Features & Research Modules

### 1. Dual-Engine Moving Digital Twin (3D WebGL & 2D Canvas)
- **3D Industrial Twin (Three.js WebGL)**:
  - Recirculating cooling-water basin with dynamic water level, wave shaders, and risk-reactive coloring.
  - Server hall thermal load dissipation section with dynamic heat flux indicators.
  - Induced-draft cooling towers with high-speed spinning fans and dynamic vertical vapor plume particle systems directly linked to thermal evaporation flow ($m^3/h$).
  - Animated fluid pipelines with particle streams whose velocity is strictly proportional to simulated flow rates. Zero flow halts particles.
  - Actuator valves with visual status beacons (FCV-101 makeup valve, BDV-201 blowdown bleed valve).
  - OrbitControls: Orbit, zoom, pan, camera reset, and 1-click viewpoint presets.
  - Telemetry HUD displaying pH, TDS, Hardness, SRI, CRI, Cooling Efficiency, and real Water Age.
- **2D Engineering Process View (P&ID Schematic Fallback)**:
  - Native HTML5 Canvas schematic operating 100% offline with zero external dependencies.
  - Flow pulses, dynamic tank levels, ISO valve states, digital sensor readouts (pH, TDS, Hardness, SRI, CRI, mmol/L ionic concentrations, real Water Age).
  - Seamless switching between 3D and 2D views with zero state loss.

### 2. Physical & Chemical Simulation Engine
- **Basin Water-Volume Balance**: Continuous mass conservation accounting for makeup inflow, blowdown bleed, and thermal evaporation.
- **Thermodynamic Evaporative Coupling**: Explicitly derived from water latent heat of vaporization ($\alpha \approx 1.50 \text{ m}^3/(\text{MW}\cdot\text{h})$).
- **Individual Dissolved-Species Mass Balances**: Conservation of non-volatile salts (Chloride, Sulfate, Calcium). Evaporation removes pure vapor; makeup adds salts; blowdown purges salts.
- **Unit Conventions**: Cl⁻, SO₄²⁻, and Ca²⁺ concentrations are represented in **mmol/L** ($0.711\text{ mmol/L Cl} \approx 25.2\text{ mg/L}$, $0.479\text{ mmol/L SO4} \approx 46.0\text{ mg/L}$, $0.505\text{ mmol/L Ca} \approx 20.2\text{ mg/L}$).
- **Derived TDS**: Total Dissolved Solids is strictly derived as $\text{TDS} = 0.65 \times \text{EC}$.
- **Zero Numerical Residual Drift**: Water volume residual verified at $0.0000\text{ m³}$; dissolved-species residuals verified at $< 10^{-10} \text{ mg}$.
- **Step-Size Invariance**: Basin volume variation $\le 0.0000\text{ m³}$ across 1, 5, and 15-minute integration steps; 24h water age difference $0.07\%\text{--}0.13\%$ ($< 2.0\%$).

### 3. Predictive Machine Learning & Explainable AI (XAI)
- **Multi-Step Forward Forecasting**:
  - Predicts future Electrical Conductivity (EC), pH, and Hardness across 1.0h, 2.0h, and 4.0h horizons.
  - Gradient Boosting achieves **72.8%** (1h), **78.2%** (2h), and **80.3%** (4h) RMSE reductions over persistence baselines.
- **Strict Leak-Free Partitioning**: Evaluated on held-out simulation trajectories partitioned strictly by whole `run_id` (12 train runs, 3 validation runs, 3 test runs).
- **Grouped Permutation Feature Importance**: Collinear mineral features (EC, TDS, Cl, Hardness, Ca) evaluated as a single group, accounting for **77.0%** of predictive importance.
- **Ablation-Tested Risk Classification**: Evaluated with and without `WQRI_provisional` input features (Random Forest Macro-F1 = 0.994).

### 4. Control Policy Benchmarking & Drawdown Accounting
- **Three Primary Control Policies**:
  1. *Baseline*: Traditional EC-threshold hysteresis controller.
  2. *Risk-Aware*: Multi-objective controller evaluating conductivity and provisional composite WQRI.
  3. *Water-Use Optimization*: Dynamic conservation throttling operating safely near high-concentration limits.
- **Drawdown-Protected Water Savings**:
  - Basin volume change ($\Delta V = V_{final} - V_{initial}$) is reported directly alongside freshwater makeup.
  - $\text{True Water Saved} = (\text{Makeup}_{base} - \text{Makeup}_{policy}) + (\Delta V_{policy} - \Delta V_{base})$, ensuring basin depletion is never counted as water savings.

### 5. Prescriptive AI Recommender
- **Multi-Objective Source Ranking**: Evaluates 5 makeup water sources using real scoring weights (45% WQRI Risk, 30% Cost, 25% Freshwater Conservation).
- **ML Forecast Integration**: Schedules preventive blowdown replacement at the exact hour when predicted WQRI crosses the early-warning threshold ($0.51$).
- **Transparent Factor Attribution**: Explains recommendations via quantitative factor contributions.

### 6. The 6 Dashboard Tabs
The Streamlit research dashboard consists of exactly 6 structured tabs:
1. **Digital Twin & Telemetry**: 3D Three.js WebGL and 2D Canvas P&ID views with live sensor readouts and synchronized playback.
2. **Water Chemistry & Thermodynamics**: Physical time series for pH, TDS, Hardness, mmol/L ionic concentrations, SRI, CRI, LSI, and WQRI risk band.
3. **Predictive Analytics & Explainable AI (XAI)**: Multi-horizon regression benchmarks (1h, 2h, 4h), grouped permutation importance, and risk classification.
4. **Control Strategy & Multi-Policy Benchmark**: Side-by-side policy comparison with evaluation table reporting cooling efficiency, makeup, net basin $\Delta V$, true water saved, model estimates of scaling/corrosion, and assumed tariff costs.
5. **Prescriptive AI Recommender**: Multi-objective water source ranking, ML proactive replacement schedule, and factor attribution.
6. **Dataset Provenance Explorer**: Raw empirical driving data viewer and scientific column provenance dictionary.

---

## 🚀 Quickstart & Clean Environment Reproduction

Follow these exact steps to set up and run the digital twin from a clean virtual environment:

### 1. Create and Activate Virtual Environment
```powershell
# Navigate to the project root
cd c:\Users\Admin\OneDrive\Desktop\hydrotwin_ai

# Create clean virtual environment
python -m venv .venv

# Activate virtual environment (Windows PowerShell)
.\.venv\Scripts\Activate.ps1
```

### 2. Install Dependencies
```powershell
# Upgrade pip and install all project dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Run Automated Tests
```powershell
# Execute the full 43-test verification suite
.\.venv\Scripts\pytest -v
```
*Expected result: 43 passed in ~33 seconds (0 failures, 0 errors).*

### 4. Launch the Research Dashboard
```powershell
# Launch Streamlit Research Dashboard
streamlit run app.py
```
*(Or directly: `streamlit run hydrotwin_twin.py`)*

The application opens automatically at `http://localhost:8501`.

---

## 📁 Repository Structure

```
hydrotwin_ai/
├── app.py                       # Application entry point
├── hydrotwin_twin.py            # Main Streamlit Research Dashboard (6 interactive tabs)
├── requirements.txt             # Project dependencies (Streamlit, Scikit-learn, Plotly, Pandas, etc.)
├── pytest.ini                   # Pytest configuration
├── PROGRESS.md                  # 30-item master spec audit with table-computed counts
├── RESEARCH_REPORT.md           # Full academic research report with IEEE citations
├── FINAL_NUMBERS.md             # Slide deck figures, source file citations, safe/unsafe claims
├── column_dictionary.csv        # Column provenance dictionary (MEASURED, DERIVED, SIMULATED, ASSUMED)
├── engine/                      # Core computational engine
│   ├── physics.py               # Mass balances, latent heat evaporation, species kinetics
│   ├── models.py                # Water source profiles & default configuration
│   ├── metrics.py               # KPI tracking, 3-policy comparison, drawdown accounting
│   ├── recommender.py           # Prescriptive AI optimization with ML schedule integration
│   ├── scenarios.py             # 6 standardized data-center operational stress regimes
│   ├── real_dataset_builder.py  # Builds 18-run empirical research dataset from BDG2 + USGS
│   ├── data_ingestion.py        # CSV schema validation & boundary checking
│   └── ml_analytics.py          # Predictive ML (1h/2h/4h), grouped permutation XAI, model persistence
├── visualization/               # Digital twin rendering components
│   ├── twin_3d.py               # Three.js WebGL moving 3D digital twin
│   └── twin_2d.py               # HTML5 Canvas 2D P&ID engineering schematic
├── assets/                      # Offline rendering and export assets
│   ├── three.min.js             # Local Three.js WebGL engine (100% offline)
│   ├── OrbitControls.js         # Camera navigation controls
│   ├── trained_models/          # Serialized models (best_ec_regressor, best_risk_classifier, etc.)
│   └── data_exports/            # Pre-generated CSV exports & telemetry data
├── docs/                        # Research documentation & benchmark reports
│   ├── results_table.csv        # Comprehensive 21-regime evaluation results across policies & scenarios
│   ├── ml_benchmark_results.md  # Multi-horizon forecasting & XAI benchmark results
│   └── mendeley_validation_comparison.md # Empirical pilot tower envelope check
└── tests/                       # Automated test suite (43 unit tests)
    ├── test_dataset.py          # Dataset QA, schema, balances, bounds, random grep (9 tests)
    ├── test_ml_and_data.py      # ML holdout metrics, leakage safeguards, grouped XAI, schema (18 tests)
    ├── test_simulation.py       # Physics mass balances, step invariance, policy comparison (9 tests)
    └── test_visualization.py    # 2D/3D rendering, scenarios, recommender weights & ML schedule (7 tests)
```

---

## 🔬 Scientific Disclaimers & Provenance

1. **Illustrative Proxies**: Electrical conductivity (EC) is modeled as an illustrative proportional chloride-proxy. In physical water systems, conductivity depends on multi-ion speciation, temperature, and ionic strength.
2. **Provisional Risk Index**: The Water Quality Risk Index (WQRI) is an engineering composite risk proxy and does not constitute a legally binding regulatory score.
3. **Model Estimates**: Scaling and corrosion rates are empirical model estimates derived from LSI/Puckorius and Larson-Skold formulations, not physical coupon measurements.
4. **Assumed Tariffs**: Economic costs reflect assumed municipal tariffs (₹36/m³ water, ₹45/m³ sewer, ₹15/m³ chemical, ₹12k descaling), not certified utility bills.
5. **Simulated State vs. Empirical Inputs**: Machine learning models forecast simulated physical states driven by empirical data-center thermal power (BDG2) and river intake chemistry (USGS).
