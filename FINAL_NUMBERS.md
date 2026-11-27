# HYDROTWIN-AI: Master Numbers Reference for Presentation Slides

Last Updated: November 27, 2026  
Purpose: Authoritative reference containing every numerical figure for presentation slide decks, technical briefs, and research defenses. Every figure cites its exact source code file, function, and exported artifact. Includes a strict checklist of **Safe Claims** and **Unsafe Claims**.

---

## 1. Quick Reference: Slide Deck Highlights

| Key Result / Metric | Exact Figure | Source File | Function / Artifact |
| :--- | :---: | :--- | :--- |
| **Total Empirical Operational Runs** | **18 runs** | [engine/real_dataset_builder.py](file:///c:/Users/Admin/OneDrive/Desktop/hydrotwin_ai/engine/real_dataset_builder.py#L38) | `build_real_driving_dataset()` |
| **Driving Dataset Size** | **2,610 intervals** (18 runs × 145 steps) | [datasets/processed/hydrotwin_dataset.csv](file:///c:/Users/Admin/OneDrive/Desktop/hydrotwin_ai/datasets/processed/hydrotwin_dataset.csv) | `tests/test_dataset.py::test_row_count_and_run_dimensions` |
| **Run Duration & Resolution** | **72.0 h** ($\Delta t = 0.5\text{ h}$) | [engine/physics.py](file:///c:/Users/Admin/OneDrive/Desktop/hydrotwin_ai/engine/physics.py#L312) | `DEFAULT_CONFIG` |
| **Basin Storage Capacity** | **500.0 m³** (Nominal $400.0\text{ m³}$, Floor $50.0\text{ m³}$) | [engine/physics.py](file:///c:/Users/Admin/OneDrive/Desktop/hydrotwin_ai/engine/physics.py#L313) | `simulate_system()` |
| **Evaporation Coupling ($\alpha$)** | **1.50 m³/(MW·h)** | [engine/physics.py](file:///c:/Users/Admin/OneDrive/Desktop/hydrotwin_ai/engine/physics.py#L315) | `tests/test_dataset.py::test_evaporation_thermal_load_relationship` |
| **Water Mass Balance Residual** | **0.0000 m³** (Machine precision) | [engine/physics.py](file:///c:/Users/Admin/OneDrive/Desktop/hydrotwin_ai/engine/physics.py#L605) | `tests/test_simulation.py::test_water_mass_balance_conservation` |
| **Solute Mass Balance Residual** | **$< 10^{-10}\text{ mg}$** (Cl⁻, SO₄²⁻, Ca²⁺) | [engine/physics.py](file:///c:/Users/Admin/OneDrive/Desktop/hydrotwin_ai/engine/physics.py#L620) | `tests/test_simulation.py::test_dissolved_species_mass_balance` |
| **Step-Size Volume Invariance** | **0.0000 m³ difference** across 1, 5, 15m steps | [engine/physics.py](file:///c:/Users/Admin/OneDrive/Desktop/hydrotwin_ai/engine/physics.py#L585) | `tests/test_simulation.py::test_step_size_volume_and_age_invariance` |
| **Step-Size Water Age Invariance** | **0.07% to 0.13% difference** ($< 2.0\%$) | [engine/physics.py](file:///c:/Users/Admin/OneDrive/Desktop/hydrotwin_ai/engine/physics.py#L590) | `tests/test_simulation.py::test_step_size_volume_and_age_invariance` |
| **Mendeley Pilot Envelope Overlap** | **100.0% overlap** (EC, pH, TDS, Temp) | [docs/mendeley_validation_comparison.md](file:///c:/Users/Admin/OneDrive/Desktop/hydrotwin_ai/docs/mendeley_validation_comparison.md#L18) | `tests/test_ml_and_data.py::test_empirical_pilot_cooling_tower_validation` |
| **Train / Val / Test Partition** | **12 / 3 / 3 runs** (66.7% / 16.7% / 16.7%) | [engine/ml_analytics.py](file:///c:/Users/Admin/OneDrive/Desktop/hydrotwin_ai/engine/ml_analytics.py#L110) | `tests/test_ml_and_data.py::test_train_val_test_split_by_whole_run_and_validation_selection` |
| **1-Hour EC Forecast RMSE** | **3.74 µS/cm** (72.8% error reduction vs 13.75) | [docs/ml_benchmark_results.md](file:///c:/Users/Admin/OneDrive/Desktop/hydrotwin_ai/docs/ml_benchmark_results.md#L19) | `tests/test_ml_and_data.py::test_forecast_horizons_policy_balance_and_loro_cv` |
| **2-Hour EC Forecast RMSE** | **5.39 µS/cm** (78.2% error reduction vs 24.74) | [docs/ml_benchmark_results.md](file:///c:/Users/Admin/OneDrive/Desktop/hydrotwin_ai/docs/ml_benchmark_results.md#L23) | `tests/test_ml_and_data.py::test_forecast_horizons_policy_balance_and_loro_cv` |
| **4-Hour EC Forecast RMSE** | **9.44 µS/cm** (80.3% error reduction vs 47.91) | [docs/ml_benchmark_results.md](file:///c:/Users/Admin/OneDrive/Desktop/hydrotwin_ai/docs/ml_benchmark_results.md#L27) | `tests/test_ml_and_data.py::test_forecast_horizons_policy_balance_and_loro_cv` |
| **Risk Classification Macro-F1** | **0.994** (with & without WQRI ablation) | [docs/ml_benchmark_results.md](file:///c:/Users/Admin/OneDrive/Desktop/hydrotwin_ai/docs/ml_benchmark_results.md#L53) | `tests/test_ml_and_data.py::test_tds_derived_and_risk_classifier_wqri_ablation` |
| **Grouped Mineral Importance** | **77.03%** (EC, TDS, Cl, Hardness, Ca group) | [docs/ml_benchmark_results.md](file:///c:/Users/Admin/OneDrive/Desktop/hydrotwin_ai/docs/ml_benchmark_results.md#L63) | `tests/test_ml_and_data.py::test_grouped_permutation_importance_correlated_cluster` |
| **Recommender Scoring Weights** | **45% WQRI, 30% Cost, 25% Water** | [engine/recommender.py](file:///c:/Users/Admin/OneDrive/Desktop/hydrotwin_ai/engine/recommender.py#L340) | `tests/test_visualization.py::test_factor_chart_uses_real_scoring_weights` |
| **Proactive Replacement Trigger** | **WQRI = 0.51** (ML forecast crossing) | [engine/recommender.py](file:///c:/Users/Admin/OneDrive/Desktop/hydrotwin_ai/engine/recommender.py#L248) | `tests/test_visualization.py::test_recommender_uses_ml_forecast_for_replacement_schedule` |
| **Automated Test Suite Status** | **43 passed / 0 failed** (100% pass) | [tests/](file:///c:/Users/Admin/OneDrive/Desktop/hydrotwin_ai/tests/) | `.venv/Scripts/pytest -v` |

---

## 2. Predictive Machine Learning Detailed Figures

Source: [engine/ml_analytics.py](file:///c:/Users/Admin/OneDrive/Desktop/hydrotwin_ai/engine/ml_analytics.py) and [docs/ml_benchmark_results.md](file:///c:/Users/Admin/OneDrive/Desktop/hydrotwin_ai/docs/ml_benchmark_results.md)

### Multi-Horizon Forward Forecasting (Test Partition: 432 held-out samples)
- **1-Hour Horizon ($k=2$ steps)**:
  - Persistence Baseline: $\text{MAE} = 12.01\text{ µS/cm}$, $\text{RMSE} = 13.75\text{ µS/cm}$, $R^2 = 0.9964$
  - Ridge Regression: $\text{MAE} = 5.40\text{ µS/cm}$, $\text{RMSE} = 6.87\text{ µS/cm}$, $R^2 = 0.9991$
  - Random Forest: $\text{MAE} = 3.45\text{ µS/cm}$, $\text{RMSE} = 5.33\text{ µS/cm}$, $R^2 = 0.9995$
  - **Gradient Boosting (Selected)**: $\text{MAE} = \mathbf{2.38}\text{ µS/cm}$, $\text{RMSE} = \mathbf{3.74}\text{ µS/cm}$, $R^2 = \mathbf{0.9997}$ (**72.8% RMSE reduction**)
- **2-Hour Horizon ($k=4$ steps)**:
  - Persistence Baseline: $\text{MAE} = 22.37\text{ µS/cm}$, $\text{RMSE} = 24.74\text{ µS/cm}$, $R^2 = 0.9880$
  - Ridge Regression: $\text{MAE} = 6.38\text{ µS/cm}$, $\text{RMSE} = 10.00\text{ µS/cm}$, $R^2 = 0.9980$
  - Random Forest: $\text{MAE} = 4.15\text{ µS/cm}$, $\text{RMSE} = 6.24\text{ µS/cm}$, $R^2 = 0.9992$
  - **Gradient Boosting (Selected)**: $\text{MAE} = \mathbf{3.74}\text{ µS/cm}$, $\text{RMSE} = \mathbf{5.39}\text{ µS/cm}$, $R^2 = \mathbf{0.9994}$ (**78.2% RMSE reduction**)
- **4-Hour Horizon ($k=8$ steps)**:
  - Persistence Baseline: $\text{MAE} = 44.53\text{ µS/cm}$, $\text{RMSE} = 47.91\text{ µS/cm}$, $R^2 = 0.9526$
  - Ridge Regression: $\text{MAE} = 11.53\text{ µS/cm}$, $\text{RMSE} = 22.06\text{ µS/cm}$, $R^2 = 0.9900$
  - Random Forest: $\text{MAE} = 7.07\text{ µS/cm}$, $\text{RMSE} = 9.97\text{ µS/cm}$, $R^2 = 0.9979$
  - **Gradient Boosting (Selected)**: $\text{MAE} = \mathbf{6.61}\text{ µS/cm}$, $\text{RMSE} = \mathbf{9.44}\text{ µS/cm}$, $R^2 = \mathbf{0.9982}$ (**80.3% RMSE reduction**)

### Independent vs. Derived Model Verification
- `best_ec_regressor.joblib`: Predicts future electrical conductivity ($\approx 362\text{ µS/cm}$ nominal test point).
- `best_ph_regressor.joblib`: Predicts future basin pH ($\text{RMSE} = 0.0032$, $R^2 = 0.9993$).
- `best_hardness_regressor.joblib`: Predicts future total hardness ($\text{RMSE} = 1.77\text{ mg/L}$, $R^2 = 0.9994$).
- **Derived TDS**: $\text{TDS} = 0.65 \times \text{EC}$ strictly derived; not independently regressed.

### Grouped Permutation Feature Importance Ranking
1. **Correlated Mineral Group (EC, TDS, Cl, Hardness, Ca)**: **77.03%**
2. Sulfate Concentration ($SO_4$): **8.17%**
3. Basin Water pH: **6.00%**
4. Cycles of Concentration (CoC): **3.06%**
5. Blowdown Flow Rate: **2.62%**
6. Basin Water Temperature: **1.09%**
7. Basin Water Inventory ($V$): **0.80%**
8. Evaporation Flow Rate: **0.61%**
9. Thermal Rejection Load: **0.57%**
10. Makeup Water Inflow: **0.05%**

---

## 3. Control Policy Evaluation Figures

Source: [docs/results_table.csv](file:///c:/Users/Admin/OneDrive/Desktop/hydrotwin_ai/docs/results_table.csv) and [assets/data_exports/control_policy_comparison_standard.csv](file:///c:/Users/Admin/OneDrive/Desktop/hydrotwin_ai/assets/data_exports/control_policy_comparison_standard.csv)

### Standard Operation Regime (72.0 h, 10.0 MW Thermal Load)
- **Baseline Policy**:
  - Freshwater Makeup: **810.0 m³**
  - Blowdown Bleed: **0.0 m³**
  - Net Basin Volume Change ($\Delta V$): **+97.5 m³** ($400.0 \to 497.5\text{ m³}$)
  - True Water Saved: **0.0 m³**
  - Peak Conductivity: **847.6 µS/cm** (did not reach $1290\text{ µS/cm}$ setpoint)
  - Peak WQRI: **0.439** (safe, below 0.60 trigger)
  - Cooling Efficiency: **94.6%**
  - Operating Cost: **₹48,600** (tariffs: ₹45.00/m³ water, ₹15.00/m³ chemical; 810 m³ × ₹60/m³ = ₹48,600)
  - Operating Compliance: **100.0%**
- **Risk-Aware Policy**: Identical to Baseline (810.0 m³ makeup, +97.5 m³ $\Delta V$) because WQRI remained below 0.60 in default operation.
- **Water-Use Optimization Policy**: Identical to Baseline (810.0 m³ makeup, +97.5 m³ $\Delta V$) because EC margin remained below modulation activation band ($85\%$) in default operation.

### Stress Scenarios Multi-Regime Comparison (from `docs/results_table.csv`)
- **High Thermal Load (20 MW Load, 72h)**:
  - Baseline: Makeup = **1,440.0 m³**, Blowdown = **325.0 m³**, $\Delta V$ = **-325.0 m³**, Max EC = **1412.2 µS/cm**, Cost = **₹122,171**
  - Risk-Aware: Makeup = **1,477.5 m³**, Blowdown = **362.5 m³**, $\Delta V$ = **-325.0 m³**, Max EC = **1348.2 µS/cm**, Cost = **₹125,996**
  - Water-Use Optimization: Makeup = **1,548.8 m³**, Blowdown = **433.8 m³**, $\Delta V$ = **-325.0 m³**, Max EC = **1274.7 µS/cm**, Cost = **₹131,987**
- **Poor Water Quality (Intake EC = 780 µS/cm)**:
  - Baseline: Makeup = **1,116.0 m³**, Blowdown = **396.0 m³**, $\Delta V$ = **0.0 m³**, Max EC = **1529.1 µS/cm**, Cost = **₹83,454**
  - Risk-Aware: Makeup = **1,293.0 m³**, Blowdown = **573.0 m³**, $\Delta V$ = **0.0 m³**, Max EC = **2003.6 µS/cm**, Cost = **₹98,844**
  - Water-Use Optimization: Makeup = **1,305.5 m³**, Blowdown = **585.5 m³**, $\Delta V$ = **0.0 m³**, Max EC = **2006.9 µS/cm**, Cost = **₹99,931**

---

## 4. Checklist: Safe Claims vs. Unsafe Claims

### ✅ SAFE CLAIMS TO MAKE (Defensible with Code & Evidence)
1. **Mathematical Mass Conservation**: "The digital twin satisfies exact water and solute mass conservation laws with residuals verified at $< 10^{-10}\text{ mg}$ across all operational runs."
2. **Predictive Foresight Improvement**: "Gradient Boosting models reduce forecasting RMSE by 72.8% at 1 hour, 78.2% at 2 hours, and 80.3% at 4 hours compared to the industry-standard persistence baseline on held-out whole-run test sets."
3. **Strict Zero-Leakage ML Evaluation**: "Machine learning models are strictly partitioned by whole operational run ID (12 train, 3 validation, 3 test) and selected exclusively on validation set metrics before single-pass test reporting."
4. **Real-Input-Driven Simulation Grounding**: "The simulation is driven by real measured building chilled water meter kW from ASHRAE Building Data Genome 2 and real continuous river intake chemistry from USGS Station 03431083. All basin states and water quality kinetics are real-input-driven simulations."
5. **Transparent Multicollinearity Handling**: "Grouped permutation feature importance evaluates collinear minerals (EC, TDS, Cl, Hardness, Ca) as a single cluster, accurately identifying that mineral accumulation accounts for 77.0% of predictive importance."
6. **Drawdown-Protected Water Accounting**: "Net basin volume change is explicitly tracked alongside makeup volume to prevent false savings claims where water reduction is merely an artifact of draining basin inventory."
7. **Prescriptive Schedule Integration**: "The prescriptive AI recommender dynamically integrates an approximate ML forecast (proportional conductivity concentration scaling) to schedule blowdown replacement at the exact hour when predicted WQRI crosses the early-warning threshold ($0.51$)."

---

### ⚠️ CONTEXTUAL RANGE CHECKS (Not Validations)
- **Pilot Cooling Tower Overlap**: "Simulated ranges overlap the pilot tower operating ranges (range check only; the pilot is a treatment pilot, not a data center)." This demonstrates numerical sanity across typical cooling water concentration bounds, but does NOT validate data center operational dynamics.

---

### ❌ UNSAFE CLAIMS TO AVOID (Do Not Make on Slides)
1. **DO NOT CLAIM physical plant savings**: *Avoid*: "HYDROTWIN-AI saves 16.7% of water in physical hyperscale data centers."  
   *Why*: The 16.7% figure was observed in an illustrative simulation scenario under specific setpoints. The platform is a digital twin prototype, not a physically instrumented data center trial.
2. **DO NOT CLAIM real sensor prediction**: *Avoid*: "Our ML models forecast physical in-situ cooling tower basin sensors."  
   *Why*: ML models forecast simulated digital twin state variables that are driven by empirical thermal load and river intake data.
3. **DO NOT CLAIM real-world risk classification skill**: *Avoid*: "Our classifier detects real-world cooling water risk with 99.4% F1."  
   *Why*: The risk class is a deterministic function of the simulated state; F1 demonstrates internal mathematical consistency with the simulator, not real-world sensor skill.
4. **DO NOT CLAIM full geochemical equilibrium speciation**: *Avoid*: "The system models multi-phase PHREEQC aqueous geochemical equilibria."  
   *Why*: Electrical conductivity is calculated via an illustrative proportional chloride-proxy, and scaling/corrosion rates are empirical model estimates (LSI/Puckorius), not full geochemical solvers.
5. **DO NOT CLAIM certified utility costs**: *Avoid*: "The system reduces actual data center utility water bills by ₹X."  
   *Why*: Financial costs are calculated from assumed municipal tariffs and maintenance schedules.
6. **DO NOT CLAIM TDS is an independent forecast**: *Avoid*: "We independently predict TDS with an R² of 0.999."  
   *Why*: TDS is derived mathematically as $0.65 \times \text{EC}$.
7. **DO NOT CLAIM physical corrosion coupon measurements**: *Avoid*: "The system measures real-time corrosion at 0.50 mpy."  
   *Why*: Corrosion and scaling rates are empirical model estimates derived from temperature, pH, and mineral saturation proxies.
8. **DO NOT CLAIM data center pilot validation**: *Avoid*: "The system is validated against an operational data center cooling tower."  
   *Why*: The AquaSPICE Mendeley pilot is an industrial wastewater treatment pilot plant, not an operational hyperscale data center.
