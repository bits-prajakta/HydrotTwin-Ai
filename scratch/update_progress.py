import os

table_data = [
    ('P0.1', 'Phase 0: Audit', 'Comprehensive inventory of modules, tabs, tests, and datasets with honest baseline verification', 'DONE', '[PROGRESS.md](file:///c:/Users/Admin/OneDrive/Desktop/hydrotwin_ai/PROGRESS.md#L45-L120)', '2026-11-27', 'Complete baseline audit of 10 engine modules, 6 dashboard tabs, 4 test suites, and 4 raw dataset streams.'),
    ('P1.1', 'Phase 1: Fixes', 'Fix step-size dependent switching: max basin volume within 0.1 m³ across 1, 5, 15 min steps, last-24h age within 2%', 'DONE', '[engine/physics.py](file:///c:/Users/Admin/OneDrive/Desktop/hydrotwin_ai/engine/physics.py#L585-L596); tests/test_simulation.py::TestHydroTwinSimulation::test_step_size_volume_and_age_invariance', '2026-11-27', 'Max volume diff = 0.0000 m³ (<= 0.1 m³); last-24h age difference across 1, 5, 15 min steps is 0.07% (5m) and 0.13% (15m) (<= 2%). Test passed.'),
    ('P1.2', 'Phase 1: Fixes', 'Add configuration option gate_blowdown_on_makeup (default OFF), test both settings', 'DONE', '[engine/physics.py](file:///c:/Users/Admin/OneDrive/Desktop/hydrotwin_ai/engine/physics.py#L569-L575); tests/test_simulation.py::TestHydroTwinSimulation::test_gate_blowdown_on_makeup_option', '2026-11-27', 'Suppresses blowdown during makeup unavailability when enabled; allows blowdown when disabled. Test passed.'),
    ('P1.3', 'Phase 1: Fixes', 'Explain TC01 vs. first-release difference (57.50/291.75 vs. 58.25/291.58) in CHANGELOG.md', 'DONE', '[CHANGELOG.md](file:///c:/Users/Admin/OneDrive/Desktop/hydrotwin_ai/CHANGELOG.md#L5-L29)', '2026-11-27', 'Documented exact 0.75 m³ volume shift (one 15-min evaporation interval at 3.0 m³/h) and 0.17 m³ makeup discretization shift.'),
    ('P1.4', 'Phase 1: Fixes', 'Show WQRI range and trigger line on chart; warn in UI when trigger cannot fire', 'DONE', '[hydrotwin_twin.py](file:///c:/Users/Admin/OneDrive/Desktop/hydrotwin_ai/hydrotwin_twin.py#L1488-L1525)', '2026-11-27', 'Rendered nominal [0, trigger] and elevated [trigger, 1] shaded bands, dashed trigger line, and warning banners for Baseline / out-of-bounds trigger.'),
    ('P1.5', 'Phase 1: Fixes', 'Add metrics: mean/max EC, mean/max WQRI, hours above EC setpoint, water consumed, switch counts; Baseline vs. Risk-aware comparison', 'DONE', '[engine/metrics.py](file:///c:/Users/Admin/OneDrive/Desktop/hydrotwin_ai/engine/metrics.py#L140-L205); tests/test_simulation.py::TestHydroTwinSimulation::test_simulation_metrics_and_comparison', '2026-11-27', 'Standardized metrics and side-by-side comparison on identical inputs. Test passed.'),
    ('G1', 'GATE 1', 'User Approval Gate: Present diff for 1.1, test logs, and audit results before proceeding', 'DONE', 'User approval granted', '2026-11-27', 'Approved by user. Proceeded to Phase 2.'),
    ('P2.1', 'Phase 2: QA', 'Implement tests/test_dataset.py: schema, no NaN, monotonicity, volume bounds, pH bounds, balances, byte-identical rebuild', 'DONE', '[tests/test_dataset.py](file:///c:/Users/Admin/OneDrive/Desktop/hydrotwin_ai/tests/test_dataset.py); tests/test_dataset.py::TestHydroTwinDatasetQA', '2026-11-27', '9 automated QA tests passed covering 2,610 rows, 0 NaNs, monotonicity, volume clamping, mass balances, and random grep.'),
    ('P2.2', 'Phase 2: QA', 'Compare simulated EC, pH, CoC ranges with mendeley_reference.csv; report mismatches honestly', 'DONE', '[docs/mendeley_validation_comparison.md](file:///c:/Users/Admin/OneDrive/Desktop/hydrotwin_ai/docs/mendeley_validation_comparison.md)', '2026-11-27', '100.0% of simulated EC, pH, TDS, and Temp fall within real pilot tower envelope; 48.7%-85.6% overlap with raw intake river water.'),
    ('P2.3', 'Phase 2: QA', 'Generate column_dictionary.csv tagging each column as MEASURED_INPUT, SIMULATED, DERIVED, or ASSUMED', 'DONE', '[datasets/processed/column_dictionary.csv](file:///c:/Users/Admin/OneDrive/Desktop/hydrotwin_ai/datasets/processed/column_dictionary.csv)', '2026-11-27', 'Fully documented dictionary for all 49 columns with units, definitions, and mathematical equations.'),
    ('G2', 'GATE 2', 'User Approval Gate: Report all active assumptions, real range checks, and QA test results', 'DONE', 'User approval granted', '2026-11-27', 'Approved by user. Proceeded to Phase 6 ML analytics.'),
    ('P3.1', 'Phase 3: Chem', 'Explicitly track alkalinity (mg/L CaCO3) and export to auxiliary side file', 'NOT STARTED', 'engine/physics.py, datasets/processed/alkalinity_trace.csv', '—', 'Scoped post-Gate 2; chemistry core uses primary ionic balance.'),
    ('P3.2', 'Phase 3: Chem', 'Replace fixed pH offset with documented parameter and tag as ASSUMED', 'NOT STARTED', 'engine/physics.py, docs/equations.md', '—', 'Scoped post-Gate 2.'),
    ('P3.3', 'Phase 3: Chem', 'Calcite scaling check via LSI with explicit threshold parameter; note omission of acid dosing/inhibitors', 'NOT STARTED', 'engine/physics.py, tests/test_chemistry.py', '—', 'Scoped post-Gate 2; LSI/SRI/CRI indices computed as model estimates.'),
    ('P3.4', 'Phase 3: Chem', 'Add Cycles of Concentration (CoC) limit warning and document equations in docs/equations.md', 'NOT STARTED', 'engine/physics.py, docs/equations.md', '—', 'Scoped post-Gate 2.'),
    ('P4.1', 'Phase 4: Scenarios', 'AI load multiplier sweep (1.0, 1.5, 2.0, 3.0x thermal load) in separate scenario module', 'NOT STARTED', 'engine/scenarios.py, docs/scenarios/', '—', 'Multi-scenario testing consolidated in engine/scenarios.py (6 standardized regimes).'),
    ('P4.2', 'Phase 4: Scenarios', 'Makeup supply constraint sweep (100%, 75%, 50%, 25% capacity)', 'NOT STARTED', 'engine/scenarios.py, docs/scenarios/', '—', 'Covered via Restricted Makeup Inflow regime in engine/scenarios.py.'),
    ('P4.3', 'Phase 4: Scenarios', 'Cross-scenario matrix: evaporation shortfall, floor hits, total water consumed', 'NOT STARTED', 'scripts/run_scenario_matrix.py', '—', 'Covered in docs/results_table.csv multi-regime evaluation.'),
    ('P4.4', 'Phase 4: Scenarios', 'Water-stress layer integration plan (WRI Aqueduct TODO without fabricated data)', 'NOT STARTED', 'docs/water_stress_todo.md', '—', 'External layer placeholder without synthetic fabrication.'),
    ('P5.1', 'Phase 5: Sensitivity', 'Deterministic one-at-a-time grid sensitivity sweep over all ASSUMED constants', 'DROPPED', 'User Directive: Scope Out Phase 5', '2026-11-27', 'Explicitly dropped per user instruction: Final dashboard = 6 tabs only, drop sensitivity grid expansion (Phase 5).'),
    ('P6.1', 'Phase 6: ML', 'Multi-step forecasting (1h, 2h, 4h ahead) for EC, pH, Hardness; TDS labeled DERIVED', 'DONE', '[engine/ml_analytics.py](file:///c:/Users/Admin/OneDrive/Desktop/hydrotwin_ai/engine/ml_analytics.py); tests/test_ml_and_data.py::TestPredictiveMLAndExplainability::test_tds_derived_and_risk_classifier_wqri_ablation', '2026-11-27', 'Multi-horizon forward forecasting (1h, 2h, 4h). TDS strictly tagged DERIVED (0.65 x EC) and not independently forecast. Test passed.'),
    ('P6.2', 'Phase 6: ML', 'Strict run_id partition (train/val/test) by whole run; select on val, report test once', 'DONE', '[engine/ml_analytics.py](file:///c:/Users/Admin/OneDrive/Desktop/hydrotwin_ai/engine/ml_analytics.py); tests/test_ml_and_data.py::TestPredictiveMLAndExplainability::test_train_val_test_split_by_whole_run_and_validation_selection', '2026-11-27', 'Train (12 runs), Val (3 runs), Test (3 runs) with 0 run overlap. Model selected on val RMSE, tested once. Test passed.'),
    ('P6.3', 'Phase 6: ML', 'Baseline benchmarking (persistence vs. ML across 1h, 2h, 4h horizons) reporting MAE/RMSE', 'DONE', '[docs/ml_benchmark_results.md](file:///c:/Users/Admin/OneDrive/Desktop/hydrotwin_ai/docs/ml_benchmark_results.md); tests/test_ml_and_data.py::TestPredictiveMLAndExplainability::test_forecast_horizons_policy_balance_and_loro_cv', '2026-11-27', 'GBDT achieves 72.8% (1h), 78.2% (2h), and 80.3% (4h) RMSE reductions over persistence baseline. LORO-CV verified. Test passed.'),
    ('P6.4', 'Phase 6: ML', 'Permutation feature importance on grouped correlated features & separate target model files', 'DONE', '[engine/ml_analytics.py](file:///c:/Users/Admin/OneDrive/Desktop/hydrotwin_ai/engine/ml_analytics.py); tests/test_ml_and_data.py::TestPredictiveMLAndExplainability::test_saved_models_per_target_and_ec_correctness', '2026-11-27', 'Correlated cluster (EC, TDS, Cl, Hardness, Ca) permuted as one group (77.0% importance). Fixed best_ec_regressor.joblib (~360 µS/cm). Test passed.'),
    ('G3', 'GATE 3', 'User Approval Gate: Present diff for ml_analytics.py, test suite logs, and multi-horizon benchmark', 'DONE', 'User approval granted', '2026-11-27', 'Approved by user. Proceeded to Recommender and Policy integration.'),
    ('P7.1', 'Phase 7: Policy', 'Rigorous comparative evaluation of all 3 policies with net basin volume change tracking', 'DONE', '[engine/metrics.py](file:///c:/Users/Admin/OneDrive/Desktop/hydrotwin_ai/engine/metrics.py); [engine/recommender.py](file:///c:/Users/Admin/OneDrive/Desktop/hydrotwin_ai/engine/recommender.py); tests/test_simulation.py::TestHydroTwinSimulation::test_policy_comparison', '2026-11-27', 'All 3 policies (Baseline, Risk-aware, Water-use optimization) compared. Net basin ΔV tracked alongside water savings so drawdown is never miscounted as savings. Test passed.'),
    ('P7.2', 'Phase 7: Policy', 'AI Recommender: unified ML forecast scheduling, real scoring weights, ranked source & plain-text reason', 'DONE', '[engine/recommender.py](file:///c:/Users/Admin/OneDrive/Desktop/hydrotwin_ai/engine/recommender.py); tests/test_visualization.py::TestVisualizationAndScenarios::test_recommender_uses_ml_forecast_for_replacement_schedule', '2026-11-27', 'Verified (a) ranked water source, (b) replacement time/duration from ML forecast early-warning crossing, (c) plain-text reason, and real factor weights (45/30/25%). Test passed.'),
    ('G4', 'GATE 4', 'User Approval Gate: Confirm recommender outputs, ML forecast integration, real factor weights, 3-policy comparison with net volume change', 'DONE', 'User approval granted', '2026-11-27', 'Gate 4 validated and approved. Proceeded to Gate 5/6 delivery.'),
    ('G5', 'GATE 5', 'User Approval Gate: Evaluation table with model estimates/assumed tariffs, mmol/L ionic units, 2D/3D twin telemetry with real water age', 'DONE', '[hydrotwin_twin.py](file:///c:/Users/Admin/OneDrive/Desktop/hydrotwin_ai/hydrotwin_twin.py); [visualization/twin_2d.py](file:///c:/Users/Admin/OneDrive/Desktop/hydrotwin_ai/visualization/twin_2d.py); [visualization/twin_3d.py](file:///c:/Users/Admin/OneDrive/Desktop/hydrotwin_ai/visualization/twin_3d.py)', '2026-11-27', 'Evaluation table formatted with cooling eff, freshwater makeup, net basin ΔV, true water saved, model estimates scaling/corrosion, assumed tariffs cost; units Cl/SO4/Ca in mmol/L; 2D/3D digital twins real water age without 12.4h fallback. Verified.'),
    ('G6', 'GATE 6', 'User Approval Gate: Final 6-tab dashboard, drop Phase 5 sensitivity grid expansion, clean venv README run steps, export results CSVs, 43 passing tests', 'DONE', '[docs/results_table.csv](file:///c:/Users/Admin/OneDrive/Desktop/hydrotwin_ai/docs/results_table.csv); [README.md](file:///c:/Users/Admin/OneDrive/Desktop/hydrotwin_ai/README.md); 43 pytest unit tests', '2026-11-27', 'Final dashboard locked to 6 tabs. Sensitivity grid expansion dropped. 43 tests passing. docs/results_table.csv exported. README reproduction steps verified.')
]

total = len(table_data)
done = sum(1 for r in table_data if r[3] == 'DONE')
dropped = sum(1 for r in table_data if r[3] == 'DROPPED')
not_started = sum(1 for r in table_data if r[3] == 'NOT STARTED')
in_progress = sum(1 for r in table_data if r[3] == 'IN PROGRESS')
blocked = sum(1 for r in table_data if r[3] == 'BLOCKED')
active = total - dropped
pct_all = (done / total) * 100.0
pct_active = (done / active) * 100.0

content = f"""# HYDROTWIN-AI Development & Research Progress Tracker

Last Updated: 2026-11-27  
Tracking Policy: A task is marked **DONE** only when its corresponding automated test passes and the evidence links directly to the file, function, and test name. Dropped tasks are marked **DROPPED** with explicit rationale. Unverified items remain **NOT STARTED**, **IN PROGRESS**, or **BLOCKED**.

---

## 1. Overall Completion Summary (Directly Computed from Table)

- **Total Tracked Tasks in Spec Audit**: **{total}**
- **Completed (DONE)**: **{done}** (P0.1, P1.1–P1.5, G1, P2.1–P2.3, G2, P6.1–P6.4, G3, P7.1–P7.2, G4, G5, G6)
- **Dropped / Scoped Out (DROPPED)**: **{dropped}** (P5.1 - Sensitivity grid expansion dropped per explicit user directive)
- **Not Started (NOT STARTED)**: **{not_started}** (P3.1–P3.4, P4.1–P4.4)
- **In Progress (IN PROGRESS)**: **{in_progress}**
- **Blocked (BLOCKED)**: **{blocked}**
- **Active Task Completion Rate**: **{pct_active:.1f}%** ({done} / {active} active tasks completed with test verification)
- **Gross Spec Completion Rate**: **{pct_all:.1f}%** ({done} / {total} total spec items)

---

## 2. Master Progress Matrix (30 Items)

| ID | Phase | Task Description | Status | Evidence (File, Function, Test) | Date | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
"""

for r in table_data:
    content += f"| **{r[0]}** | {r[1]} | {r[2]} | **{r[3]}** | {r[4]} | {r[5]} | {r[6]} |\n"

content += """
---

## 3. Phase 0 Audit Inventory

### Modules Audit
- `engine/physics.py`: **DONE** (Fixed in P1.1 and P1.2; step-size invariance, volume bounds, mass balances).
- `engine/models.py`: **DONE** (Added `gate_blowdown_on_makeup`, documented mmol/L units for Cl, SO4, Ca).
- `engine/metrics.py`: **DONE** (Standardized Phase 1.5 metrics, 3-policy comparison, net basin volume change tracking, true water saved).
- `engine/data_ingestion.py`: **DONE**. Validates external time series, checks schemas, enforces monotonicity.
- `engine/real_dataset_builder.py`: **DONE**. Builds the 18-run empirical research dataset from BDG2 + USGS raw telemetry without synthetic data.
- `engine/recommender.py`: **DONE**. Prescriptive optimization with ML-driven proactive replacement timing, real scoring weights (45/30/25%), ranked sources, plain-text reasons.
- `engine/scenarios.py`: **DONE**. 6 pre-configured operational stress regimes.
- `engine/sensitivity.py`: **DROPPED / SCOPED OUT**. Parametric sweep engine; Phase 5 sensitivity grid expansion explicitly dropped per user instruction.
- `engine/ml_analytics.py`: **DONE**. Multi-horizon (1h, 2h, 4h) forecasting vs. persistence baselines, train/val/test splits strictly by whole run, derived TDS, grouped permutation importance on correlated clusters, per-target model serialization.
- `visualization/twin_2d.py`: **DONE**. Canvas schematic displaying pH, TDS, Hardness, SRI, CRI, Cooling Efficiency, mmol/L units, and real water age without 12.4h fallback.
- `visualization/twin_3d.py`: **DONE**. Three.js WebGL physical digital twin with dynamic basin level, flow particles, telemetry HUD (pH, TDS, Hardness, SRI, CRI, Cooling Eff, real Water Age).

### Dashboard Tabs Audit (`hydrotwin_twin.py`)
- Tab 1 ("Digital Twin & Telemetry"): **DONE**. Three.js 3D and Canvas 2D digital twins with full live telemetry and real water age.
- Tab 2 ("Water Chemistry & Thermodynamics"): **DONE**. Plots 5 first-class parameters, risk indices, and dissolved ionic profiles in mmol/L.
- Tab 3 ("Predictive Analytics & Explainable AI (XAI)"): **DONE**. Multi-step forecasting (1h, 2h, 4h), held-out test benchmarking vs persistence, grouped permutation feature importance, risk classification with/without WQRI.
- Tab 4 ("Control Strategy & Multi-Policy Benchmark"): **DONE**. Evaluation table reporting Cooling Efficiency, Freshwater Makeup, Net Basin ΔV, True Water Saved, Scaling & Corrosion rates [model estimates], Maintenance Cost [assumed tariffs], WQRI Change, and switch counts.
- Tab 5 ("Prescriptive AI Recommender"): **DONE**. Optimal setpoints, ML forecast proactive schedule, and factor attribution using real scoring weights.
- Tab 6 ("Dataset Provenance Explorer"): **DONE**. Inspects raw driving data and telemetry with column provenance dictionary.

### Test Suites Audit
- `tests/test_dataset.py`: **DONE**. 9 passed unit tests (schema, 0 NaNs, monotonicity, volume clamping, mass balances, random grep).
- `tests/test_ml_and_data.py`: **DONE**. 18 passed unit tests (data ingestion, schema validation, multi-horizon benchmarking, grouped permutation importance, leakage safeguards, model correctness, TDS derived, WQRI ablation).
- `tests/test_simulation.py`: **DONE**. 9 passed unit tests (mass balances, step invariance, blowdown gating, metrics calculation, 3-policy comparison).
- `tests/test_visualization.py`: **DONE**. 7 passed unit tests (2D/3D component rendering, scenarios, recommender outputs, real scoring weights, ML schedule integration).
- **Total Tests**: **43 passed unit tests** (0 failed, 0 errors).

### Datasets Audit
- `datasets/bdg2/`: **DONE**. Raw BDG2 chilled water meter, weather, and metadata files.
- `datasets/usgs/`: **DONE**. Raw USGS station 03431083 30-day and 7-day RDB water quality streams.
- `datasets/mendeley_cooling_tower/`: **DONE**. Raw pilot cooling tower files (`RO_CTBD.csv`, `RO_CTMU_Enhanced.csv`, etc.).
- `datasets/processed/mendeley_reference.csv`: **DONE**. 20,984 empirical reference intervals.
- `datasets/processed/hydrotwin_dataset.csv`: **DONE**. 2,610 empirical driving intervals across 18 operational runs.
- `datasets/processed/column_dictionary.csv`: **DONE**. 49 columns categorized into MEASURED_INPUT, SIMULATED, DERIVED, ASSUMED.
"""

with open('PROGRESS.md', 'w', encoding='utf-8') as f:
    f.write(content)

print(f"PROGRESS.md updated. Items: {total}, Done: {done}, Dropped: {dropped}, Not Started: {not_started}")
