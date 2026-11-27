# HYDROTWIN-AI: Predictive ML & Explainability Benchmark Report

**Evaluation Date**: 2026-11-27  
**Dataset**: 18 Empirical Operational Runs (BDG2 data-center heat rejection + USGS water quality)  
**Partitioning**: Strict Train (12 runs) / Validation (3 runs) / Test (3 runs) split by whole `run_id` (Zero Leakage).  
**Policy Balance**: Perfectly balanced across splits (1:1:1 ratio between Baseline, Risk-aware, and Water-use optimization).

---

## 1. Multi-Horizon Forecasting vs. Persistence Baseline

All models (Ridge Regression, Random Forest, Gradient Boosting) are compared against the **Persistence Baseline** on the held-out test partition across 1.0, 2.0, and 4.0-hour forward horizons ($dt = 0.5\text{ h}$).

| Horizon | Model | MAE (µS/cm) | RMSE (µS/cm) | $R^2$ Score | RMSE Reduction vs. Persistence | % Error Reduction | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1.0 hour (2 steps)** | **Persistence Baseline** | 12.01 | 13.75 | 0.9964 | — | 0.0% | Naive Baseline |
| | Ridge Regression | 5.40 | 6.87 | 0.9991 | 6.89 | 50.1% | Linear Baseline |
| | Random Forest | 3.45 | 5.33 | 0.9995 | 8.43 | 61.3% | Candidate |
| | **Gradient Boosting** | **2.38** | **3.74** | **0.9997** | **10.01** | **72.8%** | ⭐ **Best Model (Selected on Val)** |
| **2.0 hours (4 steps)** | **Persistence Baseline** | 22.37 | 24.74 | 0.9880 | — | 0.0% | Naive Baseline |
| | Ridge Regression | 6.38 | 10.00 | 0.9980 | 14.74 | 59.6% | Linear Baseline |
| | Random Forest | 4.15 | 6.24 | 0.9992 | 18.50 | 74.8% | Candidate |
| | **Gradient Boosting** | **3.74** | **5.39** | **0.9994** | **19.35** | **78.2%** | ⭐ **Best Model (Selected on Val)** |
| **4.0 hours (8 steps)** | **Persistence Baseline** | 44.53 | 47.91 | 0.9526 | — | 0.0% | Naive Baseline |
| | Ridge Regression | 11.53 | 22.06 | 0.9900 | 25.85 | 54.0% | Linear Baseline |
| | Random Forest | 7.07 | 9.97 | 0.9979 | 37.94 | 79.2% | Candidate |
| | **Gradient Boosting** | **6.61** | **9.44** | **0.9982** | **38.48** | **80.3%** | ⭐ **Best Model (Selected on Val)** |

---

## 2. Multi-Parameter Water Quality Forecasting

Independent models are trained for physically distinct water-quality parameters.  
**Critical Notice on TDS**: Total Dissolved Solids ($TDS = 0.65 \times EC$) is strictly labeled **DERIVED** and is **not** trained as an independent forecast.

| Parameter | Forecast Target Column | Status | Selected Model | Test MAE | Test RMSE | Test $R^2$ | Persistence RMSE |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Electrical Conductivity (EC)** | `target_ec_future` | INDEPENDENT | Gradient Boosting | 3.74 µS/cm | 5.39 µS/cm | 0.9994 | 24.74 µS/cm |
| **Water pH** | `target_ph_future` | INDEPENDENT | Gradient Boosting | 0.0019 | 0.0032 | 0.9993 | 0.0149 |
| **Total Hardness ($CaCO_3$)** | `target_hardness_future` | INDEPENDENT | Gradient Boosting | 1.23 mg/L | 1.77 mg/L | 0.9994 | 8.13 mg/L |
| **Total Dissolved Solids (TDS)** | `target_tds_future` | **DERIVED ($0.65 \times EC$)** | DERIVED from EC GBDT | 2.43 mg/L | 3.50 mg/L | 0.9994 | 16.08 mg/L |

---

## 3. Water Quality Risk Classification: WQRI Input Ablation

To prevent target leakage and artificial shortcuts, the primary risk classifier excludes current `WQRI_provisional` from input features. Results are reported both **with** and **without** WQRI.

| Model | Macro F1 (Without WQRI) | Macro F1 (With WQRI) | Weighted F1 (Without WQRI) | Weighted F1 (With WQRI) | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Majority Baseline** | 0.225 | 0.225 | 0.343 | 0.343 | Predicts most frequent class ("Normal") |
| **Logistic Regression** | 0.658 | 0.658 | 0.985 | 0.985 | Linear baseline on standard-scaled features |
| **Random Forest** | **0.994** | **0.994** | **0.991** | **0.991** | Selected risk classifier ($\text{Macro F1} > 0.99$) |

---

## 4. Grouped Permutation Feature Importance

Collinear mineral/solute species (`EC_estimate_uScm`, `TDS_mg_l`, `Cl_mg_l`, `hardness_mg_l`, `Ca_mg_l`) are permuted together as a single block to eliminate multicollinearity bias.

| Rank | Feature Group / Telemetry Parameter | Permutation $\Delta\text{RMSE}$ (µS/cm) | Std Dev | Relative Importance (%) |
| :--- | :--- | :--- | :--- | :--- |
| 1 | **Mineral & Solute Concentration (EC, TDS, Cl, Hardness, Ca)** | 180.88 | 8.76 | **77.03%** |
| 2 | Sulfate Concentration ($SO_4$) | 19.19 | 0.69 | **8.17%** |
| 3 | Basin Water pH | 14.08 | 0.25 | **6.00%** |
| 4 | Cycles of Concentration (CoC) | 7.18 | 0.22 | **3.06%** |
| 5 | Blowdown Bleed Outflow ($m^3/h$) | 6.16 | 0.68 | **2.62%** |
| 6 | Basin Water Temperature (°C) | 2.56 | 0.37 | **1.09%** |
| 7 | Basin Water Inventory ($m^3$) | 1.88 | 0.12 | **0.80%** |
| 8 | Evaporation Rate ($m^3/h$) | 1.43 | 0.54 | **0.61%** |
| 9 | Thermal Rejection Load (MW) | 1.34 | 0.28 | **0.57%** |
| 10 | Makeup Water Inflow ($m^3/h$) | 0.11 | 0.02 | **0.05%** |
| **Total** | | | | **100.00%** |

---

## 5. Serialized Model Files

Saved in `assets/trained_models/`:
- `best_ec_regressor.joblib`: Gradient Boosting model trained for `target_ec_future`. Predicts conductivity (~360 µS/cm).
- `best_ph_regressor.joblib`: Gradient Boosting model trained for `target_ph_future`.
- `best_hardness_regressor.joblib`: Gradient Boosting model trained for `target_hardness_future`.
- `best_risk_classifier.joblib`: Random Forest classifier trained without `WQRI_provisional`.
- `best_risk_classifier_with_wqri.joblib`: Random Forest classifier trained with `WQRI_provisional`.
- `benchmark_summary.joblib`: Complete dictionary of evaluation metrics, horizon benchmarks, and feature attribution.
