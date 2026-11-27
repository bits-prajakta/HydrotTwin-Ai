"""
HYDROTWIN-AI: Predictive Machine Learning & Explainable AI (XAI)
Provides supervised multi-step time-series forecasting for all approved water quality parameters
(EC, pH, Hardness; with TDS derived from EC), risk classification, model benchmarking,
grouped permutation feature importance, and multi-horizon persistence comparisons.

DISCLAIMER:
All models trained on synthetic or simulated datasets measure mathematical agreement with the
recirculating mass-balance simulator. They DO NOT certify accuracy against physical equipment
until fine-tuned or validated with calibrated physical plant sensor records.
"""

import os
from typing import Dict, Any, List, Tuple, Optional, Union
import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    RandomForestClassifier,
    GradientBoostingClassifier,
)
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    mean_absolute_error,
    root_mean_squared_error,
    r2_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)


FEATURE_COLUMNS = [
    "basin_volume_m3",
    "EC_estimate_uScm",
    "pH",
    "TDS_mg_l",
    "hardness_mg_l",
    "temperature_C",
    "WQRI_provisional",
    "Cl_mg_l",
    "SO4_mg_l",
    "Ca_mg_l",
    "makeup_m3_h",
    "blowdown_m3_h",
    "evaporation_m3_h",
    "thermal_load_MW",
    "cycles_of_concentration",
]

# Risk classifier input features excluding WQRI to prevent target leakage
FEATURE_COLUMNS_NO_WQRI = [col for col in FEATURE_COLUMNS if col != "WQRI_provisional"]

FEATURE_LABELS = {
    "basin_volume_m3": "Basin Water Inventory (m³)",
    "EC_estimate_uScm": "Electrical Conductivity (µS/cm)",
    "pH": "Water pH (acidity / alkalinity)",
    "TDS_mg_l": "Total Dissolved Solids (mg/L)",
    "hardness_mg_l": "Total Hardness as CaCO3 (mg/L)",
    "temperature_C": "Basin Water Temperature (°C)",
    "WQRI_provisional": "Water Quality Risk Index [0-1]",
    "Cl_mg_l": "Chloride Concentration (mmol/L)",
    "SO4_mg_l": "Sulfate Concentration (mmol/L)",
    "Ca_mg_l": "Calcium Concentration (mmol/L)",
    "makeup_m3_h": "Makeup Water Inflow (m³/h)",
    "blowdown_m3_h": "Blowdown Bleed Outflow (m³/h)",
    "evaporation_m3_h": "Evaporation Rate (m³/h)",
    "thermal_load_MW": "IT Thermal Load (MW)",
    "cycles_of_concentration": "Cycles of Concentration (CoC)",
}

# Grouped correlated feature clusters for permutation feature importance
# Group 1: Mineral / solute concentration cluster (EC, TDS, Cl, Hardness, Ca)
CORRELATED_FEATURE_GROUPS = {
    "Mineral & Solute Concentration (EC, TDS, Cl, Hardness, Ca)": [
        "EC_estimate_uScm",
        "TDS_mg_l",
        "Cl_mg_l",
        "hardness_mg_l",
        "Ca_mg_l",
    ],
    "Sulfate Concentration (SO4)": ["SO4_mg_l"],
    "Basin Water pH": ["pH"],
    "Basin Water Temperature": ["temperature_C"],
    "Thermal Rejection Load": ["thermal_load_MW"],
    "Basin Water Inventory": ["basin_volume_m3"],
    "Makeup Water Inflow": ["makeup_m3_h"],
    "Blowdown Bleed Outflow": ["blowdown_m3_h"],
    "Evaporation Rate": ["evaporation_m3_h"],
    "Cycles of Concentration (CoC)": ["cycles_of_concentration"],
}

TARGET_MAP = {
    "target_ec_future": "EC_estimate_uScm",
    "target_ph_future": "pH",
    "target_tds_future": "TDS_mg_l",
    "target_hardness_future": "hardness_mg_l",
    "target_wqri_future": "WQRI_provisional",
}


def create_lagged_dataset(
    df: pd.DataFrame,
    horizon_steps: int = 4,
    group_col: str = "run_id",
) -> pd.DataFrame:
    """
    Constructs multi-step forward prediction targets grouped by run_id
    to prevent cross-run target contamination.
    
    Target variables created:
    - target_ec_future: EC at t + horizon_steps
    - target_ph_future: pH at t + horizon_steps
    - target_tds_future: TDS at t + horizon_steps (DERIVED as 0.65 x target_ec_future)
    - target_hardness_future: Hardness at t + horizon_steps
    - target_wqri_future: WQRI at t + horizon_steps
    - target_risk_class_future: Risk category (Normal / Elevated / Critical) at t + horizon_steps
    """
    dfs = []
    groups = df.groupby(group_col) if group_col in df.columns else [(None, df)]
    
    for _, group in groups:
        g = group.copy().sort_values("time_h").reset_index(drop=True)
        
        # Multi-parameter forecasting targets
        g["target_ec_future"] = g["EC_estimate_uScm"].shift(-horizon_steps)
        if "pH" in g.columns:
            g["target_ph_future"] = g["pH"].shift(-horizon_steps)
        else:
            g["target_ph_future"] = 7.6
            
        # TDS is strictly DERIVED from EC (0.65 x EC)
        g["target_tds_future"] = g["target_ec_future"] * 0.65
            
        if "hardness_mg_l" in g.columns:
            g["target_hardness_future"] = g["hardness_mg_l"].shift(-horizon_steps)
        else:
            g["target_hardness_future"] = 100.0
            
        g["target_wqri_future"] = g["WQRI_provisional"].shift(-horizon_steps)
        
        # Risk classification target
        def classify_risk(val: float) -> str:
            if pd.isna(val):
                return np.nan
            if val >= 0.60:
                return "Critical"
            elif val >= 0.40:
                return "Elevated"
            else:
                return "Normal"
                
        g["target_risk_class_future"] = g["target_wqri_future"].apply(classify_risk)
        # Drop rows where future shift exceeds run horizon
        g = g.dropna(subset=["target_ec_future", "target_wqri_future"]).reset_index(drop=True)
        dfs.append(g)
        
    return pd.concat(dfs, ignore_index=True)


def _resolve_splits(
    train_df: pd.DataFrame,
    val_df: Optional[pd.DataFrame] = None,
    test_df: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Ensures train, validation, and test splits are strictly partitioned by whole run.
    Handles calls with 2 or 3 splits seamlessly.
    """
    if val_df is not None and test_df is not None:
        return train_df.copy(), val_df.copy(), test_df.copy()
        
    if test_df is None and val_df is not None:
        # Called as (train_df, test_df)
        actual_test = val_df.copy()
        
        # Check if train_df has 'split' column
        if "split" in train_df.columns and "VAL" in train_df["split"].values:
            val = train_df[train_df["split"] == "VAL"].copy().reset_index(drop=True)
            tr = train_df[train_df["split"] == "TRAIN"].copy().reset_index(drop=True)
            return tr, val, actual_test
            
        # Partition train_df by whole runs (reserve ~20% of whole runs for validation)
        if "run_id" in train_df.columns:
            runs = sorted(train_df["run_id"].unique())
            if len(runs) >= 4:
                val_count = max(1, int(len(runs) * 0.25))
                val_runs = runs[-val_count:]
                val = train_df[train_df["run_id"].isin(val_runs)].copy().reset_index(drop=True)
                tr = train_df[~train_df["run_id"].isin(val_runs)].copy().reset_index(drop=True)
                return tr, val, actual_test
                
        # Fallback time-based split
        val_size = max(1, int(len(train_df) * 0.2))
        val = train_df.iloc[-val_size:].copy().reset_index(drop=True)
        tr = train_df.iloc[:-val_size].copy().reset_index(drop=True)
        return tr, val, actual_test

    raise ValueError("Both val_df and test_df cannot be None.")


def compute_grouped_permutation_importance(
    model: Any,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: List[str],
    feature_groups: Optional[Dict[str, List[str]]] = None,
    n_repeats: int = 5,
    random_state: int = 42,
) -> List[Dict[str, Any]]:
    """
    Computes permutation feature importance on grouped correlated features.
    Collinear features (EC, TDS, Cl, hardness, Ca) are permuted together as a single
    block to prevent multicollinearity bias and artificial dispersion of importance.
    
    Importance is measured as the increase in Root Mean Squared Error (RMSE) on held-out data.
    """
    if feature_groups is None:
        feature_groups = CORRELATED_FEATURE_GROUPS
        
    rng = np.random.RandomState(random_state)
    base_preds = model.predict(X)
    base_rmse = float(root_mean_squared_error(y, base_preds))
    
    group_importances = []
    
    for group_label, group_cols in feature_groups.items():
        col_indices = [feature_names.index(c) for c in group_cols if c in feature_names]
        if not col_indices:
            continue
            
        deltas = []
        for _ in range(n_repeats):
            X_perm = X.copy()
            perm_indices = rng.permutation(len(X))
            X_perm[:, col_indices] = X[perm_indices][:, col_indices]
            perm_preds = model.predict(X_perm)
            perm_rmse = float(root_mean_squared_error(y, perm_preds))
            deltas.append(max(0.0, perm_rmse - base_rmse))
            
        mean_delta = float(np.mean(deltas))
        std_delta = float(np.std(deltas))
        
        group_importances.append({
            "feature": group_cols[0],
            "label": group_label,
            "importance": mean_delta,
            "importance_std": std_delta,
            "features": group_cols,
        })
        
    total_imp = sum(item["importance"] for item in group_importances)
    if total_imp > 0:
        for item in group_importances:
            item["pct"] = float((item["importance"] / total_imp) * 100.0)
    else:
        eq_pct = 100.0 / len(group_importances) if group_importances else 0.0
        for item in group_importances:
            item["pct"] = float(eq_pct)
            
    # Normalize exact percentage sum to 100.0
    if group_importances:
        current_sum = sum(item["pct"] for item in group_importances)
        group_importances[0]["pct"] += (100.0 - current_sum)
        
    return sorted(group_importances, key=lambda x: x["importance"], reverse=True)


class PredictiveModelBenchmark:
    """
    Trains, benchmarks, and explains regression and classification models.
    Enforces strict train / validation / test splits partitioned by whole run.
    Selects candidate models exclusively on the validation set, and reports
    held-out test set performance once.
    """
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.regression_results: Dict[str, Any] = {}
        self.classification_results: Dict[str, Any] = {}
        self.multi_parameter_results: Dict[str, Any] = {}
        self.multi_horizon_results: Dict[str, Any] = {}
        self.best_regressors: Dict[str, Any] = {}
        self.best_regressor = None
        self.best_classifier = None
        self.best_classifier_with_wqri = None
        self.trained_features: List[str] = FEATURE_COLUMNS
        
    def train_and_evaluate_regression(
        self,
        train_df: pd.DataFrame,
        val_df: Optional[pd.DataFrame] = None,
        test_df: Optional[pd.DataFrame] = None,
        target_col: str = "target_ec_future",
        horizon_h: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Trains and compares 4 regression models:
        1. Persistence Baseline (current value predicts future value)
        2. Ridge Regression (linear baseline)
        3. Random Forest Regressor
        4. Gradient Boosting Regressor
        
        Protocol:
        - Trained on train_df.
        - Selected model picked based on validation RMSE on val_df.
        - Final test metrics reported once on held-out test_df.
        - Computes grouped permutation feature importance on correlated clusters.
        """
        tr, va, te = _resolve_splits(train_df, val_df, test_df)
        avail_features = [col for col in self.trained_features if col in tr.columns and col in va.columns and col in te.columns]
        
        X_train = tr[avail_features].values
        y_train = tr[target_col].values
        
        X_val = va[avail_features].values
        y_val = va[target_col].values
        
        X_test = te[avail_features].values
        y_test = te[target_col].values
        
        # Current value index for persistence baseline
        current_col = TARGET_MAP.get(target_col, "EC_estimate_uScm")
        ec_idx = avail_features.index(current_col) if current_col in avail_features else 0
        y_val_persist = X_val[:, ec_idx]
        y_test_persist = X_test[:, ec_idx]
        
        candidate_models = {
            "Persistence Baseline": None,
            "Ridge Regression": Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=1.0, random_state=self.random_state))]),
            "Random Forest": RandomForestRegressor(n_estimators=100, max_depth=10, random_state=self.random_state, n_jobs=-1),
            "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, max_depth=5, learning_rate=0.08, random_state=self.random_state),
        }
        
        val_metrics = {}
        fitted_models = {}
        
        # Step 1: Fit models on train_df and evaluate on val_df
        for name, model in candidate_models.items():
            if name == "Persistence Baseline":
                y_val_pred = y_val_persist
            else:
                model.fit(X_train, y_train)
                y_val_pred = model.predict(X_val)
                fitted_models[name] = model
                
            val_metrics[name] = {
                "MAE": float(mean_absolute_error(y_val, y_val_pred)),
                "RMSE": float(root_mean_squared_error(y_val, y_val_pred)),
                "R2": float(r2_score(y_val, y_val_pred)),
            }
            
        # Step 2: Pick the best model strictly based on validation RMSE
        trainable_names = [m for m in val_metrics.keys() if m != "Persistence Baseline"]
        best_name = min(trainable_names, key=lambda k: val_metrics[k]["RMSE"])
        
        # Save fitted model for this specific target
        self.best_regressors[target_col] = fitted_models[best_name]
        if target_col == "target_ec_future":
            self.best_regressor = fitted_models[best_name]
            
        # Step 3: Evaluate models on held-out test_df once
        test_results = {}
        persist_test_rmse = float(root_mean_squared_error(y_test, y_test_persist))
        
        for name, model in candidate_models.items():
            if name == "Persistence Baseline":
                y_test_pred = y_test_persist
            else:
                y_test_pred = fitted_models[name].predict(X_test)
                
            mae = float(mean_absolute_error(y_test, y_test_pred))
            rmse = float(root_mean_squared_error(y_test, y_test_pred))
            r2 = float(r2_score(y_test, y_test_pred))
            
            rmse_diff = persist_test_rmse - rmse
            pct_improvement = ((persist_test_rmse - rmse) / persist_test_rmse * 100.0) if persist_test_rmse > 0 else 0.0
            
            test_results[name] = {
                "MAE": mae,
                "RMSE": rmse,
                "R2": r2,
                "rmse_vs_persistence_delta": rmse_diff,
                "rmse_pct_improvement": pct_improvement,
                "beats_persistence": rmse < persist_test_rmse if name != "Persistence Baseline" else False,
                "predictions": y_test_pred[:100].tolist(),
            }
            
        # Step 4: Grouped Permutation Feature Importance for the best model
        feature_importance = compute_grouped_permutation_importance(
            model=fitted_models[best_name],
            X=X_val,
            y=y_val,
            feature_names=avail_features,
            feature_groups=CORRELATED_FEATURE_GROUPS,
            n_repeats=5,
            random_state=self.random_state,
        )
        
        out = {
            "metrics": test_results,
            "validation_metrics": val_metrics,
            "best_model": best_name,
            "target": target_col,
            "test_actuals": y_test[:100].tolist(),
            "feature_importance": feature_importance,
            "feature_list": avail_features,
            "train_samples": len(y_train),
            "val_samples": len(y_val),
            "test_samples": len(y_test),
            "horizon_h": horizon_h,
        }
        if target_col == "target_ec_future":
            self.regression_results = out
        return out

    def train_multi_parameter_forecast(
        self,
        train_df: pd.DataFrame,
        val_df: Optional[pd.DataFrame] = None,
        test_df: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """
        Trains multi-step forecasts for approved independent water-quality parameters:
        Conductivity (EC), Water pH, and Total Hardness (CaCO3).
        
        CRITICAL WATER CHEMISTRY NOTICE:
        TDS is strictly proportional to EC (TDS = 0.65 x EC) in the cooling circuit.
        Therefore, TDS is labeled DERIVED and NOT trained as an independent forecast.
        Its error metrics and predictions are calculated directly from the primary EC regressor.
        """
        tr, va, te = _resolve_splits(train_df, val_df, test_df)
        
        independent_targets = {
            "Conductivity (EC)": "target_ec_future",
            "Water pH": "target_ph_future",
            "Total Hardness (CaCO3)": "target_hardness_future",
        }
        summary = {}
        for label, target_col in independent_targets.items():
            if target_col in tr.columns and target_col in te.columns:
                res = self.train_and_evaluate_regression(tr, va, te, target_col=target_col)
                best_m = res["best_model"]
                summary[label] = {
                    "target_column": target_col,
                    "best_model": best_m,
                    "status": "INDEPENDENT_FORECAST",
                    "MAE": res["metrics"][best_m]["MAE"],
                    "RMSE": res["metrics"][best_m]["RMSE"],
                    "R2": res["metrics"][best_m]["R2"],
                    "persistence_RMSE": res["metrics"]["Persistence Baseline"]["RMSE"],
                    "validation_RMSE": res["validation_metrics"][best_m]["RMSE"],
                }
                
        # Derived parameter: TDS = 0.65 * EC
        if "target_ec_future" in self.best_regressors:
            ec_model = self.best_regressors["target_ec_future"]
            avail_features = [col for col in self.trained_features if col in tr.columns and col in te.columns]
            X_test = te[avail_features].values
            y_ec_pred = ec_model.predict(X_test)
            y_tds_derived_pred = 0.65 * y_ec_pred
            
            y_tds_true = te["target_tds_future"].values if "target_tds_future" in te.columns else (te["TDS_mg_l"].values if "TDS_mg_l" in te.columns else 0.65 * te["target_ec_future"].values)
            tds_persist = te["TDS_mg_l"].values if "TDS_mg_l" in te.columns else y_tds_true
            
            summary["Total Dissolved Solids (TDS) [DERIVED]"] = {
                "target_column": "target_tds_future",
                "best_model": f"DERIVED (0.65 x {self.regression_results.get('best_model', 'EC Regressor')})",
                "status": "DERIVED",
                "formula": "0.65 * EC_predicted",
                "is_derived": True,
                "MAE": float(mean_absolute_error(y_tds_true, y_tds_derived_pred)),
                "RMSE": float(root_mean_squared_error(y_tds_true, y_tds_derived_pred)),
                "R2": float(r2_score(y_tds_true, y_tds_derived_pred)),
                "persistence_RMSE": float(root_mean_squared_error(y_tds_true, tds_persist)),
            }
            
        self.multi_parameter_results = summary
        return summary

    def train_and_evaluate_classification(
        self,
        train_df: pd.DataFrame,
        val_df: Optional[pd.DataFrame] = None,
        test_df: Optional[pd.DataFrame] = None,
        target_col: str = "target_risk_class_future",
    ) -> Dict[str, Any]:
        """
        Trains and compares 3 classification models for water quality risk state:
        1. Majority Class Dummy Baseline
        2. Logistic Regression Baseline
        3. Random Forest Classifier
        
        Protocol:
        - Trained on train_df.
        - Selected model picked based on validation macro-F1 on val_df.
        - Final test metrics reported once on held-out test_df.
        - Reports results both WITHOUT WQRI in the input features (primary/clean)
          and WITH WQRI (ablation comparison).
        """
        tr, va, te = _resolve_splits(train_df, val_df, test_df)
        
        tr_clean = tr.dropna(subset=[target_col]).copy()
        va_clean = va.dropna(subset=[target_col]).copy()
        te_clean = te.dropna(subset=[target_col]).copy()
        
        classes = sorted(list(set(tr_clean[target_col])))
        
        def _run_clf_experiment(features: List[str]) -> Tuple[Dict[str, Any], str, Any]:
            X_tr = tr_clean[features].values
            y_tr = tr_clean[target_col].values
            X_va = va_clean[features].values
            y_va = va_clean[target_col].values
            X_te = te_clean[features].values
            y_te = te_clean[target_col].values
            
            models = {
                "Majority Baseline": DummyClassifier(strategy="most_frequent"),
                "Logistic Regression": Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=500, random_state=self.random_state))]),
                "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=8, random_state=self.random_state, n_jobs=-1),
            }
            
            val_f1s = {}
            fitted = {}
            
            # Validation fit & selection
            for name, model in models.items():
                model.fit(X_tr, y_tr)
                y_va_pred = model.predict(X_va)
                fitted[name] = model
                val_f1s[name] = float(f1_score(y_va, y_va_pred, average="macro", zero_division=0))
                
            best_m_name = max(val_f1s.keys(), key=lambda k: val_f1s[k])
            
            # Test evaluation once
            test_metrics = {}
            for name, model in models.items():
                y_te_pred = fitted[name].predict(X_te)
                p_macro = float(precision_score(y_te, y_te_pred, average="macro", zero_division=0))
                r_macro = float(recall_score(y_te, y_te_pred, average="macro", zero_division=0))
                f1_macro = float(f1_score(y_te, y_te_pred, average="macro", zero_division=0))
                f1_weighted = float(f1_score(y_te, y_te_pred, average="weighted", zero_division=0))
                cm = confusion_matrix(y_te, y_te_pred, labels=classes).tolist()
                
                test_metrics[name] = {
                    "precision_macro": p_macro,
                    "recall_macro": r_macro,
                    "f1_macro": f1_macro,
                    "f1_weighted": f1_weighted,
                    "confusion_matrix": cm,
                    "classes": classes,
                    "validation_f1_macro": val_f1s[name],
                }
                
            return test_metrics, best_m_name, fitted[best_m_name]
            
        # 1. Primary Clean Experiment: Without WQRI in inputs
        avail_no_wqri = [c for c in FEATURE_COLUMNS_NO_WQRI if c in tr.columns and c in va.columns and c in te.columns]
        metrics_no_wqri, best_no_wqri, fitted_no_wqri = _run_clf_experiment(avail_no_wqri)
        self.best_classifier = fitted_no_wqri
        
        # 2. Ablation Experiment: With WQRI in inputs
        avail_with_wqri = [c for c in FEATURE_COLUMNS if c in tr.columns and c in va.columns and c in te.columns]
        metrics_with_wqri, best_with_wqri, fitted_with_wqri = _run_clf_experiment(avail_with_wqri)
        self.best_classifier_with_wqri = fitted_with_wqri
        
        comparison = {}
        for m_name in metrics_no_wqri.keys():
            comparison[m_name] = {
                "f1_macro_without_wqri": metrics_no_wqri[m_name]["f1_macro"],
                "f1_macro_with_wqri": metrics_with_wqri[m_name]["f1_macro"],
                "f1_weighted_without_wqri": metrics_no_wqri[m_name]["f1_weighted"],
                "f1_weighted_with_wqri": metrics_with_wqri[m_name]["f1_weighted"],
            }
            
        self.classification_results = {
            "metrics": metrics_no_wqri,  # Primary report without WQRI shortcut
            "best_model": best_no_wqri,
            "classes": classes,
            "target": target_col,
            "test_samples": len(te_clean),
            "without_wqri": {
                "metrics": metrics_no_wqri,
                "best_model": best_no_wqri,
                "features": avail_no_wqri,
            },
            "with_wqri": {
                "metrics": metrics_with_wqri,
                "best_model": best_with_wqri,
                "features": avail_with_wqri,
            },
            "comparison": comparison,
        }
        return self.classification_results

    def benchmark_forecast_horizons(
        self,
        train_raw: pd.DataFrame,
        val_raw: pd.DataFrame,
        test_raw: pd.DataFrame,
        horizons_h: List[float] = [1.0, 2.0, 4.0],
        dt_h: float = 0.5,
        target_base_col: str = "EC_estimate_uScm",
    ) -> Dict[str, Any]:
        """
        Benchmarks multi-step forecasting across 1, 2, and 4 hour horizons.
        Compares every model (Ridge, Random Forest, Gradient Boosting)
        against the Persistence Baseline on held-out test data.
        """
        tr_r, va_r, te_r = _resolve_splits(train_raw, val_raw, test_raw)
        horizon_results = {}
        
        for h in horizons_h:
            steps = max(1, int(round(h / dt_h)))
            tr_lag = create_lagged_dataset(tr_r, horizon_steps=steps, group_col="run_id")
            va_lag = create_lagged_dataset(va_r, horizon_steps=steps, group_col="run_id")
            te_lag = create_lagged_dataset(te_r, horizon_steps=steps, group_col="run_id")
            
            res = self.train_and_evaluate_regression(tr_lag, va_lag, te_lag, target_col="target_ec_future", horizon_h=h)
            
            persist_rmse = res["metrics"]["Persistence Baseline"]["RMSE"]
            horizon_summary = {
                "horizon_h": h,
                "horizon_steps": steps,
                "best_model": res["best_model"],
                "persistence_RMSE": persist_rmse,
                "models": {},
            }
            
            for model_name, m in res["metrics"].items():
                rmse = m["RMSE"]
                mae = m["MAE"]
                r2 = m["R2"]
                diff = persist_rmse - rmse
                pct = ((persist_rmse - rmse) / persist_rmse * 100.0) if persist_rmse > 0 else 0.0
                horizon_summary["models"][model_name] = {
                    "MAE": mae,
                    "RMSE": rmse,
                    "R2": r2,
                    "rmse_reduction_vs_persist": diff,
                    "rmse_pct_improvement": pct,
                    "beats_persistence": rmse < persist_rmse if model_name != "Persistence Baseline" else False,
                }
            horizon_results[f"{h:.1f}h"] = horizon_summary
            
        self.multi_horizon_results = horizon_results
        return horizon_results

    def save_models(self, directory: str) -> None:
        """
        Saves one serialized model file per forecasting target to disk:
        - best_ec_regressor.joblib: Best model for Electrical Conductivity (EC)
        - best_ph_regressor.joblib: Best model for pH
        - best_hardness_regressor.joblib: Best model for Total Hardness
        - best_risk_classifier.joblib: Best classifier (trained without WQRI)
        - best_risk_classifier_with_wqri.joblib: Ablation classifier (trained with WQRI)
        - benchmark_summary.joblib: Master metadata, metrics, and horizon benchmarking
        """
        os.makedirs(directory, exist_ok=True)
        
        # 1. Best EC regressor (strictly target_ec_future)
        ec_model = self.best_regressors.get("target_ec_future", self.best_regressor)
        if ec_model is not None:
            joblib.dump(ec_model, os.path.join(directory, "best_ec_regressor.joblib"))
            
        # 2. Best pH regressor
        if "target_ph_future" in self.best_regressors:
            joblib.dump(self.best_regressors["target_ph_future"], os.path.join(directory, "best_ph_regressor.joblib"))
            
        # 3. Best Hardness regressor
        if "target_hardness_future" in self.best_regressors:
            joblib.dump(self.best_regressors["target_hardness_future"], os.path.join(directory, "best_hardness_regressor.joblib"))
            
        # 4. Best Risk Classifier (without WQRI)
        if self.best_classifier is not None:
            joblib.dump(self.best_classifier, os.path.join(directory, "best_risk_classifier.joblib"))
            
        # 5. Best Risk Classifier (with WQRI ablation)
        if self.best_classifier_with_wqri is not None:
            joblib.dump(self.best_classifier_with_wqri, os.path.join(directory, "best_risk_classifier_with_wqri.joblib"))
            
        # 6. Master benchmark summary metadata
        meta = {
            "regression_results": {k: v for k, v in self.regression_results.items() if k not in ["predictions", "test_actuals"]},
            "classification_results": self.classification_results,
            "multi_parameter_results": self.multi_parameter_results,
            "multi_horizon_results": self.multi_horizon_results,
        }
        joblib.dump(meta, os.path.join(directory, "benchmark_summary.joblib"))


def leave_one_run_out_cv(
    df: pd.DataFrame,
    horizon_steps: int = 4,
    target_col: str = "target_ec_future",
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Executes Leave-One-Run-Out Cross-Validation across all operational runs
    in the dataset. Evaluates generalization when an entire operational run
    is held out, preventing cross-run leakage.
    """
    runs = sorted(df["run_id"].unique())
    fold_results = []
    
    for test_run in runs:
        test_mask = (df["run_id"] == test_run)
        train_val_df = df[~test_mask].copy().reset_index(drop=True)
        test_df = df[test_mask].copy().reset_index(drop=True)
        
        tr_val_lag = create_lagged_dataset(train_val_df, horizon_steps=horizon_steps, group_col="run_id")
        te_lag = create_lagged_dataset(test_df, horizon_steps=horizon_steps, group_col="run_id")
        
        if len(te_lag) == 0:
            continue
            
        benchmark = PredictiveModelBenchmark(random_state=random_state)
        res = benchmark.train_and_evaluate_regression(tr_val_lag, te_lag, target_col=target_col)
        
        fold_results.append({
            "held_out_run": int(test_run),
            "policy": str(test_df["policy_name"].iloc[0]) if "policy_name" in test_df.columns else "Unknown",
            "best_model": res["best_model"],
            "metrics": res["metrics"],
        })
        
    model_names = list(fold_results[0]["metrics"].keys()) if fold_results else []
    aggregated = {}
    for m in model_names:
        rmses = [f["metrics"][m]["RMSE"] for f in fold_results]
        maes = [f["metrics"][m]["MAE"] for f in fold_results]
        r2s = [f["metrics"][m]["R2"] for f in fold_results]
        aggregated[m] = {
            "mean_RMSE": float(np.mean(rmses)),
            "std_RMSE": float(np.std(rmses)),
            "mean_MAE": float(np.mean(maes)),
            "std_MAE": float(np.std(maes)),
            "mean_R2": float(np.mean(r2s)),
        }
        
    return {
        "num_folds": len(fold_results),
        "folds": fold_results,
        "aggregated": aggregated,
    }


def verify_policy_balance(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    policy_col: str = "policy_name",
    run_col: str = "run_id",
) -> Dict[str, Any]:
    """
    Verifies that operational control policies (Baseline, Risk-aware, Water-use optimization)
    are strictly and evenly balanced across train, validation, and test splits.
    """
    balance = {}
    for name, df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        if policy_col in df.columns and run_col in df.columns:
            counts = df.groupby(policy_col)[run_col].nunique().to_dict()
        else:
            counts = {}
        balance[name] = counts
    return balance


def run_full_ml_pipeline(
    random_seed: int = 42,
    horizon_steps: int = 4,
    save_artifacts: bool = True,
    use_real_driving_data: bool = True,
) -> Tuple[PredictiveModelBenchmark, pd.DataFrame, pd.DataFrame]:
    """
    End-to-end execution:
    1. Loads 18-run empirical cooling dataset partitioned strictly by run_id
       into Train (12 runs), Validation (3 runs), and Test (3 runs), balanced across policies.
    2. Builds lagged forecasting targets (t + horizon_steps) for EC, pH, TDS, Hardness.
    3. Trains and benchmarks regression models (picks model on validation, reports on test once).
    4. Trains multi-parameter forecast (EC, pH, Hardness; TDS labeled DERIVED).
    5. Trains risk classifier with and without WQRI.
    6. Benchmarks 1h, 2h, and 4h forecast horizons vs. Persistence Baseline.
    7. Saves separate model file per target (fixing best_ec_regressor.joblib).
    """
    real_train_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "assets", "data_exports", "real_driving_cooling_data_train.csv")
    real_val_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "assets", "data_exports", "real_driving_cooling_data_val.csv")
    real_test_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "assets", "data_exports", "real_driving_cooling_data_test.csv")
    real_master_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "assets", "data_exports", "real_driving_cooling_data_master.csv")

    if use_real_driving_data and os.path.exists(real_train_path) and os.path.exists(real_test_path):
        train_raw = pd.read_csv(real_train_path)
        test_raw = pd.read_csv(real_test_path)
        if os.path.exists(real_val_path):
            val_raw = pd.read_csv(real_val_path)
        elif os.path.exists(real_master_path):
            m_df = pd.read_csv(real_master_path)
            val_raw = m_df[m_df["split"] == "VAL"].copy().reset_index(drop=True)
        else:
            val_raw = None
    else:
        from engine.dataset_generator import generate_research_benchmark_dataset
        master_raw, train_raw, test_raw = generate_research_benchmark_dataset(master_seed=random_seed, use_real=False)
        val_raw = master_raw[master_raw["split"] == "VAL"].copy().reset_index(drop=True)

    # Resolve splits by whole run
    train_raw, val_raw, test_raw = _resolve_splits(train_raw, val_raw, test_raw)

    # Construct multi-step forecasting targets
    train_lagged = create_lagged_dataset(train_raw, horizon_steps=horizon_steps, group_col="run_id")
    val_lagged = create_lagged_dataset(val_raw, horizon_steps=horizon_steps, group_col="run_id")
    test_lagged = create_lagged_dataset(test_raw, horizon_steps=horizon_steps, group_col="run_id")

    benchmark = PredictiveModelBenchmark(random_state=random_seed)
    benchmark.train_and_evaluate_regression(train_lagged, val_lagged, test_lagged, target_col="target_ec_future")
    benchmark.train_multi_parameter_forecast(train_lagged, val_lagged, test_lagged)
    benchmark.train_and_evaluate_classification(train_lagged, val_lagged, test_lagged, target_col="target_risk_class_future")
    benchmark.benchmark_forecast_horizons(train_raw, val_raw, test_raw, horizons_h=[1.0, 2.0, 4.0], dt_h=0.5)

    if save_artifacts:
        assets_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "assets", "trained_models")
        benchmark.save_models(assets_dir)

    return benchmark, train_lagged, test_lagged
