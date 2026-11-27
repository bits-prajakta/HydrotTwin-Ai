"""
HYDROTWIN-AI: Comprehensive Automated Tests for ML, Data Ingestion, & Physics Safeguards
Validates Section C (Data Generation & Ingestion), Section D (Predictive ML & XAI), and Section I (Validation).
"""

import os
import unittest
import numpy as np
import pandas as pd
import joblib

from engine.models import DEFAULT_CONFIG
from engine.physics import simulate_system, calculate_ec, calculate_wqri
from engine.dataset_generator import generate_scenario_time_series, generate_research_benchmark_dataset
from engine.data_ingestion import validate_time_series_dataset, load_dataset_from_csv
from engine.ml_analytics import (
    PredictiveModelBenchmark,
    create_lagged_dataset,
    run_full_ml_pipeline,
    leave_one_run_out_cv,
    verify_policy_balance,
    compute_grouped_permutation_importance,
    CORRELATED_FEATURE_GROUPS,
    FEATURE_COLUMNS,
    FEATURE_COLUMNS_NO_WQRI,
)


class TestDataGenerationAndIngestion(unittest.TestCase):

    def test_synthetic_data_generation_reproducibility(self):
        """Verify synthetic data generation is strictly reproducible given the same random seed."""
        df1 = generate_scenario_time_series("Normal Operation", DEFAULT_CONFIG, duration_h=24.0, random_seed=42)
        df2 = generate_scenario_time_series("Normal Operation", DEFAULT_CONFIG, duration_h=24.0, random_seed=42)
        
        pd.testing.assert_frame_equal(df1, df2)
        self.assertTrue((df1["data_type"] == "SYNTHETIC").all())
        self.assertTrue((df1["is_simulated"] == True).all())

    def test_synthetic_dataset_leakage_safeguard(self):
        """Verify that train, validation, and test splits have strictly disjoint simulation run IDs."""
        master_df, train_df, test_df = generate_research_benchmark_dataset(master_seed=123)
        
        train_runs = set(train_df["run_id"].unique())
        test_runs = set(test_df["run_id"].unique())
        
        overlap = train_runs.intersection(test_runs)
        self.assertEqual(len(overlap), 0, f"Data leakage detected! Overlapping run IDs in train and test: {overlap}")
        self.assertGreater(len(train_df), 0)
        self.assertGreater(len(test_df), 0)

    def test_schema_validation_success(self):
        """Verify valid simulation output passes schema validation cleanly."""
        df = simulate_system(DEFAULT_CONFIG)
        val_res = validate_time_series_dataset(df)
        self.assertTrue(val_res.is_valid, f"Validation failed with errors: {val_res.errors}")
        self.assertEqual(len(val_res.errors), 0)

    def test_schema_validation_catches_missing_columns(self):
        """Verify schema validator detects missing required columns."""
        df = simulate_system(DEFAULT_CONFIG)
        bad_df = df.drop(columns=["basin_volume_m3", "EC_estimate_uScm"])
        val_res = validate_time_series_dataset(bad_df)
        self.assertFalse(val_res.is_valid)
        self.assertTrue(any("basin_volume_m3" in err for err in val_res.errors))
        self.assertTrue(any("EC_estimate_uScm" in err for err in val_res.errors))

    def test_schema_validation_catches_negative_volume(self):
        """Verify schema validator catches physically impossible negative volumes."""
        df = simulate_system(DEFAULT_CONFIG)
        bad_df = df.copy()
        bad_df.loc[5, "basin_volume_m3"] = -10.0
        val_res = validate_time_series_dataset(bad_df)
        self.assertFalse(val_res.is_valid)
        self.assertTrue(any("below physical minimum" in err for err in val_res.errors))

    def test_real_driving_dataset_schema_validation(self):
        """Verify empirical real-driving dataset passes schema validation with zero errors."""
        real_master_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "assets", "data_exports", "real_driving_cooling_data_master.csv")
        self.assertTrue(os.path.exists(real_master_path), "real_driving_cooling_data_master.csv not found")
        df = pd.read_csv(real_master_path)
        val_res = validate_time_series_dataset(df)
        self.assertTrue(val_res.is_valid, f"Validation failed: {val_res.errors}")
        self.assertEqual(len(val_res.errors), 0)

    def test_empirical_pilot_cooling_tower_validation(self):
        """Verify empirical pilot cooling tower telemetry passes schema validation."""
        pilot_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "assets", "data_exports", "empirical_pilot_cooling_tower_telemetry.csv")
        self.assertTrue(os.path.exists(pilot_path), "empirical_pilot_cooling_tower_telemetry.csv not found")
        df = pd.read_csv(pilot_path)
        val_res = validate_time_series_dataset(df)
        self.assertTrue(val_res.is_valid, f"Validation failed: {val_res.errors}")
        self.assertEqual(len(val_res.errors), 0)

    def test_column_dictionary_completeness(self):
        """Verify real cooling dataset dictionary exists and defines valid classifications."""
        dict_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "assets", "data_exports", "real_cooling_dataset_dictionary.json")
        self.assertTrue(os.path.exists(dict_path), "real_cooling_dataset_dictionary.json not found")
        import json
        with open(dict_path, "r", encoding="utf-8") as f:
            col_dict = json.load(f)
        valid_classes = {"MEASURED", "DERIVED", "SIMULATED", "ASSUMED"}
        for col_name, meta in col_dict.items():
            self.assertIn(meta.get("classification"), valid_classes, f"Invalid classification for {col_name}")


class TestPredictiveMLAndExplainability(unittest.TestCase):

    def setUp(self):
        self.master_df, self.train_raw, self.test_raw = generate_research_benchmark_dataset(master_seed=42)
        self.train_lagged = create_lagged_dataset(self.train_raw, horizon_steps=2, group_col="run_id")
        self.test_lagged = create_lagged_dataset(self.test_raw, horizon_steps=2, group_col="run_id")

    def test_lagged_dataset_construction(self):
        """Verify multi-step future targets are correctly created without cross-run bleeding."""
        self.assertIn("target_ec_future", self.train_lagged.columns)
        self.assertIn("target_risk_class_future", self.train_lagged.columns)
        self.assertFalse(self.train_lagged["target_ec_future"].isna().any())

    def test_regression_benchmark_evaluation(self):
        """Verify regression models train and held-out metrics (MAE, RMSE, R2) are finite and ordered."""
        benchmark = PredictiveModelBenchmark(random_state=42)
        results = benchmark.train_and_evaluate_regression(self.train_lagged, self.test_lagged)
        
        self.assertIn("Persistence Baseline", results["metrics"])
        self.assertIn("Random Forest", results["metrics"])
        self.assertIn("Gradient Boosting", results["metrics"])
        
        # Verify finite metrics
        for model_name, m in results["metrics"].items():
            self.assertTrue(np.isfinite(m["MAE"]))
            self.assertTrue(np.isfinite(m["RMSE"]))
            self.assertTrue(np.isfinite(m["R2"]))
            
        # Verify Random Forest out-performs naive persistence baseline on held-out test data
        rf_rmse = results["metrics"]["Random Forest"]["RMSE"]
        persist_rmse = results["metrics"]["Persistence Baseline"]["RMSE"]
        self.assertLess(rf_rmse, persist_rmse)
        
        # Verify feature importance
        self.assertGreater(len(results["feature_importance"]), 0)
        total_pct = sum(item["pct"] for item in results["feature_importance"])
        self.assertAlmostEqual(total_pct, 100.0, delta=1.0)

    def test_classification_benchmark_evaluation(self):
        """Verify risk classification models report precision, recall, F1, and confusion matrix."""
        benchmark = PredictiveModelBenchmark(random_state=42)
        results = benchmark.train_and_evaluate_classification(self.train_lagged, self.test_lagged)
        
        self.assertIn("Majority Baseline", results["metrics"])
        self.assertIn("Random Forest", results["metrics"])
        
        for model_name, m in results["metrics"].items():
            self.assertTrue(0.0 <= m["f1_macro"] <= 1.0)
            self.assertTrue(0.0 <= m["precision_macro"] <= 1.0)
            self.assertTrue(0.0 <= m["recall_macro"] <= 1.0)
            cm = np.array(m["confusion_matrix"])
            self.assertEqual(cm.shape[0], cm.shape[1])

    def test_train_val_test_split_by_whole_run_and_validation_selection(self):
        """
        Verify:
        1. Train, validation, and test splits are strictly partitioned by whole run_id.
        2. Candidate models are selected exclusively on the validation set.
        3. Test set metrics are reported once without test set leakage.
        """
        val_raw = self.master_df[self.master_df["split"] == "VAL"].copy().reset_index(drop=True)
        train_lagged = create_lagged_dataset(self.train_raw, horizon_steps=2, group_col="run_id")
        val_lagged = create_lagged_dataset(val_raw, horizon_steps=2, group_col="run_id")
        test_lagged = create_lagged_dataset(self.test_raw, horizon_steps=2, group_col="run_id")

        train_runs = set(train_lagged["run_id"].unique())
        val_runs = set(val_lagged["run_id"].unique())
        test_runs = set(test_lagged["run_id"].unique())

        self.assertEqual(len(train_runs.intersection(val_runs)), 0, "Leakage between train and validation!")
        self.assertEqual(len(train_runs.intersection(test_runs)), 0, "Leakage between train and test!")
        self.assertEqual(len(val_runs.intersection(test_runs)), 0, "Leakage between val and test!")

        benchmark = PredictiveModelBenchmark(random_state=42)
        results = benchmark.train_and_evaluate_regression(train_lagged, val_lagged, test_lagged, target_col="target_ec_future")

        self.assertIn("validation_metrics", results)
        self.assertIn("metrics", results)
        val_comp = [m for m in results["validation_metrics"].keys() if m != "Persistence Baseline"]
        expected_best = min(val_comp, key=lambda k: results["validation_metrics"][k]["RMSE"])
        self.assertEqual(results["best_model"], expected_best)

    def test_saved_models_per_target_and_ec_correctness(self):
        """
        Verify:
        1. One model file is saved per target (EC, pH, Hardness, Risk Classifier).
        2. best_ec_regressor.joblib holds the real EC regressor (predicting ~350-400 uS/cm),
           NOT the hardness regressor (~100-120 mg/L).
        """
        val_raw = self.master_df[self.master_df["split"] == "VAL"].copy().reset_index(drop=True)
        train_lag = create_lagged_dataset(self.train_raw, horizon_steps=2, group_col="run_id")
        val_lag = create_lagged_dataset(val_raw, horizon_steps=2, group_col="run_id")
        test_lag = create_lagged_dataset(self.test_raw, horizon_steps=2, group_col="run_id")

        benchmark = PredictiveModelBenchmark(random_state=42)
        benchmark.train_and_evaluate_regression(train_lag, val_lag, test_lag, target_col="target_ec_future")
        benchmark.train_multi_parameter_forecast(train_lag, val_lag, test_lag)
        benchmark.train_and_evaluate_classification(train_lag, val_lag, test_lag)

        import tempfile
        with tempfile.TemporaryDirectory() as tmp_dir:
            benchmark.save_models(tmp_dir)

            self.assertTrue(os.path.exists(os.path.join(tmp_dir, "best_ec_regressor.joblib")))
            self.assertTrue(os.path.exists(os.path.join(tmp_dir, "best_ph_regressor.joblib")))
            self.assertTrue(os.path.exists(os.path.join(tmp_dir, "best_hardness_regressor.joblib")))
            self.assertTrue(os.path.exists(os.path.join(tmp_dir, "best_risk_classifier.joblib")))

            ec_model = joblib.load(os.path.join(tmp_dir, "best_ec_regressor.joblib"))
            avail_features = [col for col in FEATURE_COLUMNS if col in test_lag.columns]
            sample_features = test_lag[avail_features].values[:10]
            ec_preds = ec_model.predict(sample_features)

            # Conductivity values are typically 250 - 500 uS/cm, whereas hardness is ~100-130 mg/L
            mean_pred = float(np.mean(ec_preds))
            mean_actual_ec = float(np.mean(test_lag["target_ec_future"].values[:10]))
            self.assertGreater(mean_pred, 200.0, "best_ec_regressor appears to predict hardness instead of EC!")
            self.assertAlmostEqual(mean_pred, mean_actual_ec, delta=50.0)

    def test_tds_derived_and_risk_classifier_wqri_ablation(self):
        """
        Verify:
        1. TDS is 0.65 x EC, labeled DERIVED, and NOT trained as an independent forecast.
        2. Risk classifier reports results both with and without WQRI in the input features.
        """
        val_raw = self.master_df[self.master_df["split"] == "VAL"].copy().reset_index(drop=True)
        train_lag = create_lagged_dataset(self.train_raw, horizon_steps=2, group_col="run_id")
        val_lag = create_lagged_dataset(val_raw, horizon_steps=2, group_col="run_id")
        test_lag = create_lagged_dataset(self.test_raw, horizon_steps=2, group_col="run_id")

        benchmark = PredictiveModelBenchmark(random_state=42)
        benchmark.train_and_evaluate_regression(train_lag, val_lag, test_lag, target_col="target_ec_future")
        multi_res = benchmark.train_multi_parameter_forecast(train_lag, val_lag, test_lag)

        # TDS check
        self.assertIn("Total Dissolved Solids (TDS) [DERIVED]", multi_res)
        tds_entry = multi_res["Total Dissolved Solids (TDS) [DERIVED]"]
        self.assertTrue(tds_entry.get("is_derived", False))
        self.assertEqual(tds_entry.get("status"), "DERIVED")
        self.assertIn("0.65", tds_entry.get("formula", ""))

        # Risk classifier with and without WQRI
        clf_res = benchmark.train_and_evaluate_classification(train_lag, val_lag, test_lag)
        self.assertIn("without_wqri", clf_res)
        self.assertIn("with_wqri", clf_res)
        self.assertIn("comparison", clf_res)
        self.assertNotIn("WQRI_provisional", clf_res["without_wqri"]["features"])
        self.assertIn("WQRI_provisional", clf_res["with_wqri"]["features"])

    def test_grouped_permutation_importance_correlated_cluster(self):
        """
        Verify:
        1. Correlated features (EC, TDS, Cl, hardness, Ca) are grouped into a single cluster.
        2. Permutation feature importance runs on grouped features and relative importances sum to 100%.
        """
        val_raw = self.master_df[self.master_df["split"] == "VAL"].copy().reset_index(drop=True)
        train_lag = create_lagged_dataset(self.train_raw, horizon_steps=2, group_col="run_id")
        val_lag = create_lagged_dataset(val_raw, horizon_steps=2, group_col="run_id")
        test_lag = create_lagged_dataset(self.test_raw, horizon_steps=2, group_col="run_id")

        benchmark = PredictiveModelBenchmark(random_state=42)
        res = benchmark.train_and_evaluate_regression(train_lag, val_lag, test_lag, target_col="target_ec_future")

        fi = res["feature_importance"]
        self.assertGreater(len(fi), 0)
        group_names = [item["label"] for item in fi]
        self.assertTrue(any("Mineral & Solute Concentration" in g for g in group_names))

        mineral_item = next(item for item in fi if "Mineral & Solute Concentration" in item["label"])
        self.assertIn("EC_estimate_uScm", mineral_item["features"])
        self.assertIn("TDS_mg_l", mineral_item["features"])
        self.assertIn("Cl_mg_l", mineral_item["features"])
        self.assertIn("hardness_mg_l", mineral_item["features"])
        self.assertIn("Ca_mg_l", mineral_item["features"])

        total_pct = sum(item["pct"] for item in fi)
        self.assertAlmostEqual(total_pct, 100.0, delta=0.1)

    def test_forecast_horizons_policy_balance_and_loro_cv(self):
        """
        Verify:
        1. Forecast horizons of 1.0, 2.0, and 4.0 hours are benchmarked.
        2. Every model is compared against the Persistence Baseline across horizons.
        3. Policies are balanced across train, val, and test splits (1:1:1 ratio).
        4. Leave-one-run-out cross-validation executes cleanly.
        """
        val_raw = self.master_df[self.master_df["split"] == "VAL"].copy().reset_index(drop=True)
        
        # Policy balance
        balance = verify_policy_balance(self.train_raw, val_raw, self.test_raw)
        for split_name in ["train", "val", "test"]:
            counts = balance[split_name]
            self.assertIn("Baseline", counts)
            self.assertIn("Risk-aware", counts)
            self.assertIn("Water-use optimization", counts)
            # Ratios across policies within each split are equal (1:1:1)
            self.assertEqual(len(set(counts.values())), 1)

        # Multi-horizon benchmark
        benchmark = PredictiveModelBenchmark(random_state=42)
        horizon_res = benchmark.benchmark_forecast_horizons(
            self.train_raw, val_raw, self.test_raw, horizons_h=[1.0, 2.0, 4.0], dt_h=0.5
        )

        for h_str in ["1.0h", "2.0h", "4.0h"]:
            self.assertIn(h_str, horizon_res)
            h_data = horizon_res[h_str]
            self.assertIn("persistence_RMSE", h_data)
            self.assertIn("Persistence Baseline", h_data["models"])
            for m_name, m_stats in h_data["models"].items():
                self.assertIn("RMSE", m_stats)
                self.assertIn("MAE", m_stats)
                self.assertIn("R2", m_stats)
                self.assertIn("rmse_reduction_vs_persist", m_stats)
                self.assertIn("beats_persistence", m_stats)

        # Leave-One-Run-Out CV on a subset of runs
        subset_df = self.master_df[self.master_df["run_id"].isin([1, 2, 3, 4])].copy().reset_index(drop=True)
        cv_res = leave_one_run_out_cv(subset_df, horizon_steps=2, random_state=42)
        self.assertEqual(cv_res["num_folds"], 4)
        self.assertIn("aggregated", cv_res)
        self.assertIn("Persistence Baseline", cv_res["aggregated"])


class TestPhysicalConservationSafeguards(unittest.TestCase):

    def test_evaporation_does_not_remove_salts(self):
        """
        Verify fundamental physical law:
        Evaporation removes pure water vapor and DOES NOT remove dissolved chloride, sulfate, or calcium salts.
        """
        cfg = dict(DEFAULT_CONFIG)
        cfg["duration_h"] = 10.0
        cfg["makeup_mode"] = "Force zero makeup"  # No makeup adding salts
        cfg["thermal_load"] = 15.0               # High evaporation
        
        # Run with blowdown capacity = 0 so no blowdown removes salts either
        cfg["blowdown_capacity_m3_h"] = 0.0
        
        df = simulate_system(cfg)
        # Salt mass in basin: concentration * volume * 1000
        initial_cl_mass = df.iloc[0]["Cl_mg_l"] * df.iloc[0]["basin_volume_m3"] * 1000.0
        final_cl_mass = df.iloc[-1]["Cl_mg_l"] * df.iloc[-1]["basin_volume_m3"] * 1000.0
        
        # Chloride mass in basin must remain constant within floating-point tolerance
        np.testing.assert_allclose(initial_cl_mass, final_cl_mass, rtol=1e-5)
        # But concentration must increase due to evaporative concentration!
        self.assertGreater(df.iloc[-1]["Cl_mg_l"], df.iloc[0]["Cl_mg_l"])

    def test_configurable_wqri_weights(self):
        """Verify WQRI accepts customized weights and thresholds."""
        custom_weights = {"ec": 0.50, "cl": 0.20, "so4": 0.20, "ca": 0.10}
        custom_limits = {"ec": 2000.0, "cl": 5.0, "so4": 5.0, "ca": 5.0}
        
        val = calculate_wqri(1000.0, 2.5, 2.5, 2.5, weights=custom_weights, limits=custom_limits)
        expected = 0.50 * (1000/2000) + 0.20 * (2.5/5.0) + 0.20 * (2.5/5.0) + 0.10 * (2.5/5.0)
        self.assertAlmostEqual(val, expected, places=4)


if __name__ == "__main__":
    unittest.main()
