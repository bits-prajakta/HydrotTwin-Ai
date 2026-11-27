"""
Unit tests for HYDROTWIN-AI visualization and scenario modules.
"""

import unittest
import json
import pandas as pd

from engine.models import DEFAULT_CONFIG
from engine.physics import simulate_system
from engine.scenarios import SCENARIOS, get_scenario_config
from engine.sensitivity import run_parameter_sweep
from visualization.twin_3d import generate_3d_twin_html
from visualization.twin_2d import generate_2d_pnd_html
from engine.recommender import get_cooling_recommendation


class TestVisualizationAndScenarios(unittest.TestCase):

    def setUp(self):
        self.config = dict(DEFAULT_CONFIG)
        self.config["duration_h"] = 12.0
        self.config["dt_h"] = 1.0
        self.df = simulate_system(self.config)

    def test_3d_twin_html_generation(self):
        """Verify 3D digital twin HTML contains essential Three.js and telemetry elements."""
        html = generate_3d_twin_html(self.df, self.config, initial_step=0)
        self.assertIn("<!DOCTYPE html>", html)
        self.assertIn("THREE.WebGLRenderer", html)
        self.assertIn("OrbitControls", html)
        self.assertIn("SIM_DATA", html)
        self.assertIn("waterMesh", html)
        self.assertIn("makeupValve", html)
        self.assertIn("blowdownValve", html)
        self.assertIn("vaporPoints", html)
        self.assertIn("hud-time", html)

    def test_2d_pnd_html_generation(self):
        """Verify 2D P&ID HTML contains Canvas and engineering schematic elements."""
        html = generate_2d_pnd_html(self.df, self.config, initial_step=0)
        self.assertIn("<!DOCTYPE html>", html)
        self.assertIn("pid-canvas", html)
        self.assertIn("SIM_DATA", html)
        self.assertIn("RECIRCULATING BASIN", html)
        self.assertIn("MAKEUP TANK", html)
        self.assertIn("FCV-101", html)
        self.assertIn("BDV-201", html)

    def test_all_scenarios_simulate_successfully(self):
        """Verify all standardized operational scenarios run and produce valid output."""
        for name in SCENARIOS.keys():
            sc_cfg = get_scenario_config(name, self.config)
            df = simulate_system(sc_cfg)
            self.assertGreater(len(df), 0)
            self.assertTrue(df["basin_volume_m3"].notna().all())
            self.assertTrue(df["EC_estimate_uScm"].notna().all())
            self.assertTrue(df["WQRI_provisional"].notna().all())

    def test_sensitivity_parameter_sweep(self):
        """Verify sensitivity parameter sweep produces non-empty DataFrame with swept values."""
        sweep_values = [5.0, 10.0, 15.0]
        sweep_df = run_parameter_sweep(self.config, "thermal_load", sweep_values)
        self.assertEqual(len(sweep_df), 3)
        self.assertIn("thermal_load", sweep_df.columns)
        self.assertIn("total_makeup_m3", sweep_df.columns)
        self.assertIn("avg_ec_uScm", sweep_df.columns)

    def test_cooling_recommendation_engine(self):
        """
        Verify prescriptive AI recommender:
        (a) outputs a ranked water source
        (b) outputs a replacement time and duration
        (c) outputs a plain-text reason
        """
        rec = get_cooling_recommendation(self.config, self.df)
        
        # (a) Ranked water source
        self.assertIn("recommended_source", rec)
        self.assertIn("ranked_candidates", rec)
        self.assertGreater(len(rec["ranked_candidates"]), 0)
        self.assertEqual(rec["recommended_source"]["rank"], 1)
        self.assertIn("source_name", rec["recommended_source"])
        self.assertIn("suitability_score", rec["recommended_source"])
        
        # (b) Replacement time and duration
        self.assertIn("replacement_schedule", rec)
        sched = rec["replacement_schedule"]
        self.assertIn("scheduled_time_h", sched)
        self.assertIn("recommended_duration_h", sched)
        self.assertIn("estimated_purge_volume_m3", sched)
        self.assertIn(sched["urgency"], ["LOW", "MODERATE", "HIGH"])
        self.assertGreater(sched["recommended_duration_h"], 0.0)
        
        # (c) Plain-text reason
        self.assertIn("rationale_text", rec)
        self.assertIsInstance(rec["rationale_text"], str)
        self.assertGreater(len(rec["rationale_text"]), 50)
        self.assertIn(rec["recommended_source"]["source_name"], rec["rationale_text"])

    def test_recommender_uses_ml_forecast_for_replacement_schedule(self):
        """
        Verify that compute_replacement_schedule integrates the predictive ML model
        into the recommendation pipeline to identify the proactive threshold crossing.
        """
        from engine.recommender import compute_replacement_schedule
        
        # High thermal load triggers proactive dilution earlier
        cfg = dict(self.config, thermal_load=15.0, duration_h=48.0)
        high_load_df = simulate_system(cfg)
        
        sched = compute_replacement_schedule(high_load_df, cfg)
        self.assertTrue(sched["ml_forecast_used"], "Recommender should use ML forward forecast when available")
        self.assertIn("predicted_crossing_wqri", sched)
        self.assertIn("proactive_threshold", sched)
        self.assertLessEqual(sched["scheduled_time_h"], cfg["duration_h"])
        self.assertIn("ML forecast", sched["status_note"])

    def test_factor_chart_uses_real_scoring_weights(self):
        """
        Verify that the factor contribution breakdown uses real scoring weights (e.g. 45%, 30%, 25%),
        not hardcoded fake percentages, and adapts to custom weights.
        """
        # Default scoring weights: 45% WQRI, 30% Cost, 25% Water
        rec_default = get_cooling_recommendation(self.config, self.df)
        factors = rec_default["factor_contributions"]
        self.assertEqual(len(factors), 3)
        
        wqri_factor = next(f for f in factors if "WQRI" in f["factor"])
        cost_factor = next(f for f in factors if "Cost" in f["factor"])
        water_factor = next(f for f in factors if "Freshwater" in f["factor"] or "Conservation" in f["factor"])
        
        self.assertEqual(wqri_factor["importance_pct"], 45.0)
        self.assertEqual(cost_factor["importance_pct"], 30.0)
        self.assertEqual(water_factor["importance_pct"], 25.0)
        self.assertAlmostEqual(sum(f["importance_pct"] for f in factors), 100.0, delta=0.1)
        
        # Custom scoring weights test
        custom_weights = {"wqri_risk": 0.50, "operating_cost": 0.35, "water_preservation": 0.15}
        rec_custom = get_cooling_recommendation(self.config, self.df, weights=custom_weights)
        factors_custom = rec_custom["factor_contributions"]
        
        custom_wqri = next(f for f in factors_custom if "WQRI" in f["factor"])
        custom_cost = next(f for f in factors_custom if "Cost" in f["factor"])
        custom_water = next(f for f in factors_custom if "Freshwater" in f["factor"] or "Conservation" in f["factor"])
        
        self.assertEqual(custom_wqri["importance_pct"], 50.0)
        self.assertEqual(custom_cost["importance_pct"], 35.0)
        self.assertEqual(custom_water["importance_pct"], 15.0)


if __name__ == "__main__":
    unittest.main()
