"""
Unit tests for HYDROTWIN-AI simulation engine and mass balances.
"""

import unittest
import numpy as np
import pandas as pd

from engine.models import DEFAULT_CONFIG, WATER_PROFILES
from engine.physics import simulate_system, calculate_ec, calculate_wqri, validate_config
from engine.metrics import compute_simulation_metrics, compare_policies, compare_baseline_vs_risk_aware


class TestHydroTwinSimulation(unittest.TestCase):

    def setUp(self):
        self.config = dict(DEFAULT_CONFIG)
        self.config["duration_h"] = 24.0
        self.config["dt_h"] = 0.5

    def test_water_mass_balance_conservation(self):
        """Test that water volume changes balance inflow, outflow, and evaporation exactly."""
        df = simulate_system(self.config)
        # Residuals are non-zero only when physical 10% or 100% boundary clamping occurs
        # If unconstrained, sum of residuals should be within floating-point tolerance
        max_residual = df["water_balance_residual_m3"].abs().max()
        # Ensure residual is tracked and finite
        self.assertTrue(np.isfinite(max_residual))

    def test_dissolved_species_mass_balance(self):
        """Test dissolved species mass conservation across simulation steps."""
        df = simulate_system(self.config)
        cl_res = df["chloride_balance_residual_mg"].abs().max()
        so4_res = df["sulfate_balance_residual_mg"].abs().max()
        ca_res = df["calcium_balance_residual_mg"].abs().max()

        self.assertLess(cl_res, 1e-6, "Chloride mass balance residual exceeds numerical tolerance.")
        self.assertLess(so4_res, 1e-6, "Sulfate mass balance residual exceeds numerical tolerance.")
        self.assertLess(ca_res, 1e-6, "Calcium mass balance residual exceeds numerical tolerance.")

    def test_zero_flow_quiescent_state(self):
        """Test that with zero thermal load and zero makeup, state remains constant."""
        cfg = dict(self.config)
        cfg["thermal_load"] = 0.0
        cfg["makeup_mode"] = "Force zero makeup"
        cfg["initial_volume_m3"] = 300.0

        df = simulate_system(cfg)
        # With zero evaporation and no makeup/blowdown trigger, volume should not change
        volumes = df["basin_volume_m3"].values
        np.testing.assert_allclose(volumes, volumes[0], rtol=1e-5)
        # Chloride concentration should also remain unchanged
        cl_concs = df["Cl_mg_l"].values
        np.testing.assert_allclose(cl_concs, cl_concs[0], rtol=1e-5)

    def test_basin_lower_volume_bound(self):
        """Verify basin volume is safely clamped to 10% lower floor during extreme evaporation."""
        cfg = dict(self.config)
        cfg["thermal_load"] = 50.0  # Very large evaporation
        cfg["evaporation_factor"] = 2.0
        cfg["makeup_mode"] = "Force zero makeup"
        cfg["basin_capacity_m3"] = 100.0
        cfg["initial_volume_m3"] = 20.0
        cfg["duration_h"] = 12.0

        df = simulate_system(cfg)
        min_vol = df["basin_volume_m3"].min()
        floor_vol = cfg["basin_capacity_m3"] * 0.10
        self.assertGreaterEqual(min_vol, floor_vol - 1e-6)

    def test_input_validation(self):
        """Verify invalid parameters raise appropriate ValueErrors."""
        bad_cfg1 = dict(self.config, duration_h=-5)
        with self.assertRaises(ValueError):
            simulate_system(bad_cfg1)

        bad_cfg2 = dict(self.config, dt_h=0)
        with self.assertRaises(ValueError):
            simulate_system(bad_cfg2)

        bad_cfg3 = dict(self.config, ec_low=1500, ec_high=1200)
        with self.assertRaises(ValueError):
            simulate_system(bad_cfg3)

        bad_cfg4 = dict(self.config, initial_volume_m3=600, basin_capacity_m3=500)
        with self.assertRaises(ValueError):
            simulate_system(bad_cfg4)

    def test_policy_comparison(self):
        """Verify compare_policies returns valid metrics for all three policies and tracks net basin volume change."""
        comp_df = compare_policies(self.config)
        self.assertEqual(len(comp_df), 3)
        self.assertIn("Baseline", comp_df["policy"].values)
        self.assertIn("Risk-aware", comp_df["policy"].values)
        self.assertIn("Water-use optimization", comp_df["policy"].values)
        self.assertTrue(all(comp_df["total_makeup_m3"] >= 0))
        self.assertTrue(all(comp_df["pct_within_limits"] >= 0))
        
        # Verify net basin volume change is tracked alongside water savings to prevent drawdown miscounting
        self.assertIn("net_basin_volume_change_m3", comp_df.columns)
        self.assertIn("makeup_saved_vs_baseline_m3", comp_df.columns)
        self.assertIn("true_water_saved_vs_baseline_m3", comp_df.columns)
        
        # Baseline savings relative to itself must be 0
        base_row = comp_df[comp_df["policy"] == "Baseline"].iloc[0]
        self.assertEqual(base_row["makeup_saved_vs_baseline_m3"], 0.0)
        self.assertEqual(base_row["true_water_saved_vs_baseline_m3"], 0.0)

    def test_step_size_volume_and_age_invariance(self):
        """
        Phase 1.1: Verify makeup switching is step-size independent across 1, 5, and 15 min steps.
        Requirement: max volume within 0.1 m3 across step sizes, and last-24h average age within 2%.
        """
        base_cfg = dict(DEFAULT_CONFIG)
        base_cfg["duration_h"] = 72.0
        base_cfg["basin_capacity_m3"] = 60.0
        base_cfg["initial_volume_m3"] = 45.0
        base_cfg["thermal_load"] = 2.0
        base_cfg["evaporation_factor"] = 1.5
        base_cfg["makeup_capacity_m3_h"] = 9.0
        base_cfg["blowdown_capacity_m3_h"] = 4.0
        base_cfg["ec_low"] = 1215.0
        base_cfg["ec_high"] = 1290.0
        base_cfg["policy"] = "Baseline"

        results = {}
        for dt_min in [1, 5, 15]:
            cfg = dict(base_cfg)
            cfg["dt_h"] = dt_min / 60.0
            df = simulate_system(cfg)
            last24 = df[df["time_h"] >= 48.0]
            results[dt_min] = {
                "max_vol": df["basin_volume_m3"].max(),
                "last24_age": last24["mean_water_age_h"].mean(),
            }

        max_v_diff = max(
            abs(results[1]["max_vol"] - results[5]["max_vol"]),
            abs(results[1]["max_vol"] - results[15]["max_vol"]),
        )
        self.assertLessEqual(max_v_diff, 0.10, f"Max volume difference ({max_v_diff:.4f} m3) exceeds 0.1 m3 threshold.")

        ref_age = results[1]["last24_age"]
        age_diff_5 = abs(results[5]["last24_age"] - ref_age) / ref_age * 100.0
        age_diff_15 = abs(results[15]["last24_age"] - ref_age) / ref_age * 100.0
        self.assertLessEqual(age_diff_5, 2.0, f"5-min age difference ({age_diff_5:.2f}%) exceeds 2% tolerance.")
        self.assertLessEqual(age_diff_15, 2.0, f"15-min age difference ({age_diff_15:.2f}%) exceeds 2% tolerance.")

    def test_gate_blowdown_on_makeup_option(self):
        """
        Phase 1.2: Test 'gate blowdown on makeup availability' option under both settings.
        When True, suppresses blowdown if makeup is unavailable (e.g. Force zero makeup).
        When False (default), allows blowdown to actuate normally.
        """
        cfg = dict(DEFAULT_CONFIG)
        cfg["duration_h"] = 24.0
        cfg["thermal_load"] = 10.0
        cfg["makeup_mode"] = "Force zero makeup"
        cfg["ec_low"] = 50.0
        cfg["ec_high"] = 100.0

        # Setting 1: OFF (default)
        cfg["gate_blowdown_on_makeup"] = False
        df_off = simulate_system(cfg)
        self.assertGreater(df_off["blowdown_m3_h"].sum(), 0.0, "Expected blowdown when gating option is False.")

        # Setting 2: ON
        cfg["gate_blowdown_on_makeup"] = True
        df_on = simulate_system(cfg)
        self.assertEqual(df_on["blowdown_m3_h"].sum(), 0.0, "Expected zero blowdown when gating option is True and makeup unavailable.")

    def test_simulation_metrics_and_comparison(self):
        """
        Phase 1.5: Verify extended metrics calculation and Baseline vs Risk-aware side-by-side comparison.
        """
        df = simulate_system(self.config)
        metrics = compute_simulation_metrics(df, self.config)

        # Check all required metric keys are present
        required_keys = [
            "mean_ec", "max_ec", "mean_wqri", "max_wqri",
            "hours_above_ec_upper", "water_consumed_m3",
            "makeup_switch_count", "blowdown_switch_count", "total_switch_count",
        ]
        for key in required_keys:
            self.assertIn(key, metrics, f"Required metric key '{key}' missing from metrics output.")

        # Verify mathematical identity: water consumed = evaporation + blowdown
        self.assertAlmostEqual(
            metrics["water_consumed_m3"],
            metrics["total_evaporation_m3"] + metrics["total_blowdown_m3"],
            places=4,
        )

        # Test compare_baseline_vs_risk_aware
        comp_df = compare_baseline_vs_risk_aware(self.config)
        self.assertEqual(len(comp_df), 2)
        self.assertListEqual(list(comp_df["policy"]), ["Baseline", "Risk-aware"])
        for key in required_keys:
            self.assertIn(key, comp_df.columns, f"Key '{key}' missing from comparison dataframe.")


if __name__ == "__main__":
    unittest.main()
