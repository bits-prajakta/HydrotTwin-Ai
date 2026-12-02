"""
Tests for Module 5 (Water Blending Manifold) and Module 1 (Sensor Fault Defense & Virtual Sensor).
"""

import pytest
import pandas as pd
from engine.manifold import compute_blended_water_profile, SOURCE_TARIFFS_INR
from engine.fault_defense import simulate_sensor_fault_and_defense, FAULT_PRESETS
from streamlit.testing.v1 import AppTest

def test_blended_water_profile_normalization():
    # 50% Condensate, 50% Freshwater
    weights = {"Freshwater": 50.0, "HVAC condensate": 50.0}
    res = compute_blended_water_profile(weights)
    
    assert res["freshwater_saved_pct"] == 50.0
    assert res["profile"]["EC"] == pytest.approx((345.0 + 80.0) / 2.0, rel=1e-2)
    assert res["unit_tariff_inr"] == pytest.approx((60.0 + 12.0) / 2.0, rel=1e-2)
    assert res["tariff_savings_pct"] == pytest.approx(40.0, rel=1e-2)
    assert "status_color" in res
    assert "scaling_status" in res

def test_blended_water_profile_zero_fallback():
    # Zero weights should default safely to 100% Freshwater without dividing by zero
    weights = {"Freshwater": 0.0, "HVAC condensate": 0.0}
    res = compute_blended_water_profile(weights)
    
    assert res["profile"]["EC"] == 345.0
    assert res["freshwater_saved_pct"] == 0.0

def test_sensor_fault_healthy_parity():
    sim_df = pd.DataFrame({
        "time_h": [0.0, 1.0, 2.0, 3.0],
        "basin_conductivity_uScm": [350.0, 370.0, 390.0, 410.0],
        "basin_level_pct": [80.0, 80.0, 80.0, 80.0]
    })
    res = simulate_sensor_fault_and_defense(sim_df, "None (Healthy Operations)")
    
    assert res["current_confidence_pct"] == 100.0
    assert res["max_residual"] == 0.0
    assert "HEALTHY" in res["health_status"]

def test_sensor_fault_ec_drift_and_virtual_healing():
    sim_df = pd.DataFrame({
        "time_h": [0.0, 1.0, 2.0, 3.0],
        "basin_conductivity_uScm": [350.0, 370.0, 390.0, 410.0],
        "basin_level_pct": [80.0, 80.0, 80.0, 80.0]
    })
    fault_name = "AIT-101 Conductivity Bio-Fouling (+25% Drift)"
    
    # Without virtual sensor
    res_raw = simulate_sensor_fault_and_defense(sim_df, fault_name, enable_virtual_sensor=False)
    assert res_raw["current_confidence_pct"] < 90.0
    assert res_raw["max_residual"] > 0.0
    # The last value of raw sensor should be drifted
    assert res_raw["raw_sensor_ec"][-1] > res_raw["true_ec"][-1]
    
    # With virtual sensor
    res_healed = simulate_sensor_fault_and_defense(sim_df, fault_name, enable_virtual_sensor=True)
    # The virtual reconstructed trajectory should equal the true physical ground truth
    assert res_healed["virtual_reconstructed_ec"] == res_healed["true_ec"]

def test_apptest_tab5_and_tab6_views():
    at = AppTest.from_file("../hydrotwin_twin.py", default_timeout=30)
    at.run()
    assert not at.exception
    
    # Navigate to Risk Analysis
    at.sidebar.radio[0].set_value("Risk Analysis").run()
    assert not at.exception
    
    # Navigate to Recommendations
    at.sidebar.radio[0].set_value("Recommendations").run()
    assert not at.exception

    # Verify preset buttons actually synchronize all 5 manifold sliders
    at.button(key="btn_preset_muni").click().run()
    assert not at.exception
    assert at.slider(key="slider_fresh").value == 100.0
    assert at.slider(key="slider_cond").value == 0.0
    assert at.slider(key="slider_rain").value == 0.0

    at.button(key="btn_preset_max").click().run()
    assert not at.exception
    assert at.slider(key="slider_fresh").value == 10.0
    assert at.slider(key="slider_cond").value == 60.0
    assert at.slider(key="slider_rain").value == 30.0

    at.button(key="btn_preset_eco").click().run()
    assert not at.exception
    assert at.slider(key="slider_fresh").value == 30.0
    assert at.slider(key="slider_cond").value == 40.0
    assert at.slider(key="slider_rain").value == 30.0


def test_real_data_loader_and_usgs_profile():
    from engine.real_data_loader import (
        get_real_run_manifest,
        load_usgs_water_profile,
        load_real_driving_config,
        load_aquaspice_pilot_dataframe,
    )
    from engine.physics import simulate_system
    from visualization.twin_2d import generate_2d_pnd_html
    from visualization.twin_3d import generate_3d_twin_html

    manifest = get_real_run_manifest()
    assert len(manifest) == 18

    usgs_prof = load_usgs_water_profile()
    assert usgs_prof["EC"] == pytest.approx(614.0, rel=1e-2)
    assert usgs_prof["pH"] == pytest.approx(8.3, rel=1e-2)

    cfg = load_real_driving_config(run_id=12)
    assert cfg["real_run_id"] == 12
    assert len(cfg["thermal_load_series"]) == 145
    assert max(cfg["thermal_load_series"]) > min(cfg["thermal_load_series"])

    df_real = simulate_system(cfg)
    assert len(df_real) == 145
    assert len(generate_2d_pnd_html(df_real, cfg, initial_step=0)) > 1000
    assert len(generate_3d_twin_html(df_real, cfg, initial_step=0)) > 1000

    pilot_df, pilot_cfg = load_aquaspice_pilot_dataframe(start_hour=0.0, duration_h=72.0)
    assert len(pilot_df) >= 140
    assert 0.0 < pilot_df["blowdown_m3_h"].median() < 5.0
    assert 0.0 <= pilot_df["basin_fill_pct"].max() <= 100.0
    assert pilot_cfg["basin_capacity_m3"] == 0.50
    assert len(generate_2d_pnd_html(pilot_df, pilot_cfg, initial_step=0)) > 1000
    assert len(generate_3d_twin_html(pilot_df, pilot_cfg, initial_step=0)) > 1000


def test_apptest_real_data_default_and_pages():
    at = AppTest.from_file("../hydrotwin_twin.py", default_timeout=45)
    at.run()
    assert not at.exception

    # Default app startup must be on Real ASHRAE Run 12 (145 timesteps, varying real load)
    df_init = at.session_state["df"]
    cfg_init = at.session_state["config"]
    assert cfg_init["real_run_id"] == 12
    assert len(df_init) == 145
    assert df_init["thermal_load_MW"].std() > 0.01

    # Verify switching Real Period (3-Day) in Quick Simulation Controls
    at.sidebar.selectbox[0].set_value(3).run()
    assert not at.exception
    at.button(key="btn_apply_quick").click().run()
    assert not at.exception
    assert at.session_state["config"]["real_run_id"] == 3

    # Visit all 8 pages without errors
    for page in ["Overview", "Digital Twin", "Predictions", "Risk Analysis", "Recommendations", "Simulation", "Reports", "Settings"]:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception, f"Exception on page {page}"

    # Reset back to ASHRAE Run 12 and verify dynamic Predictions view & controls
    at.sidebar.button[-1].click().run()
    assert not at.exception
    assert at.session_state["config"]["real_run_id"] == 12
    assert len(at.session_state["df"]) == 145

    at.sidebar.radio[0].set_value("Predictions").run()
    assert not at.exception
    at.selectbox(key="pred_metric_sel").set_value("MAE (µS/cm)").run()
    assert not at.exception
    at.selectbox(key="pred_horizon_sel").set_value("2.0 Hours (k=4)").run()
    assert not at.exception


def test_dynamic_prediction_benchmarks_helper():
    from engine.real_data_loader import compute_dynamic_prediction_benchmarks

    ashrae_b = compute_dynamic_prediction_benchmarks(is_pilot=False)
    assert len(ashrae_b["records"]) == 12  # 3 horizons x 4 models
    assert set(ashrae_b["best_by_horizon"].keys()) == {1.0, 2.0, 4.0}
    assert ashrae_b["best_by_horizon"][1.0]["regressor"] is not None

    pilot_b = compute_dynamic_prediction_benchmarks(is_pilot=True)
    assert len(pilot_b["records"]) == 12
    assert pilot_b["best_by_horizon"][1.0]["regressor"] is not None
