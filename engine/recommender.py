"""
HYDROTWIN-AI: AI Recommendation Engine (Stage 5)
Provides automated prescriptive recommendations for:
1. Optimal water-source selection (ranked by predicted WQRI, water use, and cost)
2. Optimal water replacement / blowdown schedule using ML forward forecast
   (exact scheduled hour where predicted WQRI crosses early-warning threshold)
3. Explainable multi-factor attribution rationale using real scoring weights
   and explicit net basin storage change verification.
"""

import os
from typing import Dict, Any, List, Tuple, Optional
import numpy as np
import pandas as pd
import joblib

from engine.models import WATER_PROFILES, DEFAULT_CONFIG
from engine.physics import simulate_system
from engine.metrics import compute_simulation_metrics
from engine.ml_analytics import FEATURE_COLUMNS


DEFAULT_SCORING_WEIGHTS = {
    "wqri_risk": 0.45,
    "operating_cost": 0.30,
    "water_preservation": 0.25,
}


def evaluate_candidate_sources(
    base_config: Dict[str, Any],
    weights: Optional[Dict[str, float]] = None,
) -> List[Dict[str, Any]]:
    """
    Simulates all candidate makeup water sources under the active data-center
    operational load and ranks them using a multi-criteria optimization function.
    
    Ranking criteria (scored using real configurable weights):
    - Water Quality Risk Protection (lower peak WQRI and SRI)
    - Operating maintenance cost (lower INR ₹)
    - Freshwater preservation volume (lower makeup m³ with net volume tracking)
    """
    if weights is None:
        weights = base_config.get("recommender_weights", DEFAULT_SCORING_WEIGHTS)
        
    w_wqri = float(weights.get("wqri_risk", 0.45))
    w_cost = float(weights.get("operating_cost", 0.30))
    w_water = float(weights.get("water_preservation", 0.25))
    total_w = w_wqri + w_cost + w_water
    if total_w > 0:
        w_wqri /= total_w
        w_cost /= total_w
        w_water /= total_w

    candidates = []
    
    for src_name, src_props in WATER_PROFILES.items():
        cfg = dict(base_config)
        cfg["source_name"] = src_name
        
        sim_df = simulate_system(cfg)
        metrics = compute_simulation_metrics(sim_df, cfg)
        
        candidates.append({
            "source_name": src_name,
            "pH": float(src_props.get("pH", 7.6)),
            "TDS_mg_l": float(src_props.get("TDS", 224.25)),
            "hardness_mg_l": float(src_props.get("Hardness", 113.3)),
            "EC_uScm": float(src_props.get("EC", 345.0)),
            "total_makeup_m3": metrics["total_makeup_m3"],
            "total_blowdown_m3": metrics["total_blowdown_m3"],
            "net_basin_volume_change_m3": metrics.get("net_basin_volume_change_m3", 0.0),
            "max_wqri": metrics["max_wqri"],
            "avg_wqri": metrics["avg_wqri"],
            "max_sri": metrics["max_sri"],
            "max_cri": metrics["max_cri"],
            "total_cost_inr": metrics["total_cost_inr"],
            "cooling_efficiency_pct": metrics["cooling_efficiency_pct"],
            "pct_within_limits": metrics["pct_within_limits"],
        })
        
    df_cand = pd.DataFrame(candidates)
    
    # Normalize for Pareto scoring (lower is better for wqri, water, and cost)
    max_wqri_all = max(float(df_cand["max_wqri"].max()), 1e-6)
    max_makeup_all = max(float(df_cand["total_makeup_m3"].max()), 1e-6)
    max_cost_all = max(float(df_cand["total_cost_inr"].max()), 1e-6)
    
    # Multi-criteria score using real normalized weights
    scores = (
        w_wqri * (1.0 - df_cand["max_wqri"] / max_wqri_all) +
        w_cost * (1.0 - df_cand["total_cost_inr"] / max_cost_all) +
        w_water * (1.0 - df_cand["total_makeup_m3"] / max_makeup_all)
    ) * 100.0
    
    df_cand["suitability_score"] = scores.round(1)
    df_cand = df_cand.sort_values("suitability_score", ascending=False).reset_index(drop=True)
    df_cand["rank"] = df_cand.index + 1
    
    return df_cand.to_dict(orient="records")


def _load_ml_model() -> Optional[Any]:
    """Loads pre-trained EC/water-quality forecasting model from disk if available."""
    model_path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        "assets",
        "trained_models",
        "best_ec_regressor.joblib",
    )
    if os.path.exists(model_path):
        try:
            return joblib.load(model_path)
        except Exception:
            return None
    return None


def compute_replacement_schedule(
    df: pd.DataFrame,
    config: Dict[str, Any],
    ml_model: Optional[Any] = None,
    early_trigger_ratio: float = 0.85,
    forecast_horizon_h: float = 2.0,
) -> Dict[str, Any]:
    """
    Determines the optimal proactive water replacement / blowdown schedule.
    
    UNIFIED ML FORECAST & RECOMMENDER PIPELINE:
    Uses the trained predictive ML model to generate forward forecasts of water quality.
    Evaluates an approximate forecast of future WQRI using proportional conductivity
    concentration scaling (predicted_wqri = curr_wqri * pred_ec / curr_ec).
    Identifies the future hour t_replace where the predicted WQRI crosses the
    early-warning threshold (wqri_trigger * early_trigger_ratio), enabling proactive
    dilution before the critical operating envelope is breached.
    """
    dt_h = float(config.get("dt_h", 0.5))
    wqri_trigger = float(config.get("wqri_trigger", 0.60))
    proactive_threshold = wqri_trigger * early_trigger_ratio
    
    # Try using provided model or loading saved model
    model = ml_model if ml_model is not None else _load_ml_model()
    if hasattr(model, "best_regressors") and "target_ec_future" in getattr(model, "best_regressors", {}):
        model = model.best_regressors["target_ec_future"]
    elif hasattr(model, "best_regressor") and model.best_regressor is not None:
        model = model.best_regressor
    
    predicted_wqri_series = None
    ml_forecast_used = False
    
    if model is not None and not df.empty:
        try:
            avail_features = [col for col in FEATURE_COLUMNS if col in df.columns]
            if len(avail_features) >= 10:
                X = df[avail_features].values
                pred_ec = model.predict(X)
                # In recirculating water, WQRI scales with conductivity concentration ratio
                curr_ec = np.maximum(df["EC_estimate_uScm"].values, 1e-6)
                ec_ratio = pred_ec / curr_ec
                curr_wqri = df["WQRI_provisional"].values
                predicted_wqri_series = curr_wqri * ec_ratio
                ml_forecast_used = True
        except Exception:
            predicted_wqri_series = None
            ml_forecast_used = False
            
    # Evaluation series: use ML forward predicted WQRI if available, else physical telemetry
    if predicted_wqri_series is not None:
        eval_wqri = predicted_wqri_series
    else:
        eval_wqri = df["WQRI_provisional"].values
        
    warning_indices = np.where(eval_wqri >= proactive_threshold)[0]
    
    basin_cap = float(config.get("basin_capacity_m3", 500.0))
    target_dilution_vol = basin_cap * 0.20  # 20% basin turnover
    blowdown_cap = float(config.get("blowdown_capacity_m3_h", 18.0))
    duration_h = float(np.round(target_dilution_vol / max(blowdown_cap, 1e-6), 1))
    
    if len(warning_indices) > 0:
        first_idx = warning_indices[0]
        t_replace = float(df["time_h"].iloc[first_idx])
        crossing_wqri = float(eval_wqri[first_idx])
        current_wqri_at_t = float(df["WQRI_provisional"].iloc[first_idx])
        
        urgency = "HIGH" if crossing_wqri >= wqri_trigger else "MODERATE"
        
        if ml_forecast_used:
            status_note = (
                f"Proactive bleed scheduled at hour {t_replace:.1f} via ML forecast (approximate forecast): "
                f"predicted future WQRI ({crossing_wqri:.3f}) crosses early-warning threshold ({proactive_threshold:.2f}) "
                f"ahead of physical exceedance (current WQRI = {current_wqri_at_t:.3f})."
            )
        else:
            status_note = (
                f"Proactive bleed required at hour {t_replace:.1f}: "
                f"WQRI ({crossing_wqri:.3f}) reaches early-warning threshold ({proactive_threshold:.2f})."
            )
    else:
        t_replace = float(df["time_h"].max()) if not df.empty else 72.0
        crossing_wqri = float(eval_wqri[-1]) if len(eval_wqri) > 0 else 0.20
        urgency = "LOW"
        status_note = "Water quality remains within safe limits across the simulation. Routine bleed at end of cycle."
        
    return {
        "scheduled_time_h": t_replace,
        "recommended_duration_h": duration_h,
        "recommended_flow_rate_m3_h": float(blowdown_cap),
        "estimated_purge_volume_m3": target_dilution_vol,
        "urgency": urgency,
        "status_note": status_note,
        "target_post_wqri": max(0.20, proactive_threshold * 0.70),
        "ml_forecast_used": ml_forecast_used,
        "forecast_horizon_h": forecast_horizon_h if ml_forecast_used else 0.0,
        "forecast_method": "approximate forecast (proportional conductivity concentration scaling)" if ml_forecast_used else "physical telemetry",
        "proactive_threshold": proactive_threshold,
        "predicted_crossing_wqri": crossing_wqri,
    }


def generate_explainable_rationale(
    recommended_source: Dict[str, Any],
    baseline_source: Dict[str, Any],
    weights: Optional[Dict[str, float]] = None,
) -> Tuple[str, List[Dict[str, Any]]]:
    """
    Constructs transparent, explainable reasoning in natural language and quantitative factors.
    Uses the REAL scoring weights and explicitly reports net basin storage changes.
    """
    if weights is None:
        weights = DEFAULT_SCORING_WEIGHTS
        
    w_wqri = float(weights.get("wqri_risk", 0.45))
    w_cost = float(weights.get("operating_cost", 0.30))
    w_water = float(weights.get("water_preservation", 0.25))
    total_w = w_wqri + w_cost + w_water
    pct_wqri = round((w_wqri / total_w) * 100.0, 1)
    pct_cost = round((w_cost / total_w) * 100.0, 1)
    pct_water = round(100.0 - pct_wqri - pct_cost, 1)
    
    rec_name = recommended_source["source_name"]
    base_name = baseline_source["source_name"]
    
    rec_wqri = recommended_source["max_wqri"]
    base_wqri = baseline_source["max_wqri"]
    wqri_diff_pct = ((base_wqri - rec_wqri) / max(base_wqri, 1e-6)) * 100.0
    
    rec_tds = recommended_source["TDS_mg_l"]
    base_tds = baseline_source["TDS_mg_l"]
    tds_diff_pct = ((base_tds - rec_tds) / max(base_tds, 1e-6)) * 100.0
    
    rec_cost = recommended_source["total_cost_inr"]
    base_cost = baseline_source["total_cost_inr"]
    cost_diff_inr = base_cost - rec_cost
    cost_diff_pct = (cost_diff_inr / max(base_cost, 1e-6)) * 100.0
    
    rec_makeup = recommended_source["total_makeup_m3"]
    base_makeup = baseline_source["total_makeup_m3"]
    water_diff_m3 = base_makeup - rec_makeup
    
    rec_net_vol = recommended_source.get("net_basin_volume_change_m3", 0.0)
    base_net_vol = baseline_source.get("net_basin_volume_change_m3", 0.0)
    net_vol_diff = rec_net_vol - base_net_vol
    
    # Textual rationale
    rationale = (
        f"**{rec_name}** is selected as the optimal cooling water source. "
        f"Compared to standard {base_name}, it delivers a **{wqri_diff_pct:.1f}% reduction in peak WQRI** "
        f"({rec_wqri:.3f} vs {base_wqri:.3f}) and maintains **{tds_diff_pct:.1f}% lower Total Dissolved Solids** "
        f"({rec_tds:.0f} mg/L vs {base_tds:.0f} mg/L). "
        f"This prevents mineral deposition and tube scaling (SRI: {recommended_source['max_sri']:.2f}), "
        f"yielding estimated operational cost savings of **₹{cost_diff_inr:,.0f} ({cost_diff_pct:.1f}%)** "
        f"while conserving {water_diff_m3:,.1f} m³ of municipal water (net basin storage change: {rec_net_vol:+.1f} m³ vs {base_net_vol:+.1f} m³)."
    )
    
    # Factor contribution breakdown for visual attribution bar chart USING REAL SCORING WEIGHTS
    factors = [
        {
            "factor": "Water Quality Risk Protection (WQRI)",
            "importance_pct": pct_wqri,
            "impact": f"-{wqri_diff_pct:.1f}% Peak Risk",
            "weight": float(w_wqri / total_w),
        },
        {
            "factor": "Operating Maintenance Cost Economy",
            "importance_pct": pct_cost,
            "impact": f"₹{cost_diff_inr:,.0f} saved",
            "weight": float(w_cost / total_w),
        },
        {
            "factor": "Freshwater Conservation Volume",
            "importance_pct": pct_water,
            "impact": f"{water_diff_m3:,.1f} m³ saved (Net ΔV: {net_vol_diff:+.1f} m³)",
            "weight": float(w_water / total_w),
        },
    ]
    
    return rationale, factors


def get_cooling_recommendation(
    base_config: Dict[str, Any],
    active_df: Optional[pd.DataFrame] = None,
    ml_model: Optional[Any] = None,
    weights: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """
    Main entry point for AI Recommendation Engine (Stage 5).
    Evaluates candidate water sources, links ML forward forecasting for replacement scheduling,
    and generates explainable multi-factor attribution using real scoring weights.
    
    Outputs guaranteed:
    (a) ranked water sources (best_candidate and ranked_candidates list)
    (b) replacement schedule with time, duration, and purge volume
    (c) plain-text explainable rationale with quantitative metrics
    """
    if weights is None:
        weights = base_config.get("recommender_weights", DEFAULT_SCORING_WEIGHTS)
        
    ranked_candidates = evaluate_candidate_sources(base_config, weights=weights)
    best_candidate = ranked_candidates[0]
    
    # Baseline comparison source (Freshwater / Municipal)
    freshwater_cand = next((c for c in ranked_candidates if c["source_name"] == "Freshwater"), ranked_candidates[-1])
    
    # If active run df is not provided, simulate the best candidate
    if active_df is None:
        rec_cfg = dict(base_config, source_name=best_candidate["source_name"])
        active_df = simulate_system(rec_cfg)
        
    schedule = compute_replacement_schedule(active_df, base_config, ml_model=ml_model)
    rationale_text, factors = generate_explainable_rationale(best_candidate, freshwater_cand, weights=weights)
    
    return {
        "recommended_source": best_candidate,
        "baseline_comparison": freshwater_cand,
        "ranked_candidates": ranked_candidates,
        "replacement_schedule": schedule,
        "rationale_text": rationale_text,
        "factor_contributions": factors,
    }
