"""
HYDROTWIN-AI: Multi-Source Blending Manifold Module (Researcher 1: Prajakta)
Provides real-time in-line hydrodynamic and chemical mixing calculations for blending
up to 5 distinct makeup water sources before basin injection.
"""

from typing import Dict, Any
import numpy as np
from engine.models import WATER_PROFILES

SOURCE_TARIFFS_INR = {
    "Freshwater": 60.0,
    "HVAC condensate": 12.0,
    "Rainwater": 18.0,
    "Treated water": 25.0,
    "Reclaimed water (high TDS)": 20.0,
    "USGS River 03431083 (Real)": 35.0,
}

def compute_blended_water_profile(weights_pct: Dict[str, float]) -> Dict[str, Any]:
    """
    Computes in-line composite water quality parameters from source mixing percentages.
    
    Parameters:
        weights_pct: Dict mapping source names to non-negative percentage weights.
                     (e.g., {"Freshwater": 30.0, "HVAC condensate": 50.0, "Rainwater": 20.0})
    
    Returns:
        Dict with blended chemical profile, unit tariff, conservation metrics, and risk tier.
    """
    # Sanitize and normalize weights so they strictly sum to 1.0 (100%)
    clean_w = {}
    for src in WATER_PROFILES.keys():
        clean_w[src] = max(0.0, float(weights_pct.get(src, 0.0)))
    
    total_raw = sum(clean_w.values())
    if total_raw <= 0.0:
        # Default fallback to 100% Freshwater
        normalized_w = {k: (1.0 if k == "Freshwater" else 0.0) for k in WATER_PROFILES.keys()}
    else:
        normalized_w = {k: v / total_raw for k, v in clean_w.items()}
    
    # Linear weighted average for conservative parameters
    blended_ec = sum(normalized_w[src] * WATER_PROFILES[src]["EC"] for src in WATER_PROFILES.keys())
    blended_tds = sum(normalized_w[src] * WATER_PROFILES[src]["TDS"] for src in WATER_PROFILES.keys())
    blended_hardness = sum(normalized_w[src] * WATER_PROFILES[src]["Hardness"] for src in WATER_PROFILES.keys())
    blended_cl = sum(normalized_w[src] * WATER_PROFILES[src].get("Cl", 0.711) for src in WATER_PROFILES.keys())
    blended_so4 = sum(normalized_w[src] * WATER_PROFILES[src].get("SO4", 0.332) for src in WATER_PROFILES.keys())
    blended_ca = sum(normalized_w[src] * WATER_PROFILES[src].get("Ca", 1.133) for src in WATER_PROFILES.keys())
    blended_temp = sum(normalized_w[src] * WATER_PROFILES[src].get("Temperature", 20.0) for src in WATER_PROFILES.keys())
    blended_tariff = sum(normalized_w[src] * SOURCE_TARIFFS_INR.get(src, 50.0) for src in WATER_PROFILES.keys())
    
    # Hydrogen ion logarithmic activity average for pH
    # H+ conc = 10^(-pH)
    total_h_activity = sum(normalized_w[src] * (10.0 ** (-WATER_PROFILES[src]["pH"])) for src in WATER_PROFILES.keys())
    blended_ph = -np.log10(max(total_h_activity, 1e-14))
    
    # Freshwater displacement and financial savings vs. 100% municipal freshwater
    fresh_fraction = normalized_w.get("Freshwater", 0.0)
    freshwater_saved_pct = (1.0 - fresh_fraction) * 100.0
    fresh_tariff = SOURCE_TARIFFS_INR["Freshwater"]
    tariff_savings_pct = max(0.0, (1.0 - (blended_tariff / fresh_tariff)) * 100.0)
    
    # Scaling & Compatibility Diagnostic
    if blended_ec < 150.0:
        scaling_status = "Optimal Dilution (Demineralized Blend)"
        status_color = "status-normal"
        recommendation_badge = "Green (Superior Scaling Inhibition)"
    elif blended_ec <= 380.0:
        scaling_status = "Nominal Balanced Water Quality"
        status_color = "status-normal"
        recommendation_badge = "Blue (Safe Standard Operations)"
    elif blended_ec <= 550.0:
        scaling_status = "Moderate Hardness (Scale Inhibitor Recommended)"
        status_color = "status-warning"
        recommendation_badge = "Amber (Elevated Scaling Risk)"
    else:
        scaling_status = "High Salinity & Chloride (Aggressive Corrosion / Pitting)"
        status_color = "status-critical"
        recommendation_badge = "Red (Requires Acid/Biocide Slipstream)"
        
    return {
        "normalized_weights": {k: round(v * 100.0, 1) for k, v in normalized_w.items()},
        "profile": {
            "pH": round(float(blended_ph), 2),
            "TDS": round(float(blended_tds), 1),
            "Hardness": round(float(blended_hardness), 1),
            "EC": round(float(blended_ec), 1),
            "Temperature": round(float(blended_temp), 1),
            "Cl": round(float(blended_cl), 3),
            "SO4": round(float(blended_so4), 3),
            "Ca": round(float(blended_ca), 3),
        },
        "unit_tariff_inr": round(float(blended_tariff), 2),
        "freshwater_saved_pct": round(float(freshwater_saved_pct), 1),
        "tariff_savings_pct": round(float(tariff_savings_pct), 1),
        "scaling_status": scaling_status,
        "status_color": status_color,
        "recommendation_badge": recommendation_badge,
    }
