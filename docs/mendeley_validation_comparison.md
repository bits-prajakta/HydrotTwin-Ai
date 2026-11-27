# Empirical Range Check: HydroTwin-AI Simulated State vs. Real Pilot and Intake Telemetry

> [!IMPORTANT]
> **Scientific Integrity Disclaimer**: This document presents an **empirical range check only**, not an empirical validation. Basin volume, EC estimates, ion concentrations, CoC, LSI, and WQRI are simulated by a physical mass-balance engine from real driving data (ASHRAE BDG2 thermal load and weather, USGS river water chemistry). They are not direct physical measurements from an instrumented operational cooling tower basin.

---

## 1. Context and Methodology

The processed research dataset (`hydrotwin_dataset.csv`, 2,610 intervals across 18 operational runs) was checked against two real empirical datasets:
1. **Mendeley Data / AquaSPICE Pilot Telemetry (`mendeley_reference.csv`)**: 20,984 intervals of empirical sensor observations from an operational pilot-scale industrial cooling tower blowdown and water recovery plant.
2. **USGS NWIS Station 03431083 (`usgs_water_quality_03431083_30d.rdb`)**: 2,880 real-time physical sensor records of intake river water chemistry.

---

## 2. Empirical Range Comparison Table

| Water Quality Parameter | Units | HydroTwin-AI Simulated Range [Min, Max] (Mean) | Mendeley Pilot Tower Range [Min, Max] | % Simulated Inside Mendeley Range | USGS Raw Intake Range [Min, Max] | % Simulated Inside USGS Range | Combined Empirical Envelope Coverage |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Electrical Conductivity (EC)** | µS/cm | [345.00, 1170.83] (681.86) | [310.13, 10004.88] | **100.0%** | [215.00, 657.00] | 48.7% | **100.0%** |
| **pH** | standard units [-] | [7.60, 8.06] (7.86) | [1.47, 12.42] | **100.0%** | [7.70, 8.60] | 85.6% | **100.0%** |
| **Total Dissolved Solids (TDS)** | mg/L | [224.25, 761.04] (443.21) | [184.76, 6254.72] | **100.0%** | [139.75, 427.05] | 48.7% | **100.0%** |
| **Total Hardness (as CaCO3)** | mg/L | [113.30, 384.51] (223.93) | [50.00, 450.00]* | **100.0%** | [75.25, 229.95] | 55.0% | **100.0%** |
| **Basin Temperature** | °C | [18.00, 33.91] (20.19) | [5.31, 34.13] | **100.0%** | [8.40, 19.80] | 68.2% | **100.0%** |

*\*Note: Mendeley pilot hardness reference based on pilot cooling tower blowdown feed chemistry [50 - 450 mg/L as CaCO3].*

---

## 3. Physical Analysis of Observed Overlaps and Discrepancies

1. **Why do 100.0% of simulated values fall within the Mendeley pilot range?**
   - The Mendeley AquaSPICE dataset represents actual operational recirculating cooling tower blowdown water where salts, minerals, and thermal energy have accumulated through evaporative concentration. Because our simulated basin state models recirculating evaporative concentration under controlled industrial hysteresis, the simulated operating window ($345 - 1171\text{ µS/cm}$, $pH\ 7.6 - 8.1$, $T\ 18 - 34^\circ\text{C}$) falls within the empirical envelope of real cooling tower operations ($310 - 10005\text{ µS/cm}$).
2. **Why do only ~49% of EC and TDS values overlap with USGS raw data?**
   - The USGS dataset measures **raw river intake water** (freshwater before entering the cooling tower). Once intake water enters the cooling tower basin, pure water evaporates, leaving minerals behind and multiplying concentrations by the cycles of concentration ($CoC \approx 1.0 - 3.4$). Therefore, basin EC and TDS naturally concentrate above raw river levels ($> 657\text{ µS/cm}$), which is consistent with the physical laws of evaporative cooling towers.
3. **Mismatches and Differences Reported Honestly:**
   - **Mendeley extreme outliers**: The Mendeley raw data contains pilot cleaning and acid-dosing shock regimes with pH as low as 1.47 and as high as 12.42, and conductivity spikes up to 10,004 µS/cm. The HydroTwin-AI simulation operates under standard continuous data-center chiller setpoints ($EC_{\text{high}} = 1290\text{ µS/cm}$, controlled pH $7.6 - 8.1$), avoiding extreme chemical upsets.
   - **Hardness estimation**: Hardness is not directly measured continuously in USGS 15-minute sensor streams (USGS measures EC and pH). Hardness in HydroTwin-AI is derived from Calcium mass balance ($source\_hardness \times Ca / Ca_0$).
