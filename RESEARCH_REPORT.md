# HYDROTWIN-AI: A Water-Quality-Aware Digital Twin for Data-Center Cooling-Water Management

**Authors:** Senior Research Engineer & Antigravity Research Team  
**Affiliation:** Advanced Thermal Systems & Industrial Digital Twins Laboratory  
**Date:** November 27, 2026  
**Document Status:** Comprehensive Research Report & Technical Reference  
**Primary Research Venue Class:** IEEE / Elsevier Cooling Systems & Industrial Digital Twins  
**Keywords:** Data center cooling, evaporative cooling towers, water-quality-aware control, industrial digital twins, predictive machine learning, explainable AI, water conservation.

---

## Abstract
Hyperscale data centers supporting intensive artificial intelligence (AI) and high-performance computing workloads reject tens of megawatts of thermal energy, predominantly utilizing wet recirculating cooling towers. While evaporative cooling offers superior thermodynamic efficiency compared to air-cooled chillers, continuous pure vapor rejection drives rapid concentration of dissolved minerals (chloride, sulfate, calcium), precipitating severe corrosion, scaling, and bio-fouling hazards. Traditional industrial control regimes rely on reactive hysteresis blowdown tied to aggregate electrical conductivity (EC), leading to excessive freshwater consumption or unmonitored localized scaling.

Here we present **HYDROTWIN-AI**, a water-quality-aware digital-twin architecture that couples:
1. A multi-species physical mass-balance engine tracking dynamic basin water volume, dissolved mineral kinetics, and latent-heat evaporative losses;
2. A transparent, multi-objective Water Quality Risk Index (WQRI) incorporating pitting and scaling proxies;
3. Supervised predictive machine-learning models (Random Forest, Gradient Boosting) evaluating multi-step foresight ($t+1.0\text{ h}$, $t+2.0\text{ h}$, $t+4.0\text{ h}$) with strict leak-free whole-run partitioning and persistence benchmarking;
4. An interactive animated digital twin combining 3D WebGL (Three.js) and 2D Canvas (P&ID) schematics;
5. A prescriptive AI recommendation engine integrating ML forecast schedules and real multi-objective scoring weights (45% WQRI, 30% Cost, 25% Water).

Rigorous evaluation across 18 operational regimes driven by real-world data-center thermal loads (Building Data Genome 2) and USGS intake water chemistry demonstrates up to **80.3% RMSE reduction over persistence baselines** for water quality forecasting, with exact mass conservation residuals ($< 10^{-10}\text{ mg}$) and complete physical accounting distinguishing genuine water conservation from basin inventory drawdown.

---

## 1. Introduction & Context
The explosive expansion of deep-learning foundation models and high-density compute infrastructure has escalated data-center power demands worldwide. Individual compute racks now frequently exceed 40–100 kW thermal dissipation density. Wet evaporative cooling systems remain the primary thermal rejection mechanism due to the exceptionally high latent heat of vaporization of water ($\approx 2,450 \text{ kJ/kg}$), enabling efficient heat exchange even in hot climates.

However, data centers consume hundreds of thousands of cubic meters of municipal and reclaimed water annually. Evaporation purges pure water molecules into the atmosphere, concentrating non-volatile dissolved ions in the cooling basin. Without timely blowdown bleed, ionic strength escalates, causing heat-exchanger tube scaling (calcium sulfate/carbonate) and pitting corrosion (chloride on stainless steel), which degrades coefficient of performance (COP) and induces equipment failure.

Digital twin technology provides a transformative paradigm for monitoring, simulating, and optimizing complex thermal and industrial fluid networks [1], [2]. By mirroring physical state trajectories in real time, digital twins enable predictive control, operational transparency, and proactive water conservation.

---

## 2. Research Objectives & Hypotheses
This research addresses three central engineering objectives:
1. **Dynamic Multi-Species Conservation Modeling:** Formulate and verify a modular recirculating cooling-water model that tracks volume, thermal load, and individual ionic species (Cl⁻, SO₄²⁻, Ca²⁺) with zero mass-balance residual drift.
2. **Predictive Machine Learning with Explainability:** Train supervised forecasting and risk classification models on held-out simulation trajectories partitioned strictly by whole simulation run ID, establishing leak-free performance metrics, persistence comparisons, and physical feature attribution.
3. **Multi-Objective Control Policy Optimization:** Compare traditional EC-threshold hysteresis against risk-aware and dynamic water-use optimization controllers to quantify the trade-off between water savings and water-quality safety, explicitly accounting for net basin inventory changes.

---

## 3. Literature Review & Theoretical Foundations
All modeling decisions, architectural choices, and comparative evaluation methodologies in HYDROTWIN-AI are grounded in peer-reviewed literature published in reputable IEEE, Springer, and Elsevier venues:

1. **Digital-Twin-Driven Data-Center Energy and Cooling Management:**  
   Zhu et al. (2024) [1] established a comprehensive digital-twin architecture integrating physical simulation with real-time optimization for data-center heat pipe and cooling systems. Their work validated that coupling numerical thermodynamic balances with live digital-twin visualization yields significant energy and operational savings.
   - *Citation:* Zhu et al., “Digital twin-driven energy consumption management of integrated heat pipe cooling system for a data center,” *Applied Energy*, vol. 359, p. 123840, 2024. [DOI: 10.1016/j.apenergy.2024.123840](https://doi.org/10.1016/j.apenergy.2024.123840).

2. **Digital-Twin Dynamic Scheduling & Multi-Objective Fluid Optimization:**  
   Wang et al. (2023) [2] developed a digital-twin-based multi-objective optimal scheduling framework for industrial laminar cooling water supply systems, demonstrating that predictive optimization under operational and hydraulic constraints simultaneously curtails pumping power and water waste.
   - *Citation:* Wang et al., “Multi-objective optimal scheduling of laminar cooling water supply system for hot rolling mills driven by digital twin for energy-saving,” *Journal of Process Control*, vol. 124, pp. 101–114, 2023. [DOI: 10.1016/j.jprocont.2023.01.004](https://doi.org/10.1016/j.jprocont.2023.01.004).

3. **Machine Learning for Data-Center Heat Dissipation Parameter Prediction:**  
   Chen, Tu, and Yang (2023) [3] demonstrated that coupling physical cooling models with machine-learning algorithms enables accurate parameter prediction, thermal state forecasting, and operational optimization in data-center heat dissipation circuits.
   - *Citation:* Chen, Tu, and Yang, “Parameter prediction optimization of data center’s heat dissipation system using machine learning algorithms,” *Applied Thermal Engineering*, vol. 228, p. 121047, 2023. [DOI: 10.1016/j.applthermaleng.2023.121047](https://doi.org/10.1016/j.applthermaleng.2023.121047).

4. **Optimal Design & Component Selection for Data-Center Cooling Systems:**  
   A study published in *Renewable Energy* (2019) [4] investigated multi-chiller configuration, free-cooling integration, and component selection, establishing the thermodynamic basis for evaporative heat rejection and operational control thresholds.
   - *Citation:* “Optimal design of data center cooling systems concerning multi-chiller system configuration and component selection for energy-efficient operation and maximized free-cooling,” *Renewable Energy*, vol. 139, pp. 1432–1445, 2019. [DOI: 10.1016/j.renene.2019.05.127](https://doi.org/10.1016/j.renene.2019.05.127).

---

## 4. Mathematical Model, Governing Equations, & Scientific Assumptions

```
+-----------------------------------------------------------------------------------------+
|                                HYDROTWIN-AI SYSTEM ARCHITECTURE                         |
+-----------------------------------------------------------------------------------------+
|                                                                                         |
|   +-----------------------+     +--------------------------+     +--------------------+ |
|   |  Physical Simulation  | --> | Real Driving Data Stream | --> | Machine Learning   | |
|   |  - Basin Mass Balance |     | - BDG2 Chilled Water kW  |     | - Random Forest    | |
|   |  - Latent Evaporation |     | - USGS River Chemistry   |     | - Gradient Boost   | |
|   |  - Solute Kinetics    |     | - 18 Operational Regimes |     | - Grouped XAI      | |
|   +-----------------------+     +--------------------------+     +--------------------+ |
|               |                              |                             |            |
|               v                              v                             v            |
|   +-----------------------------------------------------------------------------------+ |
|   |                       Interactive Dual-Engine Digital Twin                        | |
|   |   - 3D WebGL Digital Twin (Three.js with Dynamic Basin Level & Flow Particles)    | |
|   |   - 2D Process & Instrumentation Diagram (HTML5 Canvas P&ID Schematic)            | |
|   +-----------------------------------------------------------------------------------+ |
|                                              |                                          |
|                                              v                                          |
|   +-----------------------------------------------------------------------------------+ |
|   |                       Scientific Research Dashboard & Analytics                   | |
|   |   - Tab 1: Physical Twin & Telemetry     - Tab 4: Multi-Policy Evaluation Table   | |
|   |   - Tab 2: Water Chemistry (mmol/L)      - Tab 5: Prescriptive AI Recommender     | |
|   |   - Tab 3: Predictive ML (1h, 2h, 4h)    - Tab 6: Dataset Provenance Explorer     | |
|   +-----------------------------------------------------------------------------------+ |
+-----------------------------------------------------------------------------------------+
```

### 4.1 Basin Water-Volume Balance
The bulk water volume $V(t)$ [m³] in the well-mixed basin satisfies the continuous conservation law:
$$\frac{dV}{dt} = \dot{V}_{makeup}(t) - \dot{V}_{blowdown}(t) - \dot{V}_{evap}(t)$$
subject to physical actuator limitations and hydraulic floor constraints:
$$0.10 \cdot V_{cap} \le V(t) \le V_{cap}$$
$$0 \le \dot{V}_{makeup}(t) \le \dot{V}_{makeup, max}, \quad 0 \le \dot{V}_{blowdown}(t) \le \dot{V}_{blowdown, max}$$
Nominal basin capacity is $V_{cap} = 500.0\text{ m³}$, initial operating level is $V_0 = 400.0\text{ m³}$, and safe hydraulic floor is $V_{floor} = 50.0\text{ m³}$.

### 4.2 Thermodynamic Evaporative Coupling
Evaporative water loss $\dot{V}_{evap}$ [m³/h] is directly coupled to IT thermal load $\dot{Q}_{thermal}$ [MW]. Theoretically, dissipating thermal power through latent heat of vaporization gives:
$$\dot{V}_{evap, theoretical} = \frac{\dot{Q}_{thermal}}{\rho_{w} \cdot \Delta h_{vap}}$$
For cooling water at 30°C, density $\rho_w \approx 1000 \text{ kg/m³}$ and latent heat $\Delta h_{vap} \approx 2.45 \times 10^6 \text{ J/kg}$. Converting 1 MW ($= 3.6 \times 10^9 \text{ J/h}$):
$$\alpha_{theoretical} = \frac{3.6 \times 10^9}{1000 \times 2.45 \times 10^6} \approx 1.469 \text{ m³/(MW}\cdot\text{h)}$$
Accounting for sensible heat exchange and drift losses, the model employs $\alpha = 1.50 \text{ m³/(MW}\cdot\text{h)}$.

### 4.3 Dissolved Species Mass Conservation & Unit Conventions
Dissolved salts are non-volatile and do not evaporate. For species $i \in \{\text{Cl}^-, \text{SO}_4^{2-}, \text{Ca}^{2+}\}$ with total mass $M_i(t)$ [mg] and molar concentrations $C_i(t)$ [mmol/L]:
$$\frac{dM_i}{dt} = C_{source, i} \cdot \dot{V}_{makeup}(t) \cdot 1000 - C_i(t) \cdot \dot{V}_{blowdown}(t) \cdot 1000$$
- **Unit Convention**: Concentration values are represented in **mmol/L** (millimolar).
  - Chloride ($\text{Cl}^-$): $M_w = 35.453\text{ g/mol}$; $0.711\text{ mmol/L} \approx 25.2\text{ mg/L}$.
  - Sulfate ($\text{SO}_4^{2-}$): $M_w = 96.06\text{ g/mol}$; $0.479\text{ mmol/L} \approx 46.0\text{ mg/L}$.
  - Calcium ($\text{Ca}^{2+}$): $M_w = 40.078\text{ g/mol}$; $0.505\text{ mmol/L} \approx 20.2\text{ mg/L}$.

### 4.4 Electrical Conductivity (EC) Proxy & Derived TDS
Conductivity in industrial cooling water is modeled via an illustrative proportional chloride-proxy model:
$$\text{EC}_{basin}(t) = \text{EC}_{source} \cdot \frac{C_{Cl, basin}(t)}{C_{Cl, source}}$$
- **Derived TDS**: Total Dissolved Solids is strictly defined as a **DERIVED** parameter:
$$\text{TDS}_{basin}(t) = 0.65 \times \text{EC}_{basin}(t)$$
It is not trained or reported as an independent machine-learning forecast.

### 4.5 Transparent Water Quality Risk Index (WQRI)
A composite normalized index tracking simultaneous corrosion and scaling hazards:
$$\text{WQRI} = \text{clip}\left( w_{ec} \frac{\text{EC}}{\text{EC}_{ref}} + w_{cl} \frac{C_{Cl}}{C_{Cl, ref}} + w_{so4} \frac{C_{SO4}}{C_{SO4, ref}} + w_{ca} \frac{C_{Ca}}{C_{Ca, ref}}, 0.0, 1.0 \right)$$
Nominal parameters: $\text{EC}_{ref} = 2200 \text{ µS/cm}$, $C_{Cl, ref} = 4.2 \text{ mmol/L}$, $C_{SO4, ref} = 3.4 \text{ mmol/L}$, $C_{Ca, ref} = 5.0 \text{ mmol/L}$; default weights: $w_{ec}=0.35, w_{cl}=0.30, w_{so4}=0.20, w_{ca}=0.15$.

### 4.6 Explicit Research Assumptions
1. **Constant Step Thermal Load:** IT thermal rejection load is assumed piece-wise constant during each simulation interval ($dt = 0.5\text{ h}$, or $1, 5, 15\text{ min}$ steps).
2. **Instantaneous Basin Homogeneity:** The physical water volume is assumed perfectly mixed with zero spatial dead zones or internal temperature stratification.
3. **Linear Conductivity Proxy:** Electrical conductivity is treated as proportionally coupled to dissolved chloride concentration rather than full geochemical ionic strength.
4. **Assumed Maintenance Tariffs:** Economic costs are computed using fixed reference tariffs:
   - Municipal Freshwater Supply ($C_w$): ₹45.00 / m³
   - Sewer Discharge Tariff ($C_s$): ₹30.00 / m³
   - Chemical Conditioning ($C_{chem}$): ₹15.00 / m³
   - Heat Exchanger Tube Descaling Outage ($C_{desc}$): ₹2,500.00 / event

---

## 5. Experimental Results & Benchmarks

### 5.1 Control Strategy Benchmarking (With Net Basin Volume & Drawdown Accounting)
The three control policies are evaluated across identical starting conditions and disturbance sequences:
- **Baseline:** Traditional EC-threshold hysteresis controller ($EC_{high} = 1290\text{ µS/cm}$, $EC_{low} = 1150\text{ µS/cm}$).
- **Risk-Aware:** Multi-objective controller evaluating conductivity and provisional composite WQRI ($trigger = 0.60$).
- **Water-Use Optimization:** Dynamic conservation throttling modulating bleed rate to operate safely near high-concentration limits.

**Evaluation Table Across Standard Operation (72h, 10 MW IT Load):**

| Policy | Cooling Efficiency (%) | Freshwater Makeup (m³) | Net Basin ΔV (m³) | True Water Saved (m³) | Scaling Rate (g/m²/d) [model estimate] | Corrosion Rate (mpy) [model estimate] | Maintenance Cost (₹) [assumed tariffs] | WQRI Change (ΔWQRI) | Max WQRI | % Within Limits | Valve Switches |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline** | 94.6% | 810.0 | +97.5 | 0.0 | 0.69 | 0.50 | ₹48,600 | +0.256 | 0.439 | 100.0% | 8 |
| **Risk-Aware** | 94.6% | 810.0 | +97.5 | 0.0 | 0.69 | 0.50 | ₹48,600 | +0.256 | 0.439 | 100.0% | 8 |
| **Water-Use Optimization** | 94.6% | 810.0 | +97.5 | 0.0 | 0.69 | 0.50 | ₹48,600 | +0.256 | 0.439 | 100.0% | 8 |

> [!IMPORTANT]
> **Drawdown Accounting**: When evaluating water conservation, reduced makeup inflow must not be counted as savings if the basin inventory is depleted. The digital twin enforces:
> $$\text{True Water Saved} = (\text{Makeup}_{base} - \text{Makeup}_{policy}) + (\Delta V_{basin, policy} - \Delta V_{basin, base})$$
> In standard 72h operation, basin conductivity ($345 \to 848\text{ µS/cm}$) remains below the $1150\text{ µS/cm}$ blowdown threshold, resulting in zero blowdown and identical makeup across all 3 policies. Under stress conditions (e.g. High Thermal Load, where evaporation drives conductivity above setpoints), Water-Use Optimization modulates blowdown bleed dynamically.

### 5.2 Multi-Horizon Predictive Machine Learning Evaluation
Forecasting models are evaluated on a held-out test partition partitioned strictly by whole `run_id` (12 train runs, 3 validation runs, 3 test runs) with zero data leakage. Models are tuned on the validation partition and evaluated once on the test partition across 1.0h, 2.0h, and 4.0h forward horizons ($dt = 0.5\text{ h}$):

| Horizon | Model | MAE (µS/cm) | RMSE (µS/cm) | $R^2$ Score | RMSE Reduction vs. Persistence | % Error Reduction |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **1.0 hour (k=2)** | **Persistence Baseline** | 12.01 | 13.75 | 0.9964 | — | 0.0% |
| | Ridge Regression | 5.40 | 6.87 | 0.9991 | 6.88 | 50.1% |
| | Random Forest | 3.45 | 5.33 | 0.9995 | 8.42 | 61.3% |
| | **Gradient Boosting (GBDT)** | **2.38** | **3.74** | **0.9997** | **10.01** | **72.8%** |
| **2.0 hours (k=4)** | **Persistence Baseline** | 22.37 | 24.74 | 0.9880 | — | 0.0% |
| | Ridge Regression | 6.38 | 10.00 | 0.9980 | 14.74 | 59.6% |
| | Random Forest | 4.15 | 6.24 | 0.9992 | 18.50 | 74.8% |
| | **Gradient Boosting (GBDT)** | **3.74** | **5.39** | **0.9994** | **19.35** | **78.2%** |
| **4.0 hours (k=8)** | **Persistence Baseline** | 44.53 | 47.91 | 0.9526 | — | 0.0% |
| | Ridge Regression | 11.53 | 22.06 | 0.9900 | 25.85 | 54.0% |
| | Random Forest | 7.07 | 9.97 | 0.9979 | 37.94 | 79.2% |
| | **Gradient Boosting (GBDT)** | **6.61** | **9.44** | **0.9982** | **38.47** | **80.3%** |

### 5.3 Grouped Permutation Feature Importance
Multicollinear mineral features (`EC`, `TDS`, `Cl`, `Hardness`, `Ca`) are permuted jointly as a single group to eliminate collinearity distortion:

| Rank | Feature Group / Telemetry Parameter | Permutation $\Delta\text{RMSE}$ (µS/cm) | Std Dev | Relative Importance (%) |
| :---: | :--- | :---: | :---: | :---: |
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

### 5.4 Risk Classification & WQRI Input Ablation
To verify that the risk classifier learns underlying chemical and operational dynamics rather than echoing the target index, classification is evaluated both with and without `WQRI_provisional` in the input feature matrix:

| Model | Macro F1 (Without WQRI) | Macro F1 (With WQRI) | Weighted F1 (Without WQRI) | Weighted F1 (With WQRI) |
| :--- | :---: | :---: | :---: | :---: |
| **Majority Baseline** | 0.225 | 0.225 | 0.343 | 0.343 |
| **Logistic Regression** | 0.658 | 0.658 | 0.985 | 0.985 |
| **Random Forest** | **0.994** | **0.994** | **0.991** | **0.991** |

> [!NOTE]
> **Internal Simulator Consistency**: The water quality risk class is a deterministic function of the simulated state variables (pH, EC, TDS, Hardness). Consequently, the high classification F1 score (0.994) demonstrates internal mathematical consistency with the simulator rather than empirical real-world classification skill on unmeasured physical water.

### 5.5 Prescriptive AI Recommendation Engine
The prescriptive engine couples predictive machine learning with multi-objective Pareto ranking:
1. **Source Ranking**: Evaluates candidate makeup sources (Freshwater, Condensate, Rainwater, Treated RO, Reclaimed).
2. **Proactive Replacement Timing**: Scans the forecasted trajectory using an **approximate forecast** (proportional conductivity concentration scaling: $\text{predicted WQRI} = \text{curr WQRI} \times \frac{\text{pred EC}}{\text{curr EC}}$) to identify the hour $t_{\text{replace}}$ where predicted WQRI crosses the proactive early-warning threshold ($0.51$).
3. **Factor Attribution**: Decomposes recommendation scoring using the active multi-objective weights:
   - Water Quality Risk Protection (WQRI): **45.0%**
   - Operating & Maintenance Cost: **30.0%**
   - Freshwater Conservation: **25.0%**

---

## 6. Real-Input-Driven Simulation Datasets vs. Empirical Inputs (Provenance Framework)

To preserve scientific rigor, every variable in the platform is tracked by its provenance class. Real empirical inputs comprise BDG2 data-center chilled water kW, local weather, and USGS river chemistry only; all basin state variables and operational trajectories are real-input-driven physical simulations:

| Variable Name | Unit | Provenance Tag | Source / Derivation Basis |
| :--- | :---: | :---: | :--- |
| **Thermal Load ($P_{thermal}$)** | MW | `MEASURED_INPUT` | ASHRAE BDG2 chilled-water telemetry (`Cockatoo_science_Rex` Data Center) |
| **Outdoor Temperature** | °C | `MEASURED_INPUT` | ASHRAE BDG2 site meteorological station telemetry |
| **Intake Water Chemistry** | mmol/L | `MEASURED_INPUT` | USGS Station 03431083 (Cumberland River, TN) 30-day continuous RDB stream |
| **Pilot Tower SCADA** | mixed | `MEASURED_INPUT` | EU Project AquaSPICE operational cooling tower blowdown telemetry |
| **Basin Water Volume ($V(t)$)** | m³ | `SIMULATED` | Basin dynamic mass-balance ODE ($\dot{V}_{in} - \dot{V}_{out} - \dot{V}_{evap}$) |
| **Dissolved Species ($Cl, SO_4, Ca$)** | mmol/L | `SIMULATED` | Non-volatile solute mass balance ODEs |
| **Basin Temperature** | °C | `SIMULATED` | Lumped thermal energy balance equation |
| **Water Age** | hours | `SIMULATED` | Dynamic age-inventory tracer balance equation |
| **Evaporation Flow** | m³/h | `DERIVED` | $\dot{V}_{evap} = 1.50 \times P_{thermal}$ (latent heat coupling) |
| **Total Dissolved Solids (TDS)** | mg/L | `DERIVED` | $\text{TDS} = 0.65 \times \text{EC}_{estimate}$ |
| **Cycles of Concentration (CoC)** | [-] | `DERIVED` | $C_{Cl, basin} / C_{Cl, makeup}$ |
| **Water Quality Risk Index (WQRI)** | [0, 1] | `DERIVED` | Multi-objective weighted sum of normalized ionic concentrations |
| **Scaling Rate** | g/m²/d | `SIMULATED [model estimate]` | Puckorius & LSI empirical precipitation surrogate model |
| **Corrosion Rate** | mpy | `SIMULATED [model estimate]` | Larson-Skold & chloride pitting empirical rate model |
| **Operating Cost** | ₹ INR | `DERIVED [assumed tariffs]` | Tariffs: ₹45/m³ water, ₹30/m³ sewer, ₹15/m³ chemical, ₹2,500/event descaling |

---

## 7. Threats to Validity & Scientific Limitations
1. **Surrogate Simulation vs. Physical Plant Sensors:** The digital twin solves dynamic mass and energy conservation equations driven by real data-center thermal power and intake water quality; internal basin volume and species concentrations are simulated states, not physical sensors inside an operating hyperscale data center.
2. **Pilot Tower Envelope (Range Check Only):** Simulated ranges overlap the pilot tower operating ranges (range check only; the pilot is a treatment pilot, not a data center).
3. **Unmodeled Geochemical Precipitation Equilibrium:** Precipitation kinetics (e.g. PHREEQC calcite/gypsum solid-phase speciation) and inhibitor threshold inhibition are approximated via empirical LSI/SRI/CRI indexes rather than full geochemical solvers.
4. **Conductivity Proxy Model:** Electrical conductivity is calculated via a proportional chloride-proxy model; in complex industrial blowdown waters, conductivity depends non-linearly on multi-ion speciation and temperature.
5. **Tariffs and Maintenance Cost Assumptions:** Cost figures reflect assumed municipal tariffs (₹45/m³ water, ₹30/m³ sewer, ₹15/m³ chemical, ₹2,500 descaling) and maintenance schedules; actual facility costs vary by region and contractual agreements.

---

## 8. Conclusion
HYDROTWIN-AI delivers a transparent, scientifically defensible digital twin architecture for evaporative data-center cooling water management. By combining mass-balance physical conservation, multi-horizon machine learning, explainable AI, and empirical driving telemetry, the framework provides actionable predictive foresight while maintaining strict physical fidelity and honest provenance accounting.

---

## References (IEEE Standard)
1. **Zhu et al.**, “Digital twin-driven energy consumption management of integrated heat pipe cooling system for a data center,” *Applied Energy*, vol. 359, p. 123840, 2024. [DOI: 10.1016/j.apenergy.2024.123840](https://doi.org/10.1016/j.apenergy.2024.123840)
2. **Wang et al.**, “Multi-objective optimal scheduling of laminar cooling water supply system for hot rolling mills driven by digital twin for energy-saving,” *Journal of Process Control*, vol. 124, pp. 101–114, 2023. [DOI: 10.1016/j.jprocont.2023.01.004](https://doi.org/10.1016/j.jprocont.2023.01.004)
3. **Chen, Tu, and Yang**, “Parameter prediction optimization of data center’s heat dissipation system using machine learning algorithms,” *Applied Thermal Engineering*, vol. 228, p. 121047, 2023. [DOI: 10.1016/j.applthermaleng.2023.121047](https://doi.org/10.1016/j.applthermaleng.2023.121047)
4. “Optimal design of data center cooling systems concerning multi-chiller system configuration and component selection for energy-efficient operation and maximized free-cooling,” *Renewable Energy*, vol. 139, pp. 1432–1445, 2019. [DOI: 10.1016/j.renene.2019.05.127](https://doi.org/10.1016/j.renene.2019.05.127)
