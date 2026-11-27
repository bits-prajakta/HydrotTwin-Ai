# Data Sources and Provenance Documentation

This document provides complete bibliographic citations, licensing details, and variable mappings for all real-world empirical datasets utilized in **HydroTwin-AI**.

---

## 1. Building Data Genome Project 2 (BDG2)

### Provenance and Description
The Building Data Genome 2 (BDG2) is an open-access research benchmark dataset comprising 3,053 non-residential building energy and water meter time series across 19 global research sites collected over 2016–2017. 

In **HydroTwin-AI**, Stream A (Thermal Cooling Demand) utilizes real measured hourly chilled water meter telemetry from data-center building `Cockatoo_science_Rex` (5,584 m² net floor area, ASHRAE data center classification). Stream C (Meteorological Environment) utilizes co-located hourly weather data (`weather.csv`, Site `Bull`) providing dry-bulb air temperature and dew point.

### Bibliographic Citation
> Miller, C., Kathirgamanathan, A., Picchetti, B., Arjunan, P., Park, J. Y., Nagy, Z., ... & Schiavon, S. (2020). **The Building Data Genome 2 – A public dataset of 3,053 energy meters from 1,636 buildings**. *Scientific Data*, 7(1), 368.  
> DOI: [10.1038/s41597-020-00715-x](https://doi.org/10.1038/s41597-020-00715-x)

### Repository and Files
- Official Repository: [https://github.com/buds-lab/building-data-genome-project-2](https://github.com/buds-lab/building-data-genome-project-2)
- Local Files:
  - `datasets/bdg2/chilledwater_cleaned.csv` (Thermal cooling demand)
  - `datasets/bdg2/weather.csv` (Ambient meteorological temperature and humidity)
  - `datasets/bdg2/metadata.csv` (Building metadata)
  - `datasets/bdg2/water_cleaned.csv` (Domestic water consumption)

### License
- **License**: Creative Commons Attribution 4.0 International (CC BY 4.0) / MIT Open Access.
- Free for academic and research use with attribution.

---

## 2. United States Geological Survey (USGS NWIS)

### Provenance and Description
Stream B (Intake Water Chemistry) is driven by physical sensor records from the USGS National Water Information System (NWIS). Telemetry was captured from Station `03431083` located on the Cumberland River at Woodland Street at Nashville, Tennessee. 

The dataset provides 15-minute continuous real-time physical sensor observations with 100% data qualifier code 'P' (Provisional data approved for publication).

### Bibliographic Citation
> U.S. Geological Survey. (2026). **National Water Information System data available on the World Wide Web (USGS Water Data for the Nation)**. USGS Station 03431083 (Cumberland River at Woodland St at Nashville, TN).  
> Service URL: [https://waterservices.usgs.gov/nwis/iv/?sites=USGS:03431083](https://waterservices.usgs.gov/nwis/iv/?sites=USGS:03431083)

### Monitored Parameters:
- Parameter `00010`: Water Temperature in degrees Celsius (°C)
- Parameter `00095`: Specific Conductance at 25 °C in microsiemens per centimeter (µS/cm)
- Parameter `00400`: pH in standard pH units [-]

### Local Files:
- `datasets/usgs/usgs_water_quality_03431083_30d.rdb` (Primary 30-day stream, 2,880 rows)
- `datasets/usgs/usgs_water_quality_03431083_7d.rdb` (Verification stream, 668 rows)

### License
- **License**: U.S. Government Work / Public Domain.
- Information presented from USGS NWIS is in the public domain and may be distributed or copied freely without copyright restriction.

---

## 3. Mendeley Data / AquaSPICE Pilot Cooling Tower Telemetry

### Provenance and Description
Stream D (Empirical Pilot Cooling Tower Reference) utilizes real operational pilot-scale cooling tower telemetry collected during the EU Horizon 2020 AquaSPICE project ("Advancing Sustainability of Process Industries through Digital and Circular Water Innovations").

The dataset contains high-frequency (2-minute resolution) telemetry from an industrial cooling tower pilot plant integrating a Cooling Tower Blowdown (CTBD) water recovery system equipped with Biological Activated Carbon Filtration (BACF), Ultrafiltration (UF), and Reverse Osmosis (RO).

### Bibliographic Citation
> Müller, S. I., Chapanova, G., Diekow, T., Kaiser, C., Hamelink, L., Hitsov, I., & Wyseure, L. (2023). **Pilot Testings Water Treatment (Comparison of Water Minimization Strategies for Cooling Towers)**. *Mendeley Data*, Version 1.  
> DOI: [10.17632/249yhxbcvj.1](https://doi.org/10.17632/249yhxbcvj.1)  
> *Context & Limitation:* Real operational pilot-scale industrial wastewater treatment and cooling tower blowdown pilot plant (EU Horizon 2020 AquaSPICE project, Grant Agreement No. 958396); range check reference only, not an operating hyperscale data center.

### Local Files:
- `datasets/mendeley_cooling_tower/RO_CTBD.csv` (RO feed/permeate/concentrate flow and conductivity)
- `datasets/mendeley_cooling_tower/RO_CTMU_Enhanced.csv` (RO treatment on cooling tower makeup)
- `datasets/mendeley_cooling_tower/BACF_CTBD.csv` (Biological Activated Carbon Filter on blowdown)
- `datasets/mendeley_cooling_tower/UF_CTBD.csv` (Ultrafiltration on blowdown)
- `datasets/processed/mendeley_reference.csv` (Preprocessed multi-stream reference containing 20,984 intervals)

### License
- **License**: Creative Commons Attribution 4.0 International (CC BY 4.0).
- Permitted to share and adapt with appropriate credit.

---

## 4. Summary of Data Provenance Architecture

```
+------------------------------------+       +------------------------------------+
| ASHRAE BDG2                        |       | USGS NWIS Station 03431083         |
| Chilled Water Meter (Real Driving) |       | River Intake Chemistry (Real)      |
| File: bdg2/chilledwater_cleaned.csv|       | File: usgs/water_quality_30d.rdb   |
+-----------------+------------------+       +-----------------+------------------+
                  |                                            |
                  | Thermal Dissipation                        | Intake Mineral Mass
                  v                                            v
+---------------------------------------------------------------------------------+
|                   HYDROTWIN-AI PHYSICAL SIMULATION ENGINE                       |
|           Well-Mixed Basin Mass Balance & Chemical Kinetic Equations            |
|       (Basin Volume, Water Age, EC, pH Drift, TDS, Hardness, LSI, WQRI)         |
+---------------------------------------------------------------------------------+
                                      |
                                      | Simulated State & Actuator Commands
                                      v
+------------------------------------+       +------------------------------------+
| Processed Digital Twin Benchmark   |       | Mendeley AquaSPICE Pilot Tower     |
| File: hydrotwin_dataset.csv        | <===> | Independent Ground-Truth Bounds    |
| (18 runs x 145 steps = 2,610 rows) | Range | File: mendeley_reference.csv       |
| Status: SIMULATED from Real Drivers| Check | Status: MEASURED Pilot Telemetry   |
+------------------------------------+       +------------------------------------+
```
