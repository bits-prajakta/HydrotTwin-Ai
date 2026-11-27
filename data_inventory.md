# HYDROTWIN-AI Raw Data Inventory

This inventory documents all raw datasets downloaded and stored under `datasets/` for the **HydroTwin-AI** research dataset build.

---

## 1. USGS Real-Time Water Quality Stream (Intake Makeup Chemistry)

Site: **USGS 03431083 (CUMBERLAND RIVER AT WOODLAND ST AT NASHVILLE, TN)**
Format: **USGS RDB format (tab-delimited, '#' comment headers, second row = format width codes)**

### Parameter Mapping and Units:
- `datetime`: Observation timestamp (ISO format `YYYY-MM-DD HH:MM`)
- `tz_cd`: Time zone code (`CST` / `CDT`)
- `*_00010`: Water Temperature in **degrees Celsius (°C)** (USGS parameter code `00010`)
- `*_00010_cd`: Data-qualification code for Temperature ('P' = Provisional data subject to revision)
- `*_00095`: Specific Conductance at 25 °C in **µS/cm** (USGS parameter code `00095`)
- `*_00095_cd`: Data-qualification code for Specific Conductance ('P' = Provisional)
- `*_00400`: pH in **Standard Units [-]** (USGS parameter code `00400`)
- `*_00400_cd`: Data-qualification code for pH ('P' = Provisional)

*Source of Units*: Official USGS NWIS Parameter Code Dictionary (USGS National Water Information System).

### Detailed File Summaries:

#### File: `usgs_water_quality_03431083_30d.rdb` (Primary 30-day dataset)
- **Path**: `C:\Users\Admin\OneDrive\Desktop\hydrotwin_ai\datasets\usgs\usgs_water_quality_03431083_30d.rdb`
- **Row Count**: 2,880 valid data rows (excluding format row)
- **Timestamp Range**: `2026-10-22 10:00:00` to `2026-11-21 08:45:00`
- **Sampling Interval**: 15 minutes
- **Time Zones Present**: {'CST': 1952, 'CDT': 928}
- **Columns & Data Types**:
  - `agency_cd`: `object` (0.00% missing)
  - `site_no`: `object` (0.00% missing)
  - `datetime`: `datetime64[ns]` (0.00% missing)
  - `tz_cd`: `object` (0.00% missing)
  - `131093_00010`: `object` (0.00% missing)
  - `131093_00010_cd`: `object` (0.00% missing)
  - `131094_00095`: `object` (0.00% missing)
  - `131094_00095_cd`: `object` (0.00% missing)
  - `131095_00400`: `object` (0.00% missing)
  - `131095_00400_cd`: `object` (0.00% missing)
- **Data Qualifiers & Data Health**:
  - Temp `131093_00010_cd`: {'P': 2880} (0 bad/rejected records)
  - EC `131094_00095_cd`: {'P': 2880} (0 bad/rejected records)
  - pH `131095_00400_cd`: {'P': 2880} (0 bad/rejected records)
  - Measured Ranges: Temp [8.4, 19.8] °C, EC [215, 657] µS/cm, pH [7.70, 8.60]

#### File: `usgs_water_quality_03431083_7d.rdb` (7-day verification dataset in usgs/)
- **Path**: `C:\Users\Admin\OneDrive\Desktop\hydrotwin_ai\datasets\usgs\usgs_water_quality_03431083_7d.rdb`
- **Row Count**: 668 valid data rows (excluding format row)
- **Timestamp Range**: `2026-11-14 10:00:00` to `2026-11-21 08:45:00`
- **Sampling Interval**: 15 minutes
- **Time Zones Present**: {'CST': 668}
- **Columns & Data Types**:
  - `agency_cd`: `object` (0.00% missing)
  - `site_no`: `object` (0.00% missing)
  - `datetime`: `datetime64[ns]` (0.00% missing)
  - `tz_cd`: `object` (0.00% missing)
  - `131093_00010`: `object` (0.00% missing)
  - `131093_00010_cd`: `object` (0.00% missing)
  - `131094_00095`: `object` (0.00% missing)
  - `131094_00095_cd`: `object` (0.00% missing)
  - `131095_00400`: `object` (0.00% missing)
  - `131095_00400_cd`: `object` (0.00% missing)
- **Data Qualifiers & Data Health**:
  - Temp `131093_00010_cd`: {'P': 668} (0 bad/rejected records)
  - EC `131094_00095_cd`: {'P': 668} (0 bad/rejected records)
  - pH `131095_00400_cd`: {'P': 668} (0 bad/rejected records)
  - Measured Ranges: Temp [8.4, 11.6] °C, EC [599, 647] µS/cm, pH [8.30, 8.60]

#### File: `usgs_water_quality_03431083_7d.rdb` (Third unlabeled 7-day dataset in datasets/ root)
- **Path**: `C:\Users\Admin\OneDrive\Desktop\hydrotwin_ai\datasets\usgs_water_quality_03431083_7d.rdb`
- **Row Count**: 669 valid data rows (excluding format row)
- **Timestamp Range**: `2026-11-14 09:45:00` to `2026-11-21 08:45:00`
- **Sampling Interval**: 15 minutes
- **Time Zones Present**: {'CST': 669}
- **Columns & Data Types**:
  - `agency_cd`: `object` (0.00% missing)
  - `site_no`: `object` (0.00% missing)
  - `datetime`: `datetime64[ns]` (0.00% missing)
  - `tz_cd`: `object` (0.00% missing)
  - `131093_00010`: `object` (0.00% missing)
  - `131093_00010_cd`: `object` (0.00% missing)
  - `131094_00095`: `object` (0.00% missing)
  - `131094_00095_cd`: `object` (0.00% missing)
  - `131095_00400`: `object` (0.00% missing)
  - `131095_00400_cd`: `object` (0.00% missing)
- **Data Qualifiers & Data Health**:
  - Temp `131093_00010_cd`: {'P': 669} (0 bad/rejected records)
  - EC `131094_00095_cd`: {'P': 669} (0 bad/rejected records)
  - pH `131095_00400_cd`: {'P': 669} (0 bad/rejected records)
  - Measured Ranges: Temp [8.4, 11.6] °C, EC [599, 647] µS/cm, pH [8.30, 8.60]

---

## 2. Mendeley Cooling Tower Pilot Testing Telemetry

**Source Title**: *Pilot Testings Water Treatment (Comparison of Water Minimization Strategies for Recirculating Evaporative Cooling Towers)*  
**DOI**: `10.17632/249yhxbcvj.1`  
**Delimiters**: Semicolon (`;`) delimited CSVs  
**Time Resolution**: 2-minute sensor sampling interval  

### System Architecture Derived from Contents:
The pilot testing investigated water minimization in recirculating evaporative cooling towers by treating two critical streams:
1. **`CTBD` (Cooling Tower BlowDown)**: The concentrated effluent purged from the basin to manage mineral scaling and salinity.
2. **`CTMU` / `RAW W` (Cooling Tower MakeUp / Raw Water)**: The incoming municipal/surface water intake fed to replenish evaporative losses.

Three advanced water treatment processes were tested in parallel pilots:
- **`RO` (Reverse Osmosis)**: High-pressure membrane demineralization measuring feed, permeate (purified water), and concentrate (brine reject) conductivity, flow rates, pH, temperature, pressure, and membrane performance.
- **`UF` (Ultrafiltration)**: Porous membrane pre-filtration measuring filtrate flow, feed pressure, transmembrane pressure (TMP), and permeability.
- **`BACF` (Biological Activated Carbon Filter) / `GAC` (Granular Activated Carbon)**: Adsorption filter measuring bed flow, pressure drop, viscosity, and water permeability.

### Detailed File Summaries:

#### File: `RO_CTBD.csv`
- **System Stream**: Reverse Osmosis treating Cooling Tower BlowDown (Basin Water)
- **Row Count**: 20,984
- **Timestamp Range**: `19.07.2022 00:01` to `16.08.2022 17:15` (2-minute resolution)
- **Columns (42)**:
  - `Time`: `object` (0.00% missing)
  - `Stream`: `object` (0.00% missing)
  - `RO_EC-OSMO_Feed`: `float64` (0.00% missing)
  - `RO_EC-OSMO_Concentrate`: `float64` (0.00% missing)
  - `RO_EC-OSMO_Perm`: `float64` (0.00% missing)
  - `RO_EC-TDS_Feed`: `float64` (0.00% missing)
  - `RO_EC-TDS_Conc`: `float64` (0.00% missing)
  - `RO_EC-TDS_Perm`: `float64` (0.00% missing)
  - `$RT_DIS$`: `float64` (99.03% missing)
  - `DB_Settings_Recovery`: `float64` (1.44% missing)
  - `RO_Feed_Cond`: `float64` (1.44% missing)
  - `RO_Perm_Cond`: `float64` (1.44% missing)
  - `RO_Conc_Cond`: `float64` (1.44% missing)
  - `RO_Feed_CL`: `float64` (1.44% missing)
  - `RO_Conc_Return_Flow`: `float64` (1.44% missing)
  - *(and 27 additional columns)*
- **Key Measured Telemetry**:
  - Conductivity (`RO_Feed_Cond`, `RO_Perm_Cond`, `RO_Conc_Cond`): µS/cm
  - pH (`RO_Feed_pH`): Standard pH units [0 - 14]
  - Water Temperature (`RO_Feed_T`): °C
  - Flow Rates (`RO_Feed_Flow_ultrasonic`, `RO_Perm_Flow`, `RO_Conc_Flow`): L/h
  - Tank Inventory (`RO_Feedtank_Level`): % / mm level
  - TDS / Free Chlorine (`RO_EC-TDS_Feed`, `RO_Feed_CL`): ratio [-] and mg/L

#### File: `RO_CTMU_Enhanced.csv`
- **System Stream**: Reverse Osmosis treating Cooling Tower MakeUp (Raw Feedwater)
- **Row Count**: 17,984
- **Timestamp Range**: `10.06.2022 00:01` to `05.07.2022 23:58` (2-minute resolution)
- **Columns (42)**:
  - `Time`: `object` (0.00% missing)
  - `Stream`: `object` (0.00% missing)
  - `RO_EC-OSMO_Feed`: `float64` (0.00% missing)
  - `RO_EC-OSMO_Concentrate`: `float64` (0.00% missing)
  - `RO_EC-OSMO_Perm`: `float64` (0.00% missing)
  - `RO_EC-TDS_Feed`: `float64` (0.00% missing)
  - `RO_EC-TDS_Conc`: `float64` (0.00% missing)
  - `RO_EC-TDS_Perm`: `float64` (0.00% missing)
  - `$RT_DIS$`: `float64` (99.03% missing)
  - `DB_Settings_Recovery`: `float64` (1.31% missing)
  - `RO_Feed_Cond`: `float64` (1.31% missing)
  - `RO_Perm_Cond`: `float64` (1.31% missing)
  - `RO_Conc_Cond`: `float64` (1.31% missing)
  - `RO_Feed_CL`: `float64` (1.31% missing)
  - `RO_Conc_Return_Flow`: `float64` (1.31% missing)
  - *(and 27 additional columns)*
- **Key Measured Telemetry**:
  - Conductivity (`RO_Feed_Cond`, `RO_Perm_Cond`, `RO_Conc_Cond`): µS/cm
  - pH (`RO_Feed_pH`): Standard pH units [0 - 14]
  - Water Temperature (`RO_Feed_T`): °C
  - Flow Rates (`RO_Feed_Flow_ultrasonic`, `RO_Perm_Flow`, `RO_Conc_Flow`): L/h
  - Tank Inventory (`RO_Feedtank_Level`): % / mm level
  - TDS / Free Chlorine (`RO_EC-TDS_Feed`, `RO_Feed_CL`): ratio [-] and mg/L

#### File: `UF_CTBD.csv`
- **System Stream**: Ultrafiltration treating Cooling Tower BlowDown
- **Row Count**: 20,467
- **Timestamp Range**: `19.07.2022 00:01` to `16.08.2022 12:05` (2-minute resolution)
- **Columns (11)**:
  - `Time`: `object` (0.00% missing)
  - `UF_Filtrate_Flow`: `float64` (0.15% missing)
  - `UF_Feed_Flow`: `float64` (0.10% missing)
  - `UF_Feed_p`: `float64` (0.08% missing)
  - `UF_Conc_p`: `float64` (0.14% missing)
  - `UF_Filtrate_p`: `float64` (0.15% missing)
  - `UF_Feedtank_T`: `float64` (0.08% missing)
  - `UF_TCF_20deg`: `float64` (0.00% missing)
  - `UF_TMP_[bar]`: `float64` (0.00% missing)
  - `UF_WP_[L/m²/h/bar]`: `object` (0.00% missing)
  - `UF_NWP_20deg`: `object` (0.00% missing)

#### File: `UF_CTMU_Enhanced.csv`
- **System Stream**: Ultrafiltration treating Cooling Tower MakeUp
- **Row Count**: 17,708
- **Timestamp Range**: `10.06.2022 00:01` to `05.07.2022 23:58` (2-minute resolution)
- **Columns (11)**:
  - `Time`: `object` (0.00% missing)
  - `UF_Filtrate_Flow`: `float64` (0.07% missing)
  - `UF_Feed_Flow`: `float64` (0.05% missing)
  - `UF_Feed_p`: `float64` (0.04% missing)
  - `UF_Conc_p`: `float64` (0.06% missing)
  - `UF_Filtrate_p`: `float64` (0.07% missing)
  - `UF_Feedtank_T`: `float64` (0.04% missing)
  - `UF_TCF_20deg`: `float64` (0.00% missing)
  - `UF_TMP_[bar]`: `float64` (0.00% missing)
  - `UF_WP_[L/m²/h/bar]`: `object` (0.00% missing)
  - `UF_NWP_20deg`: `object` (0.00% missing)

#### File: `BACF_CTBD.csv`
- **System Stream**: Biological Activated Carbon Filter on Cooling Tower BlowDown
- **Row Count**: 977,206
- **Timestamp Range**: `19.07.2022 00:01` to `nan` (2-minute resolution)
- **Columns (9)**:
  - `Time`: `object` (97.88% missing)
  - `GAC_Feed_Flow`: `float64` (97.90% missing)
  - `GAC_Feed_p`: `float64` (97.90% missing)
  - `GAC_Feedtank_T`: `float64` (97.90% missing)
  - `GAC_Feed_visc_T [mPas]`: `float64` (0.00% missing)
  - `GAC_visc_T/visc_20`: `float64` (0.00% missing)
  - `GAC_TCF_20d`: `float64` (0.00% missing)
  - `GAC_WP_[L/m²hbar]`: `object` (0.00% missing)
  - `GAC_NWP_20deg_[L/m²hbar]`: `object` (0.00% missing)

#### File: `BACF_CTMU_Enhanced.csv`
- **System Stream**: Biological Activated Carbon Filter on Cooling Tower MakeUp
- **Row Count**: 17,932
- **Timestamp Range**: `10.06.2022 00:01` to `05.07.2022 23:58` (2-minute resolution)
- **Columns (9)**:
  - `Time`: `object` (0.00% missing)
  - `GAC_Feed_Flow`: `float64` (1.02% missing)
  - `GAC_Feed_p`: `float64` (1.02% missing)
  - `GAC_Feedtank_T`: `float64` (1.02% missing)
  - `GAC_Feed_visc_T [mPas]`: `float64` (0.00% missing)
  - `GAC_visc_T/visc_20`: `float64` (0.00% missing)
  - `GAC_TCF_20d`: `float64` (0.00% missing)
  - `GAC_WP_[L/m²hbar]`: `object` (0.00% missing)
  - `GAC_NWP_20deg_[L/m²hbar]`: `object` (0.00% missing)

---

## 3. BDG2 (Building Data Genome Project 2 - ASHRAE)

**Source**: buds-lab / ASHRAE Great Energy Predictor III  
**Publication**: Miller et al. (2020), *Nature Scientific Data*  
**Units**: Hourly cumulative energy meter readings in **kWh** (kilowatt-hours per hour = average power in kW). Weather temperatures in **°C**.

### Detailed File Summaries:

#### File: `metadata.csv`
- **Description**: Building metadata (site, space usage, floor area)
- **Row Count**: 1,636
- **Column Count**: 32
- **Key Columns Sample**: `['building_id', 'site_id', 'building_id_kaggle', 'site_id_kaggle', 'primaryspaceusage', 'sub_primaryspaceusage', 'sqm', 'sqft']`

#### File: `weather.csv`
- **Description**: Site meteorological weather records (ambient dry-bulb, dew point, humidity)
- **Row Count**: 331,166
- **Column Count**: 10
- **Key Columns Sample**: `['timestamp', 'site_id', 'airTemperature', 'cloudCoverage', 'dewTemperature', 'precipDepth1HR', 'precipDepth6HR', 'seaLvlPressure']`
- **Time Span**: `2016-01-01 00:00:00` to `2017-12-31 23:00:00` (hourly resolution)

#### File: `chilledwater_cleaned.csv`
- **Description**: Hourly chilled-water cooling meter readings across 556 buildings
- **Row Count**: 17,544
- **Column Count**: 556
- **Key Columns Sample**: `['timestamp', 'Panther_office_Clementine', 'Panther_lodging_Cora', 'Panther_education_Teofila', 'Panther_education_Jerome', 'Panther_retail_Kristina', 'Panther_education_Neal', 'Panther_lodging_Kara']`
- **Time Span**: `2016-01-01 00:00:00` to `2017-12-31 23:00:00` (hourly resolution)

#### File: `water_cleaned.csv`
- **Description**: Hourly domestic water consumption meter readings across 147 buildings
- **Row Count**: 17,544
- **Column Count**: 147
- **Key Columns Sample**: `['timestamp', 'Panther_lodging_Cora', 'Panther_office_Hannah', 'Panther_lodging_Hattie', 'Panther_education_Teofila', 'Panther_education_Jerome', 'Panther_retail_Felix', 'Panther_parking_Asia']`
- **Time Span**: `2016-01-01 00:00:00` to `2017-12-31 23:00:00` (hourly resolution)

---

## 4. Decisions Section: Stream Allocation & Justification

| Stream | Role in HYDROTWIN-AI | Selected Source File | Justification |
| :--- | :--- | :--- | :--- |
| **Stream A (Thermal Heat Load)** | Drives evaporative water dissipation ($E = 1.5 \times MW_{th}$) | `bdg2/chilledwater_cleaned.csv` (`Bull_office_Chantel`) | High-completeness (99.78% over 2016-2017, 100% in chosen summer window), peak thermal dissipation of 2.63 MW (within target 1-3 MW window), co-located with Site `Bull` weather. |
| **Stream C (Ambient Weather)** | Cold-water basin temperature via psychrometric wet-bulb + approach | `bdg2/weather.csv` (Site `Bull`) | Exact geographic and calendar match to Stream A; provides `airTemperature` and `dewTemperature` to calculate wet-bulb via Magnus + Stull (2011). |
| **Stream B (Makeup Chemistry)** | Chemical intake concentration ($EC, pH, T, Cl, SO_4, Ca$) | `usgs/usgs_water_quality_03431083_30d.rdb` | Continuous 15-minute empirical physical sensor records from real river intake (0 missing records, 100% provisional quality code 'P'). Aligned onto Stream A via elapsed time. |
| **Stream D (Cooling Tower Reference)** | Ground-truth empirical ranges for sanity checking | `mendeley_cooling_tower/RO_CTBD.csv` & `RO_CTMU_Enhanced.csv` | Kept separate from simulation trajectories. Contains 20,984 rows of actual cooling tower blowdown and makeup conductivity, pH, and flows to validate simulated CoC and concentration boundaries. |

---
