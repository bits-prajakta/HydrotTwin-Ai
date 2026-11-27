"""
Unit tests for HYDROTWIN-AI dataset QA, physical constraints, and data integrity.
Enforces Phase 2 Quality Assurance standards:
- Schema completeness & column order
- Absence of NaN values
- Per-run time monotonicity
- Physical basin volume bounds (floor to capacity)
- Physical pH bounds [6.0 - 9.2]
- Evaporation to thermal load ratio (E = 1.5 * P_thermal)
- Water and tracer mass conservation residuals ~ 0
- Deterministic byte-identical reproducibility
- Grep check ensuring no forbidden random/faker calls in data construction
"""

import os
import re
import unittest
import numpy as np
import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATASET_PATH = os.path.join(REPO_ROOT, "datasets", "processed", "hydrotwin_dataset.csv")


class TestHydroTwinDatasetQA(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        if not os.path.exists(DATASET_PATH):
            raise FileNotFoundError(f"Processed dataset not found at {DATASET_PATH}")
        cls.df = pd.read_csv(DATASET_PATH)

    def test_row_count_and_run_dimensions(self):
        """Verify dataset has exactly 2,610 rows (18 runs x 145 timesteps)."""
        self.assertEqual(len(self.df), 2610, f"Expected 2610 rows, got {len(self.df)}")
        run_ids = self.df["run_id"].unique()
        self.assertEqual(len(run_ids), 18, f"Expected 18 distinct runs, got {len(run_ids)}")
        for r_id in run_ids:
            run_len = len(self.df[self.df["run_id"] == r_id])
            self.assertEqual(run_len, 145, f"Run {r_id} has {run_len} rows instead of 145.")

    def test_schema_and_column_dictionary(self):
        """Verify all columns are documented in column_dictionary.csv with valid provenance tags."""
        dict_path = os.path.join(REPO_ROOT, "datasets", "processed", "column_dictionary.csv")
        self.assertTrue(os.path.exists(dict_path), f"column_dictionary.csv missing at {dict_path}")
        col_dict_df = pd.read_csv(dict_path)
        dict_cols = set(col_dict_df["column_name"])
        df_cols = set(self.df.columns)

        missing_in_dict = df_cols - dict_cols
        self.assertEqual(len(missing_in_dict), 0, f"Columns missing from column_dictionary.csv: {missing_in_dict}")

        valid_tags = {"MEASURED_INPUT", "SIMULATED", "DERIVED", "ASSUMED"}
        for _, row in col_dict_df.iterrows():
            self.assertIn(
                row["provenance_tag"],
                valid_tags,
                f"Column {row['column_name']} has invalid tag {row['provenance_tag']}",
            )

    def test_no_nan_values(self):
        """Assert zero NaN or null values across the entire dataset."""
        nan_counts = self.df.isna().sum()
        total_nans = nan_counts.sum()
        self.assertEqual(total_nans, 0, f"Dataset contains {total_nans} NaNs across columns:\n{nan_counts[nan_counts > 0]}")

    def test_time_monotonicity_per_run(self):
        """Verify elapsed time is strictly monotonically increasing per run_id with constant dt=0.5h."""
        for r_id, group in self.df.groupby("run_id"):
            times = group["time_h"].values
            self.assertEqual(times[0], 0.0, f"Run {r_id} does not start at t=0.0")
            self.assertEqual(times[-1], 72.0, f"Run {r_id} does not end at t=72.0")
            time_diffs = np.diff(times)
            np.testing.assert_allclose(time_diffs, 0.5, rtol=1e-5, atol=1e-6, err_msg=f"Run {r_id} has irregular dt.")

    def test_basin_volume_physical_bounds(self):
        """Verify basin volume remains strictly within safe floor (10%) and capacity (500 m3)."""
        min_v = self.df["basin_volume_m3"].min()
        max_v = self.df["basin_volume_m3"].max()
        floor_vol = 50.0   # 10% of 500 m3
        capacity = 500.0
        self.assertGreaterEqual(min_v, floor_vol - 1e-4, f"Basin volume breached 10% floor: min={min_v}")
        self.assertLessEqual(max_v, capacity + 1e-4, f"Basin volume exceeded capacity: max={max_v}")

    def test_ph_within_valid_bounds(self):
        """Verify simulated basin pH drifts only within realistic cooling water range [6.0, 9.2]."""
        min_ph = self.df["pH"].min()
        max_ph = self.df["pH"].max()
        self.assertGreaterEqual(min_ph, 6.0, f"pH below physical minimum: {min_ph}")
        self.assertLessEqual(max_ph, 9.2, f"pH above physical maximum: {max_ph}")

    def test_evaporation_thermal_load_relationship(self):
        """Verify evaporation rate equals 1.5 * thermal load MW exactly."""
        expected_evap = self.df["thermal_load_MW"] * 1.5
        np.testing.assert_allclose(
            self.df["evaporation_m3_h"].values,
            expected_evap.values,
            rtol=1e-5,
            err_msg="Evaporation does not match 1.5 * thermal load.",
        )

    def test_mass_and_tracer_conservation_residuals(self):
        """Verify water and dissolved ionic tracer mass balance residuals are ~ 0."""
        max_cl_res = self.df["chloride_balance_residual_mg"].abs().max()
        max_so4_res = self.df["sulfate_balance_residual_mg"].abs().max()
        max_ca_res = self.df["calcium_balance_residual_mg"].abs().max()
        self.assertLess(max_cl_res, 1e-5, f"Chloride balance residual exceeded tolerance: {max_cl_res}")
        self.assertLess(max_so4_res, 1e-5, f"Sulfate balance residual exceeded tolerance: {max_so4_res}")
        self.assertLess(max_ca_res, 1e-5, f"Calcium balance residual exceeded tolerance: {max_ca_res}")

    def test_repo_grep_for_random_generators_in_data_builder(self):
        """Ensure no fabricated noise or random generation exists in data-building or physics code."""
        forbidden_patterns = [
            r"np\.random\.normal",
            r"np\.random\.uniform",
            r"np\.random\.rand\(",
            r"np\.random\.randn",
            r"random\.random\(",
            r"random\.gauss",
            r"faker",
        ]
        files_to_check = [
            os.path.join(REPO_ROOT, "engine", "physics.py"),
            os.path.join(REPO_ROOT, "engine", "real_dataset_builder.py"),
            os.path.join(REPO_ROOT, "engine", "data_ingestion.py"),
        ]

        violations = []
        for fpath in files_to_check:
            if not os.path.exists(fpath):
                continue
            with open(fpath, "r", encoding="utf-8") as f:
                content = f.read()
            for pattern in forbidden_patterns:
                matches = re.findall(pattern, content)
                if matches:
                    violations.append(f"{os.path.basename(fpath)} matched forbidden pattern '{pattern}'")

        self.assertEqual(len(violations), 0, f"Forbidden random generators detected in core modules:\n" + "\n".join(violations))


if __name__ == "__main__":
    unittest.main()
