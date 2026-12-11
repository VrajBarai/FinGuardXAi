"""Unit tests for DatasetVerifier using synthetic fixtures."""

import unittest
from typing import Any, Dict
from pathlib import Path
import sys
import numpy as np
import pandas as pd

# Add ml-service/src to sys.path
test_dir = Path(__file__).resolve().parent
src_dir = test_dir.parent / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from data.verifier import DatasetVerifier, EXPECTED_COLUMNS


def create_synthetic_dataset(
    n_rows: int = 100,
    n_fraud: int = 5,
    add_nan: bool = False,
    add_inf: bool = False,
    non_numeric: bool = False,
    duplicates: int = 0,
) -> pd.DataFrame:
    """Generates a small synthetic DataFrame conforming to the schema."""
    rng = np.random.default_rng(42)
    data: Dict[str, Any] = {"Time": np.arange(n_rows, dtype=np.float64)}
    for i in range(1, 29):
        data[f"V{i}"] = rng.standard_normal(n_rows)
    data["Amount"] = rng.uniform(1.0, 500.0, n_rows)

    # Imbalanced binary class
    classes = np.zeros(n_rows, dtype=np.int64)
    if n_fraud > 0:
        fraud_idx = rng.choice(n_rows, size=n_fraud, replace=False)
        classes[fraud_idx] = 1
    data["Class"] = classes

    df = pd.DataFrame(data)

    if duplicates > 0:
        dup_rows = df.iloc[:duplicates].copy()
        df = pd.concat([df, dup_rows], ignore_index=True)

    if add_nan:
        df.loc[0, "V1"] = np.nan

    if add_inf:
        df.loc[1, "V2"] = np.inf

    if non_numeric:
        df["V3"] = "corrupted_string"

    return df


class TestDatasetVerifier(unittest.TestCase):
    """Test suite for DatasetVerifier."""

    def test_valid_synthetic_dataset(self):
        """Tests that a dataset meeting specified expectations passes."""
        df = create_synthetic_dataset(n_rows=100, n_fraud=10)
        verifier = DatasetVerifier(
            expected_rows=100,
            expected_cols=31,
            expected_fraud=10,
            expected_legit=90,
        )
        report = verifier.verify_dataframe(df)

        self.assertTrue(report.is_valid)
        self.assertTrue(report.rows_match)
        self.assertTrue(report.cols_match)
        self.assertTrue(report.columns_match)
        self.assertEqual(report.missing_value_count, 0)
        self.assertEqual(report.inf_value_count, 0)
        self.assertTrue(report.all_numeric)
        self.assertEqual(len(report.errors), 0)

    def test_missing_file_detection(self):
        """Tests verification on a nonexistent file path."""
        verifier = DatasetVerifier()
        report = verifier.verify_file("nonexistent_creditcard.csv")

        self.assertFalse(report.is_valid)
        self.assertFalse(report.file_exists)
        self.assertIn("not found", report.errors[0])

    def test_missing_columns_detected(self):
        """Tests that missing required columns are flagged as errors."""
        df = create_synthetic_dataset(n_rows=50, n_fraud=2)
        df_dropped = df.drop(columns=["V10", "Amount"])

        verifier = DatasetVerifier(
            expected_rows=50,
            expected_cols=31,
            expected_fraud=2,
            expected_legit=48,
        )
        report = verifier.verify_dataframe(df_dropped)

        self.assertFalse(report.is_valid)
        self.assertFalse(report.columns_match)
        self.assertIn("Amount", report.missing_columns)
        self.assertIn("V10", report.missing_columns)

    def test_missing_values_detected(self):
        """Tests that NaN values are flagged as errors."""
        df = create_synthetic_dataset(n_rows=50, n_fraud=2, add_nan=True)
        verifier = DatasetVerifier(
            expected_rows=50,
            expected_cols=31,
            expected_fraud=2,
            expected_legit=48,
        )
        report = verifier.verify_dataframe(df)

        self.assertFalse(report.is_valid)
        self.assertGreater(report.missing_value_count, 0)

    def test_infinite_values_detected(self):
        """Tests that inf values are flagged as errors."""
        df = create_synthetic_dataset(n_rows=50, n_fraud=2, add_inf=True)
        verifier = DatasetVerifier(
            expected_rows=50,
            expected_cols=31,
            expected_fraud=2,
            expected_legit=48,
        )
        report = verifier.verify_dataframe(df)

        self.assertFalse(report.is_valid)
        self.assertGreater(report.inf_value_count, 0)

    def test_non_numeric_columns_detected(self):
        """Tests that non-numeric column data types are rejected."""
        df = create_synthetic_dataset(n_rows=50, n_fraud=2, non_numeric=True)
        verifier = DatasetVerifier(
            expected_rows=50,
            expected_cols=31,
            expected_fraud=2,
            expected_legit=48,
        )
        report = verifier.verify_dataframe(df)

        self.assertFalse(report.is_valid)
        self.assertFalse(report.all_numeric)

    def test_duplicates_reported_non_destructively(self):
        """Tests that duplicate rows are reported in warnings without modifying df."""
        df = create_synthetic_dataset(n_rows=50, n_fraud=2, duplicates=5)
        verifier = DatasetVerifier(
            expected_rows=55,
            expected_cols=31,
            expected_fraud=2,
            expected_legit=53,
        )
        report = verifier.verify_dataframe(df)

        self.assertEqual(report.duplicate_rows_count, 5)
        self.assertTrue(any("duplicate rows" in w for w in report.warnings))

    def test_class_mismatch_detected(self):
        """Tests that fraud/legit count discrepancies are caught."""
        df = create_synthetic_dataset(n_rows=100, n_fraud=5)
        verifier = DatasetVerifier(
            expected_rows=100,
            expected_cols=31,
            expected_fraud=10,  # Deliberate mismatch
            expected_legit=90,
        )
        report = verifier.verify_dataframe(df)

        self.assertFalse(report.is_valid)
        self.assertFalse(report.fraud_count_matches)


if __name__ == "__main__":
    unittest.main()
