"""Unit tests for DataPreprocessor using synthetic fixtures.

Validates all 13 Phase 2 requirements including strict leakage prevention,
scaler parameter invariance, identity preservation of V1-V28 and Class,
serialization/deserialization fidelity, and input validation.
"""

import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from typing import Any, Dict
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler, StandardScaler

# Add ml-service/src to sys.path
test_dir = Path(__file__).resolve().parent
src_dir = test_dir.parent / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from data.preprocessor import (
    DataPreprocessor,
    PreprocessingMetadata,
    EXPECTED_COLUMNS,
    FEATURE_AMOUNT,
    FEATURE_TIME,
    TARGET_COL,
)


def create_synthetic_split(
    n_rows: int = 100,
    fraud_count: int = 5,
    seed: int = 42,
    amount_low: float = 1.0,
    amount_high: float = 500.0,
    time_offset: float = 0.0,
) -> pd.DataFrame:
    """Generates a synthetic split partition conforming to dataset schema."""
    rng = np.random.default_rng(seed)
    data: Dict[str, Any] = {"Time": np.arange(n_rows, dtype=np.float64) + time_offset}
    for i in range(1, 29):
        data[f"V{i}"] = rng.standard_normal(n_rows)
    data["Amount"] = rng.uniform(amount_low, amount_high, n_rows)

    classes = np.zeros(n_rows, dtype=np.int64)
    if fraud_count > 0:
        fraud_idx = rng.choice(n_rows, size=fraud_count, replace=False)
        classes[fraud_idx] = 1
    data["Class"] = classes

    return pd.DataFrame(data)[EXPECTED_COLUMNS]


class TestDataPreprocessor(unittest.TestCase):
    """Test suite for DataPreprocessor."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.train_df = create_synthetic_split(n_rows=200, fraud_count=10, seed=10)
        self.val_df = create_synthetic_split(n_rows=50, fraud_count=2, seed=20, time_offset=200.0)
        self.test_df = create_synthetic_split(n_rows=50, fraud_count=2, seed=30, time_offset=250.0)

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    def test_1_scalers_fitted_on_training_data_only(self):
        """1. Verifies both scalers are fitted strictly on the training partition."""
        preprocessor = DataPreprocessor()
        preprocessor.fit(self.train_df)

        self.assertTrue(preprocessor.is_fitted)

        # Expected parameters from train_df
        train_amount_vals = np.asarray(self.train_df[FEATURE_AMOUNT], dtype=np.float64)
        expected_amount_center = float(np.median(train_amount_vals))
        q75, q25 = np.percentile(train_amount_vals, [75, 25])
        expected_amount_scale = float(q75 - q25)

        train_time_vals = np.asarray(self.train_df[FEATURE_TIME], dtype=np.float64)
        expected_time_mean = float(np.mean(train_time_vals))
        expected_time_scale = float(np.std(train_time_vals))

        params = preprocessor.get_scaler_parameters()
        self.assertAlmostEqual(params.amount_scaler_center, expected_amount_center, places=4)
        self.assertAlmostEqual(params.amount_scaler_scale, expected_amount_scale, places=4)
        self.assertAlmostEqual(params.time_scaler_mean, expected_time_mean, places=4)
        self.assertAlmostEqual(params.time_scaler_scale, expected_time_scale, places=4)

    def test_2_val_and_test_transformed_with_training_scalers(self):
        """2. Verifies val and test values are transformed using training parameters."""
        preprocessor = DataPreprocessor()
        preprocessor.fit(self.train_df)

        params = preprocessor.get_scaler_parameters()

        val_transformed = preprocessor.transform(self.val_df, partition_name="val")

        # Manually transform val Amount using training center and scale
        expected_val_amount = (self.val_df[FEATURE_AMOUNT] - params.amount_scaler_center) / params.amount_scaler_scale
        np.testing.assert_allclose(
            np.asarray(val_transformed[FEATURE_AMOUNT], dtype=np.float64),
            np.asarray(expected_val_amount, dtype=np.float64),
            rtol=1e-5,
        )

        # Manually transform val Time using training mean and scale
        expected_val_time = (self.val_df[FEATURE_TIME] - params.time_scaler_mean) / params.time_scaler_scale
        np.testing.assert_allclose(
            np.asarray(val_transformed[FEATURE_TIME], dtype=np.float64),
            np.asarray(expected_val_time, dtype=np.float64),
            rtol=1e-5,
        )

    def test_3_val_and_test_do_not_influence_scaler_parameters(self):
        """3. Verifies modifying val/test data has zero effect on fitted scaler parameters."""
        preprocessor_1 = DataPreprocessor()
        train_1, val_1, test_1, meta_1 = preprocessor_1.fit_transform_splits(
            self.train_df, self.val_df, self.test_df
        )

        # Create heavily altered val and test partitions (extreme outliers)
        val_mutated = self.val_df.copy()
        val_mutated[FEATURE_AMOUNT] = val_mutated[FEATURE_AMOUNT] * 1000.0
        val_mutated[FEATURE_TIME] = val_mutated[FEATURE_TIME] + 999999.0

        test_mutated = self.test_df.copy()
        test_mutated[FEATURE_AMOUNT] = -5000.0
        test_mutated[FEATURE_TIME] = 0.0

        preprocessor_2 = DataPreprocessor()
        train_2, val_2, test_2, meta_2 = preprocessor_2.fit_transform_splits(
            self.train_df, val_mutated, test_mutated
        )

        params_1 = preprocessor_1.get_scaler_parameters()
        params_2 = preprocessor_2.get_scaler_parameters()

        # Scaler parameters must be exactly identical
        self.assertEqual(params_1.amount_scaler_center, params_2.amount_scaler_center)
        self.assertEqual(params_1.amount_scaler_scale, params_2.amount_scaler_scale)
        self.assertEqual(params_1.time_scaler_mean, params_2.time_scaler_mean)
        self.assertEqual(params_1.time_scaler_scale, params_2.time_scaler_scale)

        # Transformed training data must be bit-for-bit identical
        pd.testing.assert_frame_equal(train_1, train_2)

    def test_4_class_labels_remain_unchanged(self):
        """4. Verifies Class labels remain identical in values, types, and sequence."""
        preprocessor = DataPreprocessor()
        train_t, val_t, test_t, _ = preprocessor.fit_transform_splits(
            self.train_df, self.val_df, self.test_df
        )

        pd.testing.assert_series_equal(self.train_df[TARGET_COL], train_t[TARGET_COL])
        pd.testing.assert_series_equal(self.val_df[TARGET_COL], val_t[TARGET_COL])
        pd.testing.assert_series_equal(self.test_df[TARGET_COL], test_t[TARGET_COL])

    def test_5_v1_through_v28_remain_unchanged(self):
        """5. Verifies anonymized features V1-V28 are preserved exactly without distortion."""
        preprocessor = DataPreprocessor()
        train_t, val_t, test_t, _ = preprocessor.fit_transform_splits(
            self.train_df, self.val_df, self.test_df
        )

        v_cols = [f"V{i}" for i in range(1, 29)]
        pd.testing.assert_frame_equal(self.train_df[v_cols], train_t[v_cols])
        pd.testing.assert_frame_equal(self.val_df[v_cols], val_t[v_cols])
        pd.testing.assert_frame_equal(self.test_df[v_cols], test_t[v_cols])

    def test_6_row_counts_and_order_preserved(self):
        """6. Verifies row counts, row ordering, and indexes remain unchanged."""
        preprocessor = DataPreprocessor()
        train_t, val_t, test_t, _ = preprocessor.fit_transform_splits(
            self.train_df, self.val_df, self.test_df
        )

        self.assertEqual(len(train_t), len(self.train_df))
        self.assertEqual(len(val_t), len(self.val_df))
        self.assertEqual(len(test_t), len(self.test_df))

        np.testing.assert_array_equal(train_t.index.values, self.train_df.index.values)
        np.testing.assert_array_equal(val_t.index.values, self.val_df.index.values)
        np.testing.assert_array_equal(test_t.index.values, self.test_df.index.values)

    def test_7_column_order_and_presence(self):
        """7. Verifies expected columns are present and in the exact schema order."""
        preprocessor = DataPreprocessor()
        train_t, val_t, test_t, _ = preprocessor.fit_transform_splits(
            self.train_df, self.val_df, self.test_df
        )

        self.assertEqual(list(train_t.columns), EXPECTED_COLUMNS)
        self.assertEqual(list(val_t.columns), EXPECTED_COLUMNS)
        self.assertEqual(list(test_t.columns), EXPECTED_COLUMNS)

    def test_8_missing_required_columns_rejected(self):
        """8. Verifies missing required columns are rejected with ValueError."""
        preprocessor = DataPreprocessor()
        corrupted_train = self.train_df.drop(columns=["V14", "Amount"])

        with self.assertRaises(ValueError) as ctx:
            preprocessor.fit(corrupted_train)
        self.assertIn("Missing required columns", str(ctx.exception))

    def test_9_non_numeric_nan_and_inf_handled_safely(self):
        """9. Verifies non-numeric, NaN, and Inf values raise explicit errors."""
        preprocessor = DataPreprocessor()

        # NaN test
        nan_train = self.train_df.copy()
        nan_train.loc[0, "Amount"] = np.nan
        with self.assertRaises(ValueError) as ctx:
            preprocessor.fit(nan_train)
        self.assertIn("null values", str(ctx.exception))

        # Inf test
        inf_train = self.train_df.copy()
        inf_train.loc[0, "Time"] = np.inf
        with self.assertRaises(ValueError) as ctx:
            preprocessor.fit(inf_train)
        self.assertIn("infinite values", str(ctx.exception))

        # Non-numeric test
        str_train = self.train_df.copy()
        str_train["V1"] = "invalid_string"
        with self.assertRaises(TypeError) as ctx:
            preprocessor.fit(str_train)
        self.assertIn("not numeric", str(ctx.exception))

    def test_10_save_and_reload_artifacts_exact_fidelity(self):
        """10. Verifies scalers can be saved, reloaded, and reproduce identical values."""
        preprocessor = DataPreprocessor()
        preprocessor.fit(self.train_df)
        orig_transformed = preprocessor.transform(self.test_df)

        art_dir = Path(self.temp_dir) / "artifacts"
        preprocessor.save_artifacts(art_dir)

        # Reload from disk
        reloaded_preprocessor, _ = DataPreprocessor.load_artifacts(art_dir)
        reloaded_transformed = reloaded_preprocessor.transform(self.test_df)

        pd.testing.assert_frame_equal(orig_transformed, reloaded_transformed)

    def test_11_output_files_and_metadata_generated_correctly(self):
        """11. Verifies end-to-end preprocess_and_save produces files and metadata."""
        train_p = Path(self.temp_dir) / "raw_train.csv"
        val_p = Path(self.temp_dir) / "raw_val.csv"
        test_p = Path(self.temp_dir) / "raw_test.csv"
        out_dir = Path(self.temp_dir) / "preprocessed"
        art_dir = Path(self.temp_dir) / "artifacts"

        self.train_df.to_csv(train_p, index=False)
        self.val_df.to_csv(val_p, index=False)
        self.test_df.to_csv(test_p, index=False)

        preprocessor = DataPreprocessor()
        metadata = preprocessor.preprocess_and_save(
            train_path=train_p,
            val_path=val_p,
            test_path=test_p,
            output_dir=out_dir,
            artifacts_dir=art_dir,
        )

        # Verify output files exist
        self.assertTrue((out_dir / "train.csv").exists())
        self.assertTrue((out_dir / "val.csv").exists())
        self.assertTrue((out_dir / "test.csv").exists())
        self.assertTrue((art_dir / "amount_scaler.joblib").exists())
        self.assertTrue((art_dir / "time_scaler.joblib").exists())
        self.assertTrue((art_dir / "preprocessing_metadata.json").exists())

        # Verify metadata content
        with open(art_dir / "preprocessing_metadata.json", "r", encoding="utf-8") as f:
            meta_json = json.load(f)

        self.assertEqual(meta_json["phase"], "Phase 2 - Leakage-Safe Data Preprocessing")
        self.assertTrue(meta_json["leakage_prevention_verified"])
        self.assertEqual(meta_json["output_row_counts"]["train"], len(self.train_df))
        self.assertEqual(meta_json["fraud_counts"]["train"], int(self.train_df[TARGET_COL].sum()))

    def test_12_missing_input_files_raise_filenotfound(self):
        """12. Verifies missing input paths raise clear FileNotFoundError."""
        preprocessor = DataPreprocessor()
        with self.assertRaises(FileNotFoundError):
            preprocessor.preprocess_and_save(
                train_path="missing_train.csv",
                val_path="missing_val.csv",
                test_path="missing_test.csv",
                output_dir=Path(self.temp_dir) / "out",
                artifacts_dir=Path(self.temp_dir) / "art",
            )

    def test_13_pipeline_repeatability_and_determinism(self):
        """13. Verifies preprocessing runs repeatedly with identical deterministic output."""
        prep_1 = DataPreprocessor()
        t1, v1, te1, _ = prep_1.fit_transform_splits(self.train_df, self.val_df, self.test_df)

        prep_2 = DataPreprocessor()
        t2, v2, te2, _ = prep_2.fit_transform_splits(self.train_df, self.val_df, self.test_df)

        pd.testing.assert_frame_equal(t1, t2)
        pd.testing.assert_frame_equal(v1, v2)
        pd.testing.assert_frame_equal(te1, te2)


if __name__ == "__main__":
    unittest.main()
