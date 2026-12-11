"""Unit tests for DatasetSplitter using synthetic imbalanced fixtures."""

import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from typing import Any, Dict
import numpy as np
import pandas as pd

# Add ml-service/src to sys.path
test_dir = Path(__file__).resolve().parent
src_dir = test_dir.parent / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from data.splitter import DatasetSplitter


def create_imbalanced_dataset(
    n_total: int = 1000,
    n_fraud: int = 20,
) -> pd.DataFrame:
    """Creates a synthetic imbalanced dataset for testing splits."""
    rng = np.random.default_rng(123)
    data: Dict[str, Any] = {"Time": np.arange(n_total, dtype=np.float64)}
    for i in range(1, 29):
        data[f"V{i}"] = rng.standard_normal(n_total)
    data["Amount"] = rng.uniform(5.0, 300.0, n_total)

    classes = np.zeros(n_total, dtype=np.int64)
    fraud_indices = rng.choice(n_total, size=n_fraud, replace=False)
    classes[fraud_indices] = 1
    data["Class"] = classes

    return pd.DataFrame(data)


class TestDatasetSplitter(unittest.TestCase):
    """Test suite for DatasetSplitter."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    def test_partition_ratios_and_counts(self):
        """Tests that partitions follow 70/15/15 ratio proportions."""
        df = create_imbalanced_dataset(n_total=1000, n_fraud=40)
        splitter = DatasetSplitter(
            random_seed=42,
            train_ratio=0.70,
            val_ratio=0.15,
            test_ratio=0.15,
        )

        train_df, val_df, test_df, metadata = splitter.split_dataframe(df)

        self.assertEqual(len(train_df), 700)
        self.assertEqual(len(val_df), 150)
        self.assertEqual(len(test_df), 150)
        self.assertEqual(len(train_df) + len(val_df) + len(test_df), 1000)

    def test_stratification_preservation(self):
        """Tests that minority fraud class is proportionally distributed."""
        df = create_imbalanced_dataset(n_total=1000, n_fraud=40)
        splitter = DatasetSplitter(random_seed=42)

        train_df, val_df, test_df, metadata = splitter.split_dataframe(df)

        # 40 frauds total: 70% of 40 = 28; 15% of 40 = 6; 15% of 40 = 6
        self.assertEqual(metadata.train.fraud_count, 28)
        self.assertEqual(metadata.val.fraud_count, 6)
        self.assertEqual(metadata.test.fraud_count, 6)
        self.assertEqual(
            metadata.train.fraud_count + metadata.val.fraud_count + metadata.test.fraud_count,
            40,
        )

    def test_zero_index_overlap(self):
        """Tests that train, val, and test sets are strictly mutually exclusive."""
        df = create_imbalanced_dataset(n_total=500, n_fraud=20)
        splitter = DatasetSplitter(random_seed=42)

        train_df, val_df, test_df, metadata = splitter.split_dataframe(df)

        self.assertTrue(metadata.zero_overlap_verified)
        self.assertEqual(metadata.overlap_count, 0)

        # Explicit intersection check
        set_train = set(train_df.index)
        set_val = set(val_df.index)
        set_test = set(test_df.index)

        self.assertEqual(len(set_train & set_val), 0)
        self.assertEqual(len(set_train & set_test), 0)
        self.assertEqual(len(set_val & set_test), 0)

    def test_reproducibility_with_seed(self):
        """Tests that splitting produces identical partitions given the same seed."""
        df = create_imbalanced_dataset(n_total=400, n_fraud=16)
        splitter_1 = DatasetSplitter(random_seed=42)
        splitter_2 = DatasetSplitter(random_seed=42)

        train_1, val_1, test_1, _ = splitter_1.split_dataframe(df)
        train_2, val_2, test_2, _ = splitter_2.split_dataframe(df)

        pd.testing.assert_frame_equal(train_1, train_2)
        pd.testing.assert_frame_equal(val_1, val_2)
        pd.testing.assert_frame_equal(test_1, test_2)

    def test_split_and_save_generates_files(self):
        """Tests end-to-end saving of partitions and metadata to disk."""
        df = create_imbalanced_dataset(n_total=300, n_fraud=12)
        raw_csv_path = Path(self.temp_dir) / "raw_synthetic.csv"
        df.to_csv(raw_csv_path, index=False)

        out_dir = Path(self.temp_dir) / "processed"
        splitter = DatasetSplitter(random_seed=99)
        metadata = splitter.split_and_save(raw_csv_path, out_dir)

        # Check saved files
        self.assertTrue((out_dir / "train.csv").exists())
        self.assertTrue((out_dir / "val.csv").exists())
        self.assertTrue((out_dir / "test.csv").exists())
        self.assertTrue((out_dir / "split_metadata.json").exists())

        # Check metadata json loadability
        with open(out_dir / "split_metadata.json", "r", encoding="utf-8") as f:
            data = json.load(f)
        self.assertEqual(data["random_seed"], 99)
        self.assertEqual(data["total_rows"], 300)
        self.assertTrue(data["zero_overlap_verified"])


if __name__ == "__main__":
    unittest.main()
