"""Reproducible Stratified Dataset Splitter for FinGuard-XAI.

Performs leakage-safe 70/15/15 partitioning on the credit card fraud dataset.
Guarantees stratification and verifies zero overlap across partitions.
"""

from dataclasses import dataclass, asdict
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Dict, Tuple, Any
import pandas as pd
from sklearn.model_selection import train_test_split


DEFAULT_RANDOM_SEED = 42
DEFAULT_TRAIN_RATIO = 0.70
DEFAULT_VAL_RATIO = 0.15
DEFAULT_TEST_RATIO = 0.15


@dataclass
class PartitionSummary:
    """Summary metrics for an individual dataset partition."""
    row_count: int
    col_count: int
    fraud_count: int
    legit_count: int
    fraud_ratio: float
    legit_ratio: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SplitMetadata:
    """Metadata capturing full details of the stratified split."""
    timestamp: str
    random_seed: int
    train_ratio: float
    val_ratio: float
    test_ratio: float
    total_rows: int
    total_columns: int
    total_fraud: int
    total_legit: int
    train: PartitionSummary
    val: PartitionSummary
    test: PartitionSummary
    zero_overlap_verified: bool
    overlap_count: int
    output_files: Dict[str, str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "random_seed": self.random_seed,
            "train_ratio": self.train_ratio,
            "val_ratio": self.val_ratio,
            "test_ratio": self.test_ratio,
            "total_rows": self.total_rows,
            "total_columns": self.total_columns,
            "total_fraud": self.total_fraud,
            "total_legit": self.total_legit,
            "train": self.train.to_dict(),
            "val": self.val.to_dict(),
            "test": self.test.to_dict(),
            "zero_overlap_verified": self.zero_overlap_verified,
            "overlap_count": self.overlap_count,
            "output_files": self.output_files,
        }

    def summary(self) -> str:
        lines = [
            "=" * 60,
            "FinGuard-XAI Stratified Partitioning Summary",
            "=" * 60,
            f"Timestamp (UTC): {self.timestamp}",
            f"Random Seed:     {self.random_seed}",
            f"Ratios:          Train={self.train_ratio*100:.1f}%, Val={self.val_ratio*100:.1f}%, Test={self.test_ratio*100:.1f}%",
            f"Total Instances: {self.total_rows:,} ({self.total_fraud} frauds, {self.total_legit:,} legitimate)",
            f"Zero Overlap:    {self.zero_overlap_verified} (Overlap Count: {self.overlap_count})",
            "-" * 60,
            f"Train Set: {self.train.row_count:,} rows | Frauds: {self.train.fraud_count} ({self.train.fraud_ratio*100:.4f}%)",
            f"Val Set:   {self.val.row_count:,} rows | Frauds: {self.val.fraud_count} ({self.val.fraud_ratio*100:.4f}%)",
            f"Test Set:  {self.test.row_count:,} rows | Frauds: {self.test.fraud_count} ({self.test.fraud_ratio*100:.4f}%)",
            "=" * 60,
        ]
        return "\n".join(lines)


class DatasetSplitter:
    """Performs reproducible, stratified train/val/test splits."""

    def __init__(
        self,
        random_seed: int = DEFAULT_RANDOM_SEED,
        train_ratio: float = DEFAULT_TRAIN_RATIO,
        val_ratio: float = DEFAULT_VAL_RATIO,
        test_ratio: float = DEFAULT_TEST_RATIO,
        target_column: str = "Class",
    ):
        if not abs((train_ratio + val_ratio + test_ratio) - 1.0) < 1e-6:
            raise ValueError(
                f"Ratios must sum to 1.0 (got {train_ratio} + {val_ratio} + {test_ratio} = {train_ratio + val_ratio + test_ratio})"
            )
        self.random_seed = random_seed
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.target_column = target_column

    def split_dataframe(
        self, df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, SplitMetadata]:
        """Splits an in-memory DataFrame into stratified Train, Val, and Test subsets."""
        if self.target_column not in df.columns:
            raise ValueError(f"Target column '{self.target_column}' not found in DataFrame.")

        total_rows, total_cols = df.shape
        val_and_test_ratio = self.val_ratio + self.test_ratio

        # Step 1: Split into Train and temporary (Val + Test)
        train_df, val_test_df = train_test_split(
            df,
            test_size=val_and_test_ratio,
            random_state=self.random_seed,
            stratify=df[self.target_column],
        )

        # Step 2: Split (Val + Test) into Val and Test evenly (since 0.15 / 0.30 = 0.50)
        relative_test_ratio = self.test_ratio / val_and_test_ratio
        val_df, test_df = train_test_split(
            val_test_df,
            test_size=relative_test_ratio,
            random_state=self.random_seed,
            stratify=val_test_df[self.target_column],
        )

        # Verification of Zero Overlap (indices must be strictly disjoint)
        train_idx = set(train_df.index)
        val_idx = set(val_df.index)
        test_idx = set(test_df.index)

        overlap = len(train_idx & val_idx) + len(train_idx & test_idx) + len(val_idx & test_idx)
        zero_overlap = overlap == 0

        # Construct partition summaries
        def make_summary(part: pd.DataFrame) -> PartitionSummary:
            counts = part[self.target_column].value_counts().to_dict()
            legit = counts.get(0, 0)
            fraud = counts.get(1, 0)
            rows = len(part)
            return PartitionSummary(
                row_count=rows,
                col_count=part.shape[1],
                fraud_count=fraud,
                legit_count=legit,
                fraud_ratio=fraud / rows if rows > 0 else 0.0,
                legit_ratio=legit / rows if rows > 0 else 0.0,
            )

        train_summary = make_summary(train_df)
        val_summary = make_summary(val_df)
        test_summary = make_summary(test_df)

        total_counts = df[self.target_column].value_counts().to_dict()
        metadata = SplitMetadata(
            timestamp=datetime.now(timezone.utc).isoformat(),
            random_seed=self.random_seed,
            train_ratio=self.train_ratio,
            val_ratio=self.val_ratio,
            test_ratio=self.test_ratio,
            total_rows=total_rows,
            total_columns=total_cols,
            total_fraud=total_counts.get(1, 0),
            total_legit=total_counts.get(0, 0),
            train=train_summary,
            val=val_summary,
            test=test_summary,
            zero_overlap_verified=zero_overlap,
            overlap_count=overlap,
            output_files={},
        )

        return train_df, val_df, test_df, metadata

    def split_and_save(
        self,
        raw_csv_path: str | Path,
        output_dir: str | Path,
    ) -> SplitMetadata:
        """Loads raw dataset, splits reproducibly, and saves partitions to disk."""
        raw_path = Path(raw_csv_path)
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        if not raw_path.exists():
            raise FileNotFoundError(f"Source dataset not found at: {raw_path.resolve()}")

        df = pd.read_csv(raw_path)
        train_df, val_df, test_df, metadata = self.split_dataframe(df)

        train_path = out_dir / "train.csv"
        val_path = out_dir / "val.csv"
        test_path = out_dir / "test.csv"
        metadata_path = out_dir / "split_metadata.json"

        # Save partitions as CSV without modifying index/content
        train_df.to_csv(train_path, index=False)
        val_df.to_csv(val_path, index=False)
        test_df.to_csv(test_path, index=False)

        metadata.output_files = {
            "train": str(train_path),
            "val": str(val_path),
            "test": str(test_path),
            "metadata": str(metadata_path),
        }

        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata.to_dict(), f, indent=2)

        return metadata
