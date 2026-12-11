"""Dataset Verifier for FinGuard-XAI.

Performs non-destructive integrity checks against the European Cardholders
Credit Card Fraud Detection dataset (ULB benchmark).
"""

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Any
import numpy as np
import pandas as pd


EXPECTED_ROW_COUNT = 284_807
EXPECTED_COL_COUNT = 31
EXPECTED_FRAUD_COUNT = 492
EXPECTED_LEGIT_COUNT = 284_315
EXPECTED_COLUMNS = (
    ["Time"]
    + [f"V{i}" for i in range(1, 29)]
    + ["Amount", "Class"]
)


@dataclass
class VerificationReport:
    """Structured report holding dataset integrity findings."""
    is_valid: bool
    file_exists: bool
    file_path: str
    row_count: int
    col_count: int
    expected_rows: int
    expected_cols: int
    rows_match: bool
    cols_match: bool
    columns_match: bool
    missing_columns: List[str]
    unexpected_columns: List[str]
    missing_value_count: int
    inf_value_count: int
    duplicate_rows_count: int
    class_distribution: Dict[str, int]
    class_ratios: Dict[str, float]
    fraud_count_matches: bool
    legit_count_matches: bool
    data_types: Dict[str, str]
    all_numeric: bool
    errors: List[str]
    warnings: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def summary(self) -> str:
        status = "PASSED (VALID)" if self.is_valid else "FAILED (INVALID)"
        lines = [
            "=" * 60,
            f"FinGuard-XAI Dataset Verification Report: {status}",
            "=" * 60,
            f"Target File: {self.file_path}",
            f"File Exists: {self.file_exists}",
            f"Dimensions: {self.row_count:,} rows x {self.col_count} columns",
            f"Expected:   {self.expected_rows:,} rows x {self.expected_cols} columns",
            f"Rows Match: {self.rows_match} | Columns Match: {self.cols_match}",
            f"Schema Match: {self.columns_match}",
        ]

        if self.missing_columns:
            lines.append(f"  Missing Columns: {self.missing_columns}")
        if self.unexpected_columns:
            lines.append(f"  Unexpected Columns: {self.unexpected_columns}")

        lines.extend([
            f"Missing Values: {self.missing_value_count:,}",
            f"Infinite Values: {self.inf_value_count:,}",
            f"Duplicate Rows: {self.duplicate_rows_count:,}",
            f"All Features Numeric: {self.all_numeric}",
            "-" * 60,
            "Class Distribution:",
        ])

        for cls_name, count in self.class_distribution.items():
            pct = self.class_ratios.get(cls_name, 0.0) * 100
            lines.append(f"  {cls_name}: {count:,} ({pct:.4f}%)")

        lines.extend([
            f"Fraud Count Matches Expected ({EXPECTED_FRAUD_COUNT}): {self.fraud_count_matches}",
            f"Legit Count Matches Expected ({EXPECTED_LEGIT_COUNT:,}): {self.legit_count_matches}",
            "-" * 60,
        ])

        if self.errors:
            lines.append("Discrepancies / Errors:")
            for err in self.errors:
                lines.append(f"  [ERROR] {err}")
        if self.warnings:
            lines.append("Warnings (Non-blocking):")
            for warn in self.warnings:
                lines.append(f"  [WARN] {warn}")

        lines.append("=" * 60)
        return "\n".join(lines)


class DatasetVerifier:
    """Performs read-only validation of raw dataset files or DataFrames."""

    def __init__(
        self,
        expected_rows: int = EXPECTED_ROW_COUNT,
        expected_cols: int = EXPECTED_COL_COUNT,
        expected_fraud: int = EXPECTED_FRAUD_COUNT,
        expected_legit: int = EXPECTED_LEGIT_COUNT,
        expected_columns: Optional[List[str]] = None,
    ):
        self.expected_rows = expected_rows
        self.expected_cols = expected_cols
        self.expected_fraud = expected_fraud
        self.expected_legit = expected_legit
        self.expected_columns = expected_columns or EXPECTED_COLUMNS

    def verify_file(self, file_path: str | Path) -> VerificationReport:
        """Verifies a CSV file at the specified path without modifying it."""
        path = Path(file_path)
        if not path.exists():
            return VerificationReport(
                is_valid=False,
                file_exists=False,
                file_path=str(path),
                row_count=0,
                col_count=0,
                expected_rows=self.expected_rows,
                expected_cols=self.expected_cols,
                rows_match=False,
                cols_match=False,
                columns_match=False,
                missing_columns=list(self.expected_columns),
                unexpected_columns=[],
                missing_value_count=0,
                inf_value_count=0,
                duplicate_rows_count=0,
                class_distribution={},
                class_ratios={},
                fraud_count_matches=False,
                legit_count_matches=False,
                data_types={},
                all_numeric=False,
                errors=[f"Dataset file not found at: {path.resolve()}"],
                warnings=[],
            )

        try:
            df = pd.read_csv(path)
            return self.verify_dataframe(df, file_path=str(path))
        except Exception as e:
            return VerificationReport(
                is_valid=False,
                file_exists=True,
                file_path=str(path),
                row_count=0,
                col_count=0,
                expected_rows=self.expected_rows,
                expected_cols=self.expected_cols,
                rows_match=False,
                cols_match=False,
                columns_match=False,
                missing_columns=[],
                unexpected_columns=[],
                missing_value_count=0,
                inf_value_count=0,
                duplicate_rows_count=0,
                class_distribution={},
                class_ratios={},
                fraud_count_matches=False,
                legit_count_matches=False,
                data_types={},
                all_numeric=False,
                errors=[f"Failed to read CSV: {str(e)}"],
                warnings=[],
            )

    def verify_dataframe(
        self, df: pd.DataFrame, file_path: str = "in_memory"
    ) -> VerificationReport:
        """Verifies an in-memory DataFrame against schema & distribution requirements."""
        errors: List[str] = []
        warnings: List[str] = []

        actual_rows, actual_cols = df.shape
        rows_match = actual_rows == self.expected_rows
        cols_match = actual_cols == self.expected_cols

        if not rows_match:
            errors.append(
                f"Row count mismatch: expected {self.expected_rows:,}, found {actual_rows:,}"
            )
        if not cols_match:
            errors.append(
                f"Column count mismatch: expected {self.expected_cols}, found {actual_cols}"
            )

        # Column Schema Verification
        actual_cols_set = set(df.columns)
        expected_cols_set = set(self.expected_columns)
        missing_cols = sorted(list(expected_cols_set - actual_cols_set))
        unexpected_cols = sorted(list(actual_cols_set - expected_cols_set))
        columns_match = (
            len(missing_cols) == 0
            and len(unexpected_cols) == 0
            and list(df.columns) == self.expected_columns
        )

        if missing_cols:
            errors.append(f"Missing required columns: {missing_cols}")
        if unexpected_cols:
            warnings.append(f"Unexpected extra columns: {unexpected_cols}")
        if (
            not missing_cols
            and not unexpected_cols
            and list(df.columns) != self.expected_columns
        ):
            warnings.append(
                "Columns exist but are not in the standard order."
            )

        # Missing & Infinite Values
        missing_count = int(df.isna().sum().sum())
        if missing_count > 0:
            errors.append(f"Found {missing_count:,} missing (NaN/null) values in dataset.")

        # Numeric and Inf Check
        all_numeric = True
        inf_count = 0
        data_types: Dict[str, str] = {str(col): str(dtype) for col, dtype in df.dtypes.items()}

        for col in df.columns:
            if not pd.api.types.is_numeric_dtype(df[col]):
                all_numeric = False
                errors.append(f"Column '{col}' is not numeric (type: {df[col].dtype})")
            else:
                inf_count += int(np.isinf(df[col]).sum())

        if inf_count > 0:
            errors.append(f"Found {inf_count:,} infinite values in numeric columns.")

        # Duplicate Rows Check (Non-destructive, report only)
        duplicate_count = int(df.duplicated().sum())
        if duplicate_count > 0:
            warnings.append(
                f"Dataset contains {duplicate_count:,} duplicate rows ({duplicate_count / actual_rows * 100:.2f}%). "
                "These are reported non-destructively per specification."
            )

        # Class Distribution Check
        class_dist: Dict[str, int] = {}
        class_ratios: Dict[str, float] = {}
        fraud_matches = False
        legit_matches = False

        if "Class" in df.columns:
            val_counts = df["Class"].value_counts().to_dict()
            legit_count = val_counts.get(0, 0)
            fraud_count = val_counts.get(1, 0)

            class_dist = {"Class 0 (Legitimate)": legit_count, "Class 1 (Fraud)": fraud_count}
            if actual_rows > 0:
                class_ratios = {
                    "Class 0 (Legitimate)": legit_count / actual_rows,
                    "Class 1 (Fraud)": fraud_count / actual_rows,
                }

            fraud_matches = fraud_count == self.expected_fraud
            legit_matches = legit_count == self.expected_legit

            if not fraud_matches:
                errors.append(
                    f"Fraud count mismatch: expected {self.expected_fraud}, found {fraud_count}"
                )
            if not legit_matches:
                errors.append(
                    f"Legitimate count mismatch: expected {self.expected_legit:,}, found {legit_count:,}"
                )
        else:
            errors.append("Target column 'Class' is missing from dataset.")

        is_valid = len(errors) == 0

        return VerificationReport(
            is_valid=is_valid,
            file_exists=True,
            file_path=file_path,
            row_count=actual_rows,
            col_count=actual_cols,
            expected_rows=self.expected_rows,
            expected_cols=self.expected_cols,
            rows_match=rows_match,
            cols_match=cols_match,
            columns_match=columns_match,
            missing_columns=missing_cols,
            unexpected_columns=unexpected_cols,
            missing_value_count=missing_count,
            inf_value_count=inf_count,
            duplicate_rows_count=duplicate_count,
            class_distribution=class_dist,
            class_ratios=class_ratios,
            fraud_count_matches=fraud_matches,
            legit_count_matches=legit_matches,
            data_types=data_types,
            all_numeric=all_numeric,
            errors=errors,
            warnings=warnings,
        )
