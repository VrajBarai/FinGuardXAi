"""CLI Script: Verify Credit Card Fraud Dataset Integrity.

Usage:
    python ml-service/scripts/verify_dataset.py [--file path/to/creditcard.csv]
"""

import argparse
from pathlib import Path
import sys

# Ensure ml-service/src is on the import path
script_dir = Path(__file__).resolve().parent
project_root = script_dir.parents[1]
src_dir = project_root / "ml-service" / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from data.verifier import DatasetVerifier


def main():
    parser = argparse.ArgumentParser(
        description="Verify integrity of raw credit card fraud dataset."
    )
    default_path = project_root / "data" / "raw" / "creditcard.csv"
    parser.add_argument(
        "--file",
        type=str,
        default=str(default_path),
        help=f"Path to creditcard.csv (default: {default_path})",
    )
    args = parser.parse_args()

    target_path = Path(args.file)
    print(f"[*] Checking dataset at: {target_path.resolve()}")

    verifier = DatasetVerifier()
    report = verifier.verify_file(target_path)
    print("\n" + report.summary())

    if not report.file_exists:
        print("\n[ACTION REQUIRED] Dataset is missing!")
        print("Please download 'creditcard.csv' from Kaggle: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud")
        print(f"Place the file at: {target_path.resolve()}\n")
        sys.exit(1)

    if not report.is_valid:
        print("\n[ERROR] Dataset verification failed! Please resolve discrepancies listed above.\n")
        sys.exit(2)

    print("\n[SUCCESS] Dataset verification passed all checks!\n")
    sys.exit(0)


if __name__ == "__main__":
    main()
