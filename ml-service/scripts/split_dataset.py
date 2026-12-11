"""CLI Script: Generate Stratified 70/15/15 Dataset Splits.

Usage:
    python ml-service/scripts/split_dataset.py [--input path/to/creditcard.csv] [--output-dir data/processed]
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
from data.splitter import DatasetSplitter


def main():
    parser = argparse.ArgumentParser(
        description="Split raw credit card fraud dataset into stratified 70/15/15 partitions."
    )
    default_input = project_root / "data" / "raw" / "creditcard.csv"
    default_output = project_root / "data" / "processed"

    parser.add_argument(
        "--input",
        type=str,
        default=str(default_input),
        help=f"Path to input creditcard.csv (default: {default_input})",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(default_output),
        help=f"Directory to save train/val/test splits (default: {default_output})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic splitting (default: 42)",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)

    print(f"[*] Input Dataset: {input_path.resolve()}")
    print(f"[*] Output Directory: {output_dir.resolve()}")
    print(f"[*] Random Seed: {args.seed}")

    if not input_path.exists():
        print(f"\n[ERROR] Raw dataset not found at: {input_path.resolve()}")
        print("Please download 'creditcard.csv' and place it in the data/raw/ directory.")
        sys.exit(1)

    print("\n[*] Pre-split integrity verification...")
    verifier = DatasetVerifier()
    report = verifier.verify_file(input_path)
    if not report.is_valid:
        print("\n[ERROR] Raw dataset failed verification. Aborting split to prevent corrupted partitions.")
        print(report.summary())
        sys.exit(2)
    print("    [✓] Raw dataset integrity verified.")

    print("\n[*] Performing stratified 70/15/15 partitioning...")
    splitter = DatasetSplitter(
        random_seed=args.seed,
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
    )

    metadata = splitter.split_and_save(input_path, output_dir)
    print("\n" + metadata.summary())

    if not metadata.zero_overlap_verified:
        print("\n[CRITICAL ERROR] Partition overlap detected! Disjoint partitioning violated.")
        sys.exit(3)

    print(f"\n[SUCCESS] Partitions saved to: {output_dir.resolve()}")
    for name, path in metadata.output_files.items():
        print(f"  - {name}: {path}")
    print()


if __name__ == "__main__":
    main()
