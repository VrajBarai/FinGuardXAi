"""CLI Script: Preprocess Dataset Splits (Phase 2).

Fits RobustScaler on Amount and StandardScaler on Time strictly on train.csv.
Transforms train.csv, val.csv, and test.csv and outputs to data/processed/preprocessed/.
Saves fitted scalers and metadata to artifacts/preprocessing/.

Usage:
    python ml-service/scripts/preprocess_dataset.py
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

from data.preprocessor import DataPreprocessor


def main():
    parser = argparse.ArgumentParser(
        description="Preprocess credit card fraud dataset partitions with training-only fitted scalers."
    )
    default_train = project_root / "data" / "processed" / "train.csv"
    default_val = project_root / "data" / "processed" / "val.csv"
    default_test = project_root / "data" / "processed" / "test.csv"
    default_out = project_root / "data" / "processed" / "preprocessed"
    default_artifacts = project_root / "artifacts" / "preprocessing"
    default_split_meta = project_root / "data" / "processed" / "split_metadata.json"

    parser.add_argument(
        "--train-file",
        type=str,
        default=str(default_train),
        help=f"Path to input train.csv (default: {default_train})",
    )
    parser.add_argument(
        "--val-file",
        type=str,
        default=str(default_val),
        help=f"Path to input val.csv (default: {default_val})",
    )
    parser.add_argument(
        "--test-file",
        type=str,
        default=str(default_test),
        help=f"Path to input test.csv (default: {default_test})",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(default_out),
        help=f"Directory to save preprocessed partitions (default: {default_out})",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=str,
        default=str(default_artifacts),
        help=f"Directory to save scaler artifacts and metadata (default: {default_artifacts})",
    )
    parser.add_argument(
        "--split-metadata",
        type=str,
        default=str(default_split_meta),
        help=f"Path to split_metadata.json (default: {default_split_meta})",
    )

    args = parser.parse_args()

    train_path = Path(args.train_file)
    val_path = Path(args.val_file)
    test_path = Path(args.test_file)
    output_dir = Path(args.output_dir)
    artifacts_dir = Path(args.artifacts_dir)
    split_meta_path = Path(args.split_metadata)

    print(f"[*] Input Train:      {train_path.resolve()}")
    print(f"[*] Input Val:        {val_path.resolve()}")
    print(f"[*] Input Test:       {test_path.resolve()}")
    print(f"[*] Preprocessed Out: {output_dir.resolve()}")
    print(f"[*] Artifacts Out:    {artifacts_dir.resolve()}")

    # Check existence
    missing_inputs = []
    for p, label in [(train_path, "Train"), (val_path, "Validation"), (test_path, "Test")]:
        if not p.exists():
            missing_inputs.append(f"{label} ({p.resolve()})")

    if missing_inputs:
        print("\n[ERROR] Missing required split files:")
        for m in missing_inputs:
            print(f"  - {m}")
        print("Please run 'python ml-service/scripts/split_dataset.py' to generate partitions first.")
        sys.exit(1)

    print("\n[*] Initializing DataPreprocessor and fitting strictly on train.csv...")
    preprocessor = DataPreprocessor()

    try:
        metadata = preprocessor.preprocess_and_save(
            train_path=train_path,
            val_path=val_path,
            test_path=test_path,
            output_dir=output_dir,
            artifacts_dir=artifacts_dir,
            split_metadata_path=split_meta_path if split_meta_path.exists() else None,
        )
    except Exception as e:
        print(f"\n[CRITICAL ERROR] Preprocessing pipeline failed: {str(e)}")
        sys.exit(2)

    print("\n" + metadata.summary())

    print("[SUCCESS] Preprocessing completed successfully.")
    print("Preprocessed Partitions:")
    for split_name, path in metadata.output_paths.items():
        print(f"  - {split_name}: {path}")
    print("Artifacts:")
    for art_name, path in metadata.artifact_paths.items():
        print(f"  - {art_name}: {path}")
    print()


if __name__ == "__main__":
    main()
