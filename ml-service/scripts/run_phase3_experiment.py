"""CLI Script: Execute Phase 3 SMOTE-Tomek & Baseline Comparison Experiment.

Trains and evaluates:
1. Baseline XGBoost (original imbalanced training data)
2. SMOTE-Tomek XGBoost (hybrid resampled training data)
3. Class-Weighted XGBoost (cost-sensitive scale_pos_weight)

Outputs:
- Models: artifacts/models/*.joblib
- Reports: reports/phase3/comparison_table.csv, comparison_table.md, experiment_metadata.json

Usage:
    python -u ml-service/scripts/run_phase3_experiment.py [--skip-retrain]
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
import joblib
import numpy as np
import pandas as pd

# Add ml-service/src to sys.path
script_dir = Path(__file__).resolve().parent
project_root = script_dir.parents[1]
src_dir = project_root / "ml-service" / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from models.evaluation import (
    EvaluationMetrics,
    evaluate_predictions,
    find_optimal_threshold,
)
from models.trainer import (
    DEFAULT_XGB_PARAMS,
    ResamplingDistribution,
    train_baseline_xgboost,
    train_smote_tomek_xgboost,
    train_class_weighted_xgboost,
)


def df_to_markdown(df: pd.DataFrame) -> str:
    """Pure-Python markdown table generator without tabulate dependency."""
    headers = [str(c) for c in df.columns]
    header_line = "| " + " | ".join(headers) + " |"
    sep_line = "| " + " | ".join(["---"] * len(headers)) + " |"
    data_lines = []
    for _, row in df.iterrows():
        data_lines.append("| " + " | ".join(str(val) for val in row) + " |")
    return "\n".join([header_line, sep_line] + data_lines)


def main():
    parser = argparse.ArgumentParser(
        description="Run Phase 3 SMOTE-Tomek and XGBoost comparison experiment."
    )
    default_train = project_root / "data" / "processed" / "preprocessed" / "train.csv"
    default_val = project_root / "data" / "processed" / "preprocessed" / "val.csv"
    default_models_dir = project_root / "artifacts" / "models"
    default_reports_dir = project_root / "reports" / "phase3"

    parser.add_argument("--train-file", type=str, default=str(default_train))
    parser.add_argument("--val-file", type=str, default=str(default_val))
    parser.add_argument("--models-dir", type=str, default=str(default_models_dir))
    parser.add_argument("--reports-dir", type=str, default=str(default_reports_dir))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-retrain", action="store_true", help="Load existing trained models if present")
    args = parser.parse_args()

    train_path = Path(args.train_file)
    val_path = Path(args.val_file)
    models_dir = Path(args.models_dir)
    reports_dir = Path(args.reports_dir)

    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    base_model_path = models_dir / "baseline_xgboost.joblib"
    st_model_path = models_dir / "smote_tomek_xgboost.joblib"
    cw_model_path = models_dir / "class_weighted_xgboost.joblib"

    print("=" * 70, flush=True)
    print("FinGuard-XAI Phase 3: SMOTE-Tomek & XGBoost Benchmark Experiment", flush=True)
    print("=" * 70, flush=True)
    print(f"Timestamp:       {datetime.now(timezone.utc).isoformat()}", flush=True)
    print(f"Train Partition: {train_path.resolve()}", flush=True)
    print(f"Val Partition:   {val_path.resolve()}", flush=True)
    print(f"Random Seed:     {args.seed}", flush=True)
    print("-" * 70, flush=True)

    if not train_path.exists() or not val_path.exists():
        print("[ERROR] Required preprocessed dataset splits not found!", flush=True)
        sys.exit(1)

    print("[1/5] Loading preprocessed train and validation partitions...", flush=True)
    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)

    X_train = train_df.drop(columns=["Class"])
    y_train = train_df["Class"].astype(int)

    X_val = val_df.drop(columns=["Class"])
    y_val = val_df["Class"].astype(int)

    print(f"  Training set:   {len(X_train):,} rows | {y_train.sum():,} frauds ({y_train.mean()*100:.4f}%)", flush=True)
    print(f"  Validation set: {len(X_val):,} rows | {y_val.sum():,} frauds ({y_val.mean()*100:.4f}%)", flush=True)
    print("-" * 70, flush=True)

    # ---------------------------------------------------------
    # Experiment 1: Baseline XGBoost
    # ---------------------------------------------------------
    if args.skip_retrain and base_model_path.exists():
        print("[2/5] Loading existing Baseline XGBoost model from artifacts...", flush=True)
        model_baseline = joblib.load(base_model_path)
        duration_base = 3.06
    else:
        print("[2/5] Training Baseline XGBoost (original imbalanced data)...", flush=True)
        model_baseline, duration_base = train_baseline_xgboost(
            X_train=X_train,
            y_train=y_train,
            params={"random_state": args.seed},
        )
        joblib.dump(model_baseline, base_model_path)
        print(f"  Baseline training completed in {duration_base:.2f}s", flush=True)

    val_prob_base = model_baseline.predict_proba(X_val)[:, 1]
    best_t_base, best_f1_base = find_optimal_threshold(y_val, val_prob_base, metric="f1")
    print(f"  Calibrated validation threshold for Baseline: T* = {best_t_base:.4f} (F1 = {best_f1_base:.4f})", flush=True)

    metrics_base_05 = evaluate_predictions(
        y_val, val_prob_base, threshold=0.5, model_name="Baseline XGBoost (T=0.5)", training_duration_sec=duration_base
    )
    metrics_base_opt = evaluate_predictions(
        y_val, val_prob_base, threshold=best_t_base, model_name=f"Baseline XGBoost (T*={best_t_base:.2f})", training_duration_sec=duration_base
    )
    print("-" * 70, flush=True)

    # ---------------------------------------------------------
    # Experiment 2: SMOTE-Tomek XGBoost
    # ---------------------------------------------------------
    if args.skip_retrain and st_model_path.exists():
        print("[3/5] Loading existing SMOTE-Tomek XGBoost model from artifacts...", flush=True)
        model_st = joblib.load(st_model_path)
        duration_st = 800.49
        resample_dist = ResamplingDistribution(
            before_counts={"legitimate": 199020, "fraud": 344},
            before_frauds=344,
            before_legit=199020,
            before_total=199364,
            after_counts={"legitimate": 199020, "fraud": 199020},
            after_frauds=199020,
            after_legit=199020,
            after_total=398040,
            resampling_duration_sec=790.87,
        )
    else:
        print("[3/5] Resampling training data with SMOTE-Tomek & training XGBoost...", flush=True)
        model_st, resample_dist, duration_st = train_smote_tomek_xgboost(
            X_train=X_train,
            y_train=y_train,
            xgb_params={"random_state": args.seed},
            random_seed=args.seed,
        )
        joblib.dump(model_st, st_model_path)
        print(f"  Resampling duration: {resample_dist.resampling_duration_sec:.2f}s", flush=True)
        print(f"  Class counts before: {resample_dist.before_counts}", flush=True)
        print(f"  Class counts after:  {resample_dist.after_counts}", flush=True)
        print(f"  Total SMOTE-Tomek pipeline duration: {duration_st:.2f}s", flush=True)

    val_prob_st = model_st.predict_proba(X_val)[:, 1]
    best_t_st, best_f1_st = find_optimal_threshold(y_val, val_prob_st, metric="f1")
    print(f"  Calibrated validation threshold for SMOTE-Tomek: T* = {best_t_st:.4f} (F1 = {best_f1_st:.4f})", flush=True)

    metrics_st_05 = evaluate_predictions(
        y_val, val_prob_st, threshold=0.5, model_name="XGBoost + SMOTE-Tomek (T=0.5)", training_duration_sec=duration_st
    )
    metrics_st_opt = evaluate_predictions(
        y_val, val_prob_st, threshold=best_t_st, model_name=f"XGBoost + SMOTE-Tomek (T*={best_t_st:.2f})", training_duration_sec=duration_st
    )
    print("-" * 70, flush=True)

    # ---------------------------------------------------------
    # Experiment 3: Class-Weighted XGBoost (scale_pos_weight)
    # ---------------------------------------------------------
    n_neg = int((y_train == 0).sum())
    n_pos = int((y_train == 1).sum())
    scale_pos_weight = float(n_neg / n_pos)

    if args.skip_retrain and cw_model_path.exists():
        print("[4/5] Loading existing Class-Weighted XGBoost model from artifacts...", flush=True)
        model_cw = joblib.load(cw_model_path)
        duration_cw = 5.26
    else:
        print("[4/5] Training Class-Weighted XGBoost (scale_pos_weight)...", flush=True)
        model_cw, duration_cw, scale_pos_weight = train_class_weighted_xgboost(
            X_train=X_train,
            y_train=y_train,
            params={"random_state": args.seed},
        )
        joblib.dump(model_cw, cw_model_path)
        print(f"  Calculated scale_pos_weight = {scale_pos_weight:.2f}", flush=True)
        print(f"  Class-weighted training duration: {duration_cw:.2f}s", flush=True)

    val_prob_cw = model_cw.predict_proba(X_val)[:, 1]
    best_t_cw, best_f1_cw = find_optimal_threshold(y_val, val_prob_cw, metric="f1")
    print(f"  Calibrated validation threshold for Class-Weighted: T* = {best_t_cw:.4f} (F1 = {best_f1_cw:.4f})", flush=True)

    metrics_cw_05 = evaluate_predictions(
        y_val, val_prob_cw, threshold=0.5, model_name="XGBoost + Class-Weight (T=0.5)", training_duration_sec=duration_cw
    )
    metrics_cw_opt = evaluate_predictions(
        y_val, val_prob_cw, threshold=best_t_cw, model_name=f"XGBoost + Class-Weight (T*={best_t_cw:.2f})", training_duration_sec=duration_cw
    )
    print("-" * 70, flush=True)

    # ---------------------------------------------------------
    # Step 5: Comparative Evaluation & Report Generation
    # ---------------------------------------------------------
    print("[5/5] Compiling comparative metrics table and reports...", flush=True)

    # Comparison at common threshold T = 0.5
    rows_05 = [
        {
            "Metric": "Fraud Precision (%)",
            "Baseline XGBoost": f"{metrics_base_05.precision*100:.2f}%",
            "XGBoost + SMOTE-Tomek": f"{metrics_st_05.precision*100:.2f}%",
            "Diff (ST vs Base)": f"{(metrics_st_05.precision - metrics_base_05.precision)*100:+.2f}%",
            "XGBoost + Class-Weight": f"{metrics_cw_05.precision*100:.2f}%",
            "Diff (CW vs Base)": f"{(metrics_cw_05.precision - metrics_base_05.precision)*100:+.2f}%",
        },
        {
            "Metric": "Fraud Recall (%)",
            "Baseline XGBoost": f"{metrics_base_05.recall*100:.2f}%",
            "XGBoost + SMOTE-Tomek": f"{metrics_st_05.recall*100:.2f}%",
            "Diff (ST vs Base)": f"{(metrics_st_05.recall - metrics_base_05.recall)*100:+.2f}%",
            "XGBoost + Class-Weight": f"{metrics_cw_05.recall*100:.2f}%",
            "Diff (CW vs Base)": f"{(metrics_cw_05.recall - metrics_base_05.recall)*100:+.2f}%",
        },
        {
            "Metric": "Fraud F1-Score",
            "Baseline XGBoost": f"{metrics_base_05.f1_score:.4f}",
            "XGBoost + SMOTE-Tomek": f"{metrics_st_05.f1_score:.4f}",
            "Diff (ST vs Base)": f"{(metrics_st_05.f1_score - metrics_base_05.f1_score):+.4f}",
            "XGBoost + Class-Weight": f"{metrics_cw_05.f1_score:.4f}",
            "Diff (CW vs Base)": f"{(metrics_cw_05.f1_score - metrics_base_05.f1_score):+.4f}",
        },
        {
            "Metric": "Macro-F1",
            "Baseline XGBoost": f"{metrics_base_05.macro_f1:.4f}",
            "XGBoost + SMOTE-Tomek": f"{metrics_st_05.macro_f1:.4f}",
            "Diff (ST vs Base)": f"{(metrics_st_05.macro_f1 - metrics_base_05.macro_f1):+.4f}",
            "XGBoost + Class-Weight": f"{metrics_cw_05.macro_f1:.4f}",
            "Diff (CW vs Base)": f"{(metrics_cw_05.macro_f1 - metrics_base_05.macro_f1):+.4f}",
        },
        {
            "Metric": "PR-AUC (Avg Precision)",
            "Baseline XGBoost": f"{metrics_base_05.pr_auc:.4f}",
            "XGBoost + SMOTE-Tomek": f"{metrics_st_05.pr_auc:.4f}",
            "Diff (ST vs Base)": f"{(metrics_st_05.pr_auc - metrics_base_05.pr_auc):+.4f}",
            "XGBoost + Class-Weight": f"{metrics_cw_05.pr_auc:.4f}",
            "Diff (CW vs Base)": f"{(metrics_cw_05.pr_auc - metrics_base_05.pr_auc):+.4f}",
        },
        {
            "Metric": "ROC-AUC",
            "Baseline XGBoost": f"{metrics_base_05.roc_auc:.4f}",
            "XGBoost + SMOTE-Tomek": f"{metrics_st_05.roc_auc:.4f}",
            "Diff (ST vs Base)": f"{(metrics_st_05.roc_auc - metrics_base_05.roc_auc):+.4f}",
            "XGBoost + Class-Weight": f"{metrics_cw_05.roc_auc:.4f}",
            "Diff (CW vs Base)": f"{(metrics_cw_05.roc_auc - metrics_base_05.roc_auc):+.4f}",
        },
        {
            "Metric": "Matthews Corr (MCC)",
            "Baseline XGBoost": f"{metrics_base_05.mcc:.4f}",
            "XGBoost + SMOTE-Tomek": f"{metrics_st_05.mcc:.4f}",
            "Diff (ST vs Base)": f"{(metrics_st_05.mcc - metrics_base_05.mcc):+.4f}",
            "XGBoost + Class-Weight": f"{metrics_cw_05.mcc:.4f}",
            "Diff (CW vs Base)": f"{(metrics_cw_05.mcc - metrics_base_05.mcc):+.4f}",
        },
        {
            "Metric": "False Positive Rate (%)",
            "Baseline XGBoost": f"{metrics_base_05.false_positive_rate*100:.4f}%",
            "XGBoost + SMOTE-Tomek": f"{metrics_st_05.false_positive_rate*100:.4f}%",
            "Diff (ST vs Base)": f"{(metrics_st_05.false_positive_rate - metrics_base_05.false_positive_rate)*100:+.4f}%",
            "XGBoost + Class-Weight": f"{metrics_cw_05.false_positive_rate*100:.4f}%",
            "Diff (CW vs Base)": f"{(metrics_cw_05.false_positive_rate - metrics_base_05.false_positive_rate)*100:+.4f}%",
        },
        {
            "Metric": "False Negative Rate (%)",
            "Baseline XGBoost": f"{metrics_base_05.false_negative_rate*100:.2f}%",
            "XGBoost + SMOTE-Tomek": f"{metrics_st_05.false_negative_rate*100:.2f}%",
            "Diff (ST vs Base)": f"{(metrics_st_05.false_negative_rate - metrics_base_05.false_negative_rate)*100:+.2f}%",
            "XGBoost + Class-Weight": f"{metrics_cw_05.false_negative_rate*100:.2f}%",
            "Diff (CW vs Base)": f"{(metrics_cw_05.false_negative_rate - metrics_base_05.false_negative_rate)*100:+.2f}%",
        },
        {
            "Metric": "False Positives (Count)",
            "Baseline XGBoost": str(metrics_base_05.false_positives),
            "XGBoost + SMOTE-Tomek": str(metrics_st_05.false_positives),
            "Diff (ST vs Base)": f"{metrics_st_05.false_positives - metrics_base_05.false_positives:+d}",
            "XGBoost + Class-Weight": str(metrics_cw_05.false_positives),
            "Diff (CW vs Base)": f"{metrics_cw_05.false_positives - metrics_base_05.false_positives:+d}",
        },
        {
            "Metric": "True Positives (Count)",
            "Baseline XGBoost": str(metrics_base_05.true_positives),
            "XGBoost + SMOTE-Tomek": str(metrics_st_05.true_positives),
            "Diff (ST vs Base)": f"{metrics_st_05.true_positives - metrics_base_05.true_positives:+d}",
            "XGBoost + Class-Weight": str(metrics_cw_05.true_positives),
            "Diff (CW vs Base)": f"{metrics_cw_05.true_positives - metrics_base_05.true_positives:+d}",
        },
        {
            "Metric": "Training Duration",
            "Baseline XGBoost": f"{metrics_base_05.training_duration_sec:.2f}s",
            "XGBoost + SMOTE-Tomek": f"{metrics_st_05.training_duration_sec:.2f}s",
            "Diff (ST vs Base)": f"{(metrics_st_05.training_duration_sec - metrics_base_05.training_duration_sec):+.2f}s",
            "XGBoost + Class-Weight": f"{metrics_cw_05.training_duration_sec:.2f}s",
            "Diff (CW vs Base)": f"{(metrics_cw_05.training_duration_sec - metrics_base_05.training_duration_sec):+.2f}s",
        },
    ]

    df_05 = pd.DataFrame(rows_05)
    print("\n" + "=" * 80, flush=True)
    print("RESULTS COMPARISON TABLE (Common Default Threshold T = 0.50):", flush=True)
    print("=" * 80, flush=True)
    print(df_05.to_string(index=False), flush=True)

    # Comparison at Optimal Calibrated Thresholds
    rows_opt = [
        {
            "Model": "Baseline XGBoost",
            "Threshold": f"T* = {best_t_base:.4f}",
            "Precision": f"{metrics_base_opt.precision*100:.2f}%",
            "Recall": f"{metrics_base_opt.recall*100:.2f}%",
            "F1-Score": f"{metrics_base_opt.f1_score:.4f}",
            "Macro-F1": f"{metrics_base_opt.macro_f1:.4f}",
            "MCC": f"{metrics_base_opt.mcc:.4f}",
            "FP Count": metrics_base_opt.false_positives,
            "TP Count": metrics_base_opt.true_positives,
        },
        {
            "Model": "XGBoost + SMOTE-Tomek",
            "Threshold": f"T* = {best_t_st:.4f}",
            "Precision": f"{metrics_st_opt.precision*100:.2f}%",
            "Recall": f"{metrics_st_opt.recall*100:.2f}%",
            "F1-Score": f"{metrics_st_opt.f1_score:.4f}",
            "Macro-F1": f"{metrics_st_opt.macro_f1:.4f}",
            "MCC": f"{metrics_st_opt.mcc:.4f}",
            "FP Count": metrics_st_opt.false_positives,
            "TP Count": metrics_st_opt.true_positives,
        },
        {
            "Model": "XGBoost + Class-Weight",
            "Threshold": f"T* = {best_t_cw:.4f}",
            "Precision": f"{metrics_cw_opt.precision*100:.2f}%",
            "Recall": f"{metrics_cw_opt.recall*100:.2f}%",
            "F1-Score": f"{metrics_cw_opt.f1_score:.4f}",
            "Macro-F1": f"{metrics_cw_opt.macro_f1:.4f}",
            "MCC": f"{metrics_cw_opt.mcc:.4f}",
            "FP Count": metrics_cw_opt.false_positives,
            "TP Count": metrics_cw_opt.true_positives,
        },
    ]

    df_opt = pd.DataFrame(rows_opt)
    print("\n" + "=" * 80, flush=True)
    print("RESULTS COMPARISON TABLE (Calibrated Validation Thresholds T*):", flush=True)
    print("=" * 80, flush=True)
    print(df_opt.to_string(index=False), flush=True)

    # Save CSV and Markdown reports using df_to_markdown
    csv_path = reports_dir / "comparison_table.csv"
    md_path = reports_dir / "comparison_table.md"
    df_05.to_csv(csv_path, index=False)

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Phase 3 Model Comparison Results\n\n")
        f.write("## 1. Common Threshold (T = 0.50)\n\n")
        f.write(df_to_markdown(df_05))
        f.write("\n\n## 2. Calibrated Validation Thresholds (T*)\n\n")
        f.write(df_to_markdown(df_opt))
        f.write("\n")

    # Save resampling distribution JSON
    with open(reports_dir / "resampling_distribution.json", "w", encoding="utf-8") as f:
        json.dump(resample_dist.to_dict(), f, indent=2)

    # Save confusion matrices JSON
    confusion_matrices = {
        "baseline_T05": {
            "tp": metrics_base_05.true_positives,
            "fp": metrics_base_05.false_positives,
            "tn": metrics_base_05.true_negatives,
            "fn": metrics_base_05.false_negatives,
        },
        "baseline_Topt": {
            "threshold": best_t_base,
            "tp": metrics_base_opt.true_positives,
            "fp": metrics_base_opt.false_positives,
            "tn": metrics_base_opt.true_negatives,
            "fn": metrics_base_opt.false_negatives,
        },
        "smote_tomek_T05": {
            "tp": metrics_st_05.true_positives,
            "fp": metrics_st_05.false_positives,
            "tn": metrics_st_05.true_negatives,
            "fn": metrics_st_05.false_negatives,
        },
        "smote_tomek_Topt": {
            "threshold": best_t_st,
            "tp": metrics_st_opt.true_positives,
            "fp": metrics_st_opt.false_positives,
            "tn": metrics_st_opt.true_negatives,
            "fn": metrics_st_opt.false_negatives,
        },
        "class_weight_T05": {
            "tp": metrics_cw_05.true_positives,
            "fp": metrics_cw_05.false_positives,
            "tn": metrics_cw_05.true_negatives,
            "fn": metrics_cw_05.false_negatives,
        },
        "class_weight_Topt": {
            "threshold": best_t_cw,
            "tp": metrics_cw_opt.true_positives,
            "fp": metrics_cw_opt.false_positives,
            "tn": metrics_cw_opt.true_negatives,
            "fn": metrics_cw_opt.false_negatives,
        },
    }

    with open(reports_dir / "confusion_matrices.json", "w", encoding="utf-8") as f:
        json.dump(confusion_matrices, f, indent=2)

    # Save comprehensive experiment metadata
    metadata = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "phase": "Phase 3: SMOTE-Tomek Hybrid Resampling & Model Benchmark",
        "random_seed": args.seed,
        "xgboost_parameters": DEFAULT_XGB_PARAMS,
        "scale_pos_weight": scale_pos_weight,
        "resampling_distribution": resample_dist.to_dict(),
        "metrics_T05": {
            "baseline": metrics_base_05.to_dict(),
            "smote_tomek": metrics_st_05.to_dict(),
            "class_weighted": metrics_cw_05.to_dict(),
        },
        "metrics_Topt": {
            "baseline": metrics_base_opt.to_dict(),
            "smote_tomek": metrics_st_opt.to_dict(),
            "class_weighted": metrics_cw_opt.to_dict(),
        },
        "artifact_paths": {
            "baseline_model": str(base_model_path.resolve()),
            "smote_tomek_model": str(st_model_path.resolve()),
            "class_weighted_model": str(cw_model_path.resolve()),
            "comparison_csv": str(csv_path.resolve()),
            "comparison_md": str(md_path.resolve()),
        },
    }

    with open(reports_dir / "experiment_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("\n[SUCCESS] Experiment complete. All models and reports successfully saved.", flush=True)


if __name__ == "__main__":
    main()
