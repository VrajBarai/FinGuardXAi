"""Standardized Model Evaluation Metrics for FinGuard-XAI.

Calculates fraud detection evaluation metrics prioritized for extreme class imbalance:
- Fraud Precision, Recall, F1
- Macro-F1
- PR-AUC (Average Precision score)
- ROC-AUC
- Matthews Correlation Coefficient (MCC)
- False Positive Rate (FPR), False Negative Rate (FNR)
- Full confusion matrix counts (TP, FP, TN, FN)
"""

from dataclasses import dataclass, asdict
from typing import Dict, Any, Tuple, Optional, Union
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    matthews_corrcoef,
    confusion_matrix,
)


@dataclass
class EvaluationMetrics:
    """Dataclass holding complete evaluation results for a model."""
    model_name: str
    threshold: float
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    macro_f1: float
    pr_auc: float
    roc_auc: float
    mcc: float
    false_positive_rate: float
    false_negative_rate: float
    true_positives: int
    false_positives: int
    true_negatives: int
    false_negatives: int
    training_duration_sec: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def summary(self) -> str:
        lines = [
            f"--- Model Evaluation: {self.model_name} (Threshold = {self.threshold:.4f}) ---",
            f"  PR-AUC (Avg Precision): {self.pr_auc:.6f}",
            f"  ROC-AUC:                {self.roc_auc:.6f}",
            f"  Fraud Precision:        {self.precision:.4f} ({self.precision*100:.2f}%)",
            f"  Fraud Recall:           {self.recall:.4f} ({self.recall*100:.2f}%)",
            f"  Fraud F1-Score:         {self.f1_score:.4f}",
            f"  Macro-F1:               {self.macro_f1:.4f}",
            f"  Matthews Corr (MCC):    {self.mcc:.4f}",
            f"  Accuracy:               {self.accuracy:.6f} ({self.accuracy*100:.4f}%)",
            f"  False Positive Rate:    {self.false_positive_rate:.6f} ({self.false_positive_rate*100:.4f}%)",
            f"  False Negative Rate:    {self.false_negative_rate:.4f} ({self.false_negative_rate*100:.2f}%)",
            f"  Confusion Matrix:       TP={self.true_positives}, FP={self.false_positives}, FN={self.false_negatives}, TN={self.true_negatives}",
            f"  Training Duration:      {self.training_duration_sec:.2f}s",
        ]
        return "\n".join(lines)


def evaluate_predictions(
    y_true: Union[np.ndarray, pd.Series],
    y_prob: Union[np.ndarray, pd.Series],
    threshold: float = 0.5,
    model_name: str = "model",
    training_duration_sec: float = 0.0,
) -> EvaluationMetrics:
    """Evaluates binary probabilistic predictions against ground truth labels."""
    y_true_arr = np.asarray(y_true).astype(int)
    y_prob_arr = np.asarray(y_prob).astype(float)

    # Apply decision threshold
    y_pred = (y_prob_arr >= threshold).astype(int)

    # Confusion matrix: [[TN, FP], [FN, TP]]
    cm = confusion_matrix(y_true_arr, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    # Rates
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

    # Scores
    acc = float(accuracy_score(y_true_arr, y_pred))
    prec = float(precision_score(y_true_arr, y_pred, pos_label=1, zero_division=0))
    rec = float(recall_score(y_true_arr, y_pred, pos_label=1, zero_division=0))
    f1 = float(f1_score(y_true_arr, y_pred, pos_label=1, zero_division=0))
    macro_f1 = float(f1_score(y_true_arr, y_pred, average="macro", zero_division=0))

    # Ranking curves (threshold-independent)
    try:
        pr_auc = float(average_precision_score(y_true_arr, y_prob_arr))
    except Exception:
        pr_auc = 0.0

    try:
        roc_auc = float(roc_auc_score(y_true_arr, y_prob_arr))
    except Exception:
        roc_auc = 0.0

    try:
        mcc = float(matthews_corrcoef(y_true_arr, y_pred))
    except Exception:
        mcc = 0.0

    return EvaluationMetrics(
        model_name=model_name,
        threshold=float(threshold),
        accuracy=acc,
        precision=prec,
        recall=rec,
        f1_score=f1,
        macro_f1=macro_f1,
        pr_auc=pr_auc,
        roc_auc=roc_auc,
        mcc=mcc,
        false_positive_rate=fpr,
        false_negative_rate=fnr,
        true_positives=int(tp),
        false_positives=int(fp),
        true_negatives=int(tn),
        false_negatives=int(fn),
        training_duration_sec=float(training_duration_sec),
    )


def find_optimal_threshold(
    y_true: Union[np.ndarray, pd.Series],
    y_prob: Union[np.ndarray, pd.Series],
    metric: str = "f1",
    num_thresholds: int = 200,
) -> Tuple[float, float]:
    """Finds optimal decision threshold on validation data maximizing the chosen metric."""
    y_true_arr = np.asarray(y_true).astype(int)
    y_prob_arr = np.asarray(y_prob).astype(float)

    thresholds = np.linspace(0.01, 0.99, num_thresholds)
    best_threshold = 0.5
    best_score = -1.0

    for t in thresholds:
        y_pred = (y_prob_arr >= t).astype(int)
        if metric == "f1":
            score = f1_score(y_true_arr, y_pred, pos_label=1, zero_division=0)
        elif metric == "mcc":
            score = matthews_corrcoef(y_true_arr, y_pred)
        elif metric == "precision":
            score = precision_score(y_true_arr, y_pred, pos_label=1, zero_division=0)
        elif metric == "recall":
            score = recall_score(y_true_arr, y_pred, pos_label=1, zero_division=0)
        else:
            raise ValueError(f"Unsupported threshold optimization metric: {metric}")

        if score > best_score:
            best_score = float(score)
            best_threshold = float(t)

    return best_threshold, best_score
