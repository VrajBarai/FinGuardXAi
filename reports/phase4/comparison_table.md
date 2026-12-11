# Phase 4 Multi-Model Comparison Results

## 1. Common Threshold (T = 0.50)

| Metric | Baseline XGBoost | LightGBM | CatBoost | Scikit-Learn MLP |
| --- | --- | --- | --- | --- |
| PR-AUC (Avg Precision) | 0.8204 | 0.3230 | 0.8183 | 0.7821 |
| ROC-AUC | 0.9755 | 0.7896 | 0.9754 | 0.9849 |
| Fraud Precision (%) | 96.43% | 38.60% | 96.55% | 73.42% |
| Fraud Recall (%) | 72.97% | 59.46% | 75.68% | 78.38% |
| Fraud F1-Score | 0.8308 | 0.4681 | 0.8485 | 0.7582 |
| Macro-F1 | 0.9153 | 0.7335 | 0.9241 | 0.8789 |
| Matthews Corr (MCC) | 0.8386 | 0.4780 | 0.8546 | 0.7581 |
| Accuracy (%) | 99.9485% | 99.7659% | 99.9532% | 99.9134% |
| False Positive Rate (%) | 0.0047% | 0.1641% | 0.0047% | 0.0492% |
| False Negative Rate (%) | 27.03% | 40.54% | 24.32% | 21.62% |
| True Positives (TP) | 54 | 44 | 56 | 58 |
| False Positives (FP) | 2 | 70 | 2 | 21 |
| True Negatives (TN) | 42645 | 42577 | 42645 | 42626 |
| False Negatives (FN) | 20 | 30 | 18 | 16 |
| Training Duration | 3.06s | 1.79s | 4.52s | 7.93s |

## 2. Calibrated Validation Thresholds (T*)

| Model | Calibrated Threshold (T*) | Fraud Precision (%) | Fraud Recall (%) | Fraud F1-Score | Macro-F1 | MCC | TP | FP | TN | FN | Training Duration |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline XGBoost | 0.1725 | 93.55% | 78.38% | 0.8529 | 0.9264 | 0.8561 | 58 | 4 | 42643 | 16 | 3.06s |
| LightGBM | 0.9752 | 43.56% | 59.46% | 0.5029 | 0.7509 | 0.5080 | 44 | 57 | 42590 | 30 | 1.79s |
| CatBoost | 0.5468 | 98.25% | 75.68% | 0.8550 | 0.9274 | 0.8621 | 56 | 1 | 42646 | 18 | 4.52s |
| Scikit-Learn MLP | 0.8176 | 84.13% | 71.62% | 0.7737 | 0.8867 | 0.7759 | 53 | 10 | 42637 | 21 | 7.93s |
