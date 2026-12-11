# Phase 3 Model Comparison Results

## 1. Common Threshold (T = 0.50)

| Metric | Baseline XGBoost | XGBoost + SMOTE-Tomek | Diff (ST vs Base) | XGBoost + Class-Weight | Diff (CW vs Base) |
| --- | --- | --- | --- | --- | --- |
| Fraud Precision (%) | 96.43% | 25.73% | -70.70% | 62.50% | -33.93% |
| Fraud Recall (%) | 72.97% | 83.78% | +10.81% | 81.08% | +8.11% |
| Fraud F1-Score | 0.8308 | 0.3937 | -0.4371 | 0.7059 | -0.1249 |
| Macro-F1 | 0.9153 | 0.6957 | -0.2196 | 0.8526 | -0.0626 |
| PR-AUC (Avg Precision) | 0.8204 | 0.7949 | -0.0254 | 0.8183 | -0.0021 |
| ROC-AUC | 0.9755 | 0.9808 | +0.0053 | 0.9845 | +0.0090 |
| Matthews Corr (MCC) | 0.8386 | 0.4628 | -0.3758 | 0.7113 | -0.1273 |
| False Positive Rate (%) | 0.0047% | 0.4197% | +0.4150% | 0.0844% | +0.0797% |
| False Negative Rate (%) | 27.03% | 16.22% | -10.81% | 18.92% | -8.11% |
| False Positives (Count) | 2 | 179 | +177 | 36 | +34 |
| True Positives (Count) | 54 | 62 | +8 | 60 | +6 |
| Training Duration | 3.06s | 800.49s | +797.43s | 5.26s | +2.20s |

## 2. Calibrated Validation Thresholds (T*)

| Model | Threshold | Precision | Recall | F1-Score | Macro-F1 | MCC | FP Count | TP Count |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline XGBoost | T* = 0.1725 | 93.55% | 78.38% | 0.8529 | 0.9264 | 0.8561 | 4 | 58 |
| XGBoost + SMOTE-Tomek | T* = 0.9605 | 82.61% | 77.03% | 0.7972 | 0.8984 | 0.7974 | 12 | 57 |
| XGBoost + Class-Weight | T* = 0.9802 | 94.64% | 71.62% | 0.8154 | 0.9076 | 0.8231 | 3 | 53 |
