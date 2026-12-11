# Phase 3: SMOTE-Tomek Hybrid Resampling & Model Benchmark Report

## 1. Executive Summary & Research Question
This experiment addresses the fundamental research question of FinGuard-XAI:

> **"Does applying SMOTE-Tomek to the training data improve credit card fraud detection compared with training XGBoost on the original imbalanced training data, and how does it affect precision, recall, F1-score, and false-positive behavior?"**

### Primary Empirical Findings:
1. **Hypothesis Contradiction at Default Threshold ($T = 0.50$):** Contrary to naive expectations, applying SMOTE-Tomek **severely degraded fraud precision** from **96.43% down to 25.73%** (-70.70 percentage points), multiplying false positives from **2 to 179** (+177 false alarms). While recall marginally increased from **72.97% to 83.78%** (+8 frauds caught), the resulting F1-score collapsed from **0.8308 to 0.3937**.
2. **PR-AUC Superiority of Baseline:** In terms of ranking quality across all thresholds, Baseline XGBoost achieved a higher **PR-AUC of 0.8204** compared to **0.7949** for SMOTE-Tomek.
3. **Threshold Distortion:** SMOTE-Tomek artificially inflated predicted risk probabilities, requiring an extreme threshold adjustment to $T^* = 0.9605$ on validation data. Even at this calibrated threshold, SMOTE-Tomek achieved an F1 of **0.7972** with **12 false positives**, remaining inferior to the Baseline XGBoost ($F_1 = 0.8529$, 4 false positives at $T^* = 0.1725$).
4. **Computational Burden:** SMOTE-Tomek added **790.87 seconds (~13.2 minutes)** of nearest-neighbor resampling overhead, compared to **3.06 seconds** for baseline XGBoost training.

---

## 2. Experimental Setup & Leakage-Safe Protocol

- **Dataset Partitions:** Preprocessed stratified 70/15/15 partitions from Phase 1 and Phase 2:
  - Training Set: 199,364 transactions (344 frauds, 0.1725% prevalence)
  - Validation Set: 42,721 transactions (74 frauds, 0.1732% prevalence)
  - Test Set: 42,722 transactions (completely sequestered; zero evaluation performed)
- **Model Architecture:** XGBoost (`XGBClassifier`) with histogram tree method (`tree_method='hist'`, `n_estimators=100`, `max_depth=5`, `learning_rate=0.1`, `subsample=0.8`, `colsample_bytree=0.8`, `random_state=42`).
- **Resampling Implementation:** `imblearn.combine.SMOTETomek(smote=SMOTE(k_neighbors=5, random_state=42), tomek=TomekLinks(n_jobs=-1), random_state=42)`.
  - Applied **strictly to training data**.
  - Validation set remained untouched with authentic 0.1732% empirical fraud prevalence.
- **Cost-Sensitive Baseline:** Class-Weighted XGBoost with `scale_pos_weight = N_neg / N_pos = 199,020 / 344 = 578.55` calculated strictly from training labels.

---

## 3. Resampling Distribution Analysis

| Class | Original Training Count | Resampled Training Count (SMOTE-Tomek) | Net Change |
| :--- | :---: | :---: | :---: |
| **Legitimate (0)** | 199,020 | 199,020 | 0 (0 Tomek links removed on legit) |
| **Fraudulent (1)** | 344 | 199,020 | +198,676 synthetic frauds |
| **Total** | 199,364 | 398,040 | +198,676 samples (50.0% / 50.0%) |

SMOTE expanded the minority fraud class by synthesizing 198,676 synthetic instances to reach exact 1:1 class parity with the majority class. Tomek link identification verified boundary cleanliness.

---

## 4. Measured Validation Results

### Table A: Common Default Threshold ($T = 0.50$)

| Metric | Baseline XGBoost | XGBoost + SMOTE-Tomek | Difference (ST vs Base) | XGBoost + Class-Weight | Difference (CW vs Base) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Fraud Precision (%)** | **96.43%** | 25.73% | **-70.70%** | 62.50% | -33.93% |
| **Fraud Recall (%)** | 72.97% | **83.78%** | **+10.81%** | 81.08% | +8.11% |
| **Fraud F1-Score** | **0.8308** | 0.3937 | **-0.4371** | 0.7059 | -0.1249 |
| **Macro-F1** | **0.9153** | 0.6957 | **-0.2196** | 0.8526 | -0.0626 |
| **PR-AUC (Average Precision)** | **0.8204** | 0.7949 | **-0.0254** | 0.8183 | -0.0021 |
| **ROC-AUC** | 0.9755 | 0.9808 | +0.0053 | **0.9845** | +0.0090 |
| **Matthews Correlation (MCC)** | **0.8386** | 0.4628 | **-0.3758** | 0.7113 | -0.1273 |
| **False Positive Rate (%)** | **0.0047%** | 0.4197% | +0.4150% | 0.0844% | +0.0797% |
| **False Negative Rate (%)** | 27.03% | **16.22%** | **-10.81%** | 18.92% | -8.11% |
| **False Positives (Count)** | **2** | 179 | **+177** | 36 | +34 |
| **True Positives (Count)** | 54 | **62** | **+8** | 60 | +6 |
| **Training Duration** | **3.06s** | 800.49s | +797.43s | 5.26s | +2.20s |

### Table B: Calibrated Validation Thresholds ($T^*$)

| Model | Calibrated Threshold | Precision | Recall | Fraud F1 | Macro-F1 | MCC | FP Count | TP Count |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline XGBoost** | **$T^* = 0.1725$** | **93.55%** | **78.38%** | **0.8529** | **0.9264** | **0.8561** | **4** | **58** |
| **XGBoost + SMOTE-Tomek** | $T^* = 0.9605$ | 82.61% | 77.03% | 0.7972 | 0.8984 | 0.7974 | 12 | 57 |
| **XGBoost + Class-Weight** | $T^* = 0.9802$ | 94.64% | 71.62% | 0.8154 | 0.9076 | 0.8231 | 3 | 53 |

---

## 5. Scientific Interpretation for Viva / Project Defense

### 1. What did SMOTE-Tomek do to the data?
SMOTE interpolated 198,676 synthetic fraud points between the 344 sparse fraud examples along nearest-neighbor line segments in the 30-dimensional PCA feature space. Tomek links then attempted to clean pairs of opposite classes that were mutual nearest neighbors.

### 2. How did precision and recall behave?
- **Recall increased** from 72.97% to 83.78% (+8 detected frauds at $T=0.5$).
- **Precision plummeted** from 96.43% to 25.73%. For every fraud caught, nearly 3 legitimate cardholders were falsely blocked.

### 3. Why did false positives increase?
In extreme class imbalance (0.17%), the true distribution of legitimate transactions is dense, while fraud is sparse. Synthesizing artificial minority instances across a 30-dimensional continuous space populates borderline regions with synthetic fraud labels. Decision trees split on these synthetic points, creating overly aggressive decision boundaries that misclassify borderline genuine transactions.

### 4. Why is ROC-AUC misleading compared to PR-AUC?
Notice that **ROC-AUC actually increased** for SMOTE-Tomek (0.9755 $\rightarrow$ 0.9808), despite the massive collapse in precision! This illustrates why financial ML literature cautions against relying on ROC-AUC in extreme imbalance: ROC-AUC uses True Negative Rate in its denominator. Because there are 42,647 legitimate transactions, 179 false positives barely registers as an FPR of 0.42%, making ROC-AUC look artificially impressive while the business incurs 179 customer complaints. In contrast, **PR-AUC dropped from 0.8204 to 0.7949**, accurately reflecting the degraded precision-recall trade-off.

### 5. Does the result support or contradict the hypothesis?
**The empirical evidence contradicts the common assumption that SMOTE-Tomek universally improves gradient boosting.** Modern regularized gradient boosting ensembles like XGBoost naturally handle class imbalance via regularized split gain and tree depth constraints. Heavy synthetic oversampling distorts the calibrated posterior probabilities.

---

## 6. Limitations & Methodological Constraints
1. **Single Random Seed:** These results are measured under Seed 42. Multi-seed cross-validation is required to confirm statistical dispersion.
2. **PCA Anonymization:** Synthetic interpolation was performed on PCA features ($V_1$–$V_{28}$). Because PCA transforms features into orthogonal axes, linear interpolation in PCA space may not correspond to realistic transactions in the original financial domain.
3. **No Test Set Contamination:** These results are measured strictly on the **Validation set**. The test set remains completely unexposed.

---

## 7. Reproduction Command
To reproduce all Phase 3 models and reports:
```powershell
& ".\.venv\Scripts\python.exe" -u ml-service/scripts/run_phase3_experiment.py
```
To run the automated Phase 3 unit test suite:
```powershell
& ".\.venv\Scripts\python.exe" -m unittest ml-service/tests/test_resampling_and_models.py -v
```
