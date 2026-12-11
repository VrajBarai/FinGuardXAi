# FinGuard-XAI: Phase 4 Multi-Model Comparison Specification & Results

## 1. Overview & Objectives

In Phase 4 of **FinGuard-XAI**, we conducted an empirical, leakage-safe multi-model comparison across four candidate machine-learning architectures for credit card fraud detection:

1. **Baseline XGBoost** (Extreme Gradient Boosting with histogram tree building)
2. **LightGBM** (Light Gradient Boosting Machine)
3. **CatBoost** (Gradient Boosting with symmetric oblivious decision trees)
4. **Multi-Layer Perceptron (MLP)** (Scikit-Learn feed-forward neural network)

The research goal is to identify the optimal architecture balancing ranking discrimination (PR-AUC), fraud recall, false-alarm suppression (precision and FP count), computational cost, and suitability for downstream explainability (Phase 5).

---

## 2. Experimental Rigor & Protocol

### 2.1 Dataset Partitioning & Preprocessing
All experiments strictly utilized the preprocessed partitions established in Phase 1 & 2:
- **Training Set:** 199,364 transactions (199,020 legitimate, 344 fraud; 0.1725% fraud rate)
- **Validation Set:** 42,721 transactions (42,647 legitimate, 74 fraud; 0.1732% fraud rate)
- **Test Set:** 42,722 transactions (Strictly sequestered; zero evaluation in Phase 4)
- **Feature Set:** 30 continuous features (`Time`, `V1`–`V28`, `Amount`). `Amount` scaled via `RobustScaler`; `Time` scaled via `StandardScaler`; fitted exclusively on the training partition.

### 2.2 Unresampled Fair Benchmark
To ensure methodological isolation from resampling artifacts (analyzed in Phase 3), all four models were trained on the identical, unresampled, imbalanced training partition using a fixed random seed (`seed=42`).

---

## 3. Empirical Results

### 3.1 Common Threshold Comparison ($T = 0.50$)

| Metric | Baseline XGBoost | LightGBM | CatBoost | Scikit-Learn MLP |
| :--- | :--- | :--- | :--- | :--- |
| **PR-AUC (Avg Precision)** | **0.8204** | 0.3230 | 0.8183 | 0.7821 |
| **ROC-AUC** | 0.9755 | 0.7896 | 0.9754 | **0.9849** |
| **Fraud Precision (%)** | 96.43% | 38.60% | **96.55%** | 73.42% |
| **Fraud Recall (%)** | 72.97% | 59.46% | 75.68% | **78.38%** |
| **Fraud F1-Score** | 0.8308 | 0.4681 | **0.8485** | 0.7582 |
| **Macro-F1** | 0.9153 | 0.7335 | **0.9241** | 0.8789 |
| **Matthews Corr (MCC)** | 0.8386 | 0.4780 | **0.8546** | 0.7581 |
| **Accuracy (%)** | 99.9485% | 99.7659% | **99.9532%** | 99.9134% |
| **False Positive Rate (%)** | **0.0047%** | 0.1641% | **0.0047%** | 0.0492% |
| **False Negative Rate (%)** | 27.03% | 40.54% | 24.32% | **21.62%** |
| **True Positives (TP)** | 54 | 44 | 56 | **58** |
| **False Positives (FP)** | **2** | 70 | **2** | 21 |
| **True Negatives (TN)** | **42,645** | 42,577 | **42,645** | 42,626 |
| **False Negatives (FN)** | 20 | 30 | 18 | **16** |
| **Training Duration** | 3.06s | **1.79s** | 4.52s | 7.93s |

### 3.2 Calibrated Validation Thresholds ($T^*$, Maximizing F1)

| Model | Calibrated Threshold ($T^*$) | Precision | Recall | F1-Score | Macro-F1 | MCC | TP | FP | TN | FN |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Baseline XGBoost** | 0.1725 | 93.55% | 78.38% | 0.8529 | 0.9264 | 0.8561 | 58 | 4 | 42,643 | 16 |
| **LightGBM** | 0.9752 | 43.56% | 59.46% | 0.5029 | 0.7509 | 0.5080 | 44 | 57 | 42,590 | 30 |
| **CatBoost** | 0.5468 | **98.25%** | 75.68% | **0.8550** | **0.9274** | **0.8621** | 56 | **1** | 42,646 | 18 |
| **Scikit-Learn MLP** | 0.8176 | 84.13% | 71.62% | 0.7737 | 0.8867 | 0.7759 | 53 | 10 | 42,637 | 21 |

---

## 4. Key Comparative Insights

1. **Ranking Capacity (PR-AUC):**
   - **Baseline XGBoost** achieved the highest PR-AUC (**0.8204**), closely followed by **CatBoost** (**0.8183**). Both models generate calibrated probability rankings that separate frauds from legitimate transactions without severe threshold distortion.

2. **Detection & False Alarm Balance:**
   - **CatBoost** achieved the highest F1-score (**0.8485** at $T=0.50$, **0.8550** at $T^*=0.55$) and captured 56 of 74 frauds while generating only 2 false positives out of 42,647 legitimate transactions (FPR = 0.0047%). At calibrated $T^*=0.55$, CatBoost reduced false alarms to **1 single false positive** (Precision = 98.25%).
   - **Baseline XGBoost** performed similarly, capturing 54 frauds with only 2 false positives at $T=0.50$ (F1 = 0.8308).

3. **LightGBM Under Unresampled Tabular Imbalance:**
   - LightGBM trained fastest (**1.79s**), but its default leaf-wise tree splitting generated 70 false positives at $T=0.50$ (PR-AUC: 0.3230). In the absence of class-weighting or custom tree depth constraints, best-first leaf splitting easily creates noisy leaves on the dense majority class.

4. **Neural Network Baseline (MLP):**
   - Scikit-learn `MLPClassifier` trained stably (converged in 8 iterations with Adam optimizer and early stopping, duration 7.93s). It achieved the highest ROC-AUC (**0.9849**) and good recall (**78.38%**), but produced 21 false positives (Precision = 73.42%).

---

## 5. Architectural Recommendation for FinGuard-XAI

- **Primary Recommendation:** **Baseline XGBoost**
  - Maintains top-tier PR-AUC (**0.8204**), 96.43% precision, and only 2 false positives.
  - From an architectural perspective for **Phase 5**, XGBoost features native C++ `TreeSHAP` bindings, making it the primary candidate to target the research project's **< 5ms** combined prediction-and-explanation latency goal (this latency objective is an engineering design target and research hypothesis to be empirically benchmarked in Phase 5, rather than a Phase 4 measured outcome).
- **Strongest Alternative:** **CatBoost**
  - Superior F1-score (**0.8485**–**0.8550**) and exceptional precision (98.25% at $T^*=0.55$ with only 1 false positive). CatBoost also supports native TreeSHAP and serves as a strong candidate for future ensemble models.

---

## 6. Artifact & File References

- **Trained Model Artifacts:**
  - Baseline XGBoost: `artifacts/models/baseline_xgboost.joblib` (and copy in `artifacts/models/phase4/baseline_xgboost.joblib`)
  - LightGBM: `artifacts/models/phase4/lightgbm_model.joblib`
  - CatBoost: `artifacts/models/phase4/catboost_model.cbm`, `artifacts/models/phase4/catboost_model.joblib`
  - Scikit-Learn MLP: `artifacts/models/phase4/mlp_model.joblib`
- **Reports:**
  - `reports/phase4/comparison_table.csv`
  - `reports/phase4/comparison_table.md`
  - `reports/phase4/confusion_matrices.json`
  - `reports/phase4/experiment_metadata.json`
  - `reports/phase4/model_comparison_report.md`
- **Automated Tests:**
  - `ml-service/tests/test_phase4_models.py` (10 passing tests)
  - Entire suite: 48 passing tests across Phases 1–4
