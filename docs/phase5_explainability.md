# FinGuard-XAI: Phase 5 Explainability (SHAP, LIME, Stability & Latency)

## 1. Overview & Objective

Phase 5 implements **Explainable Artificial Intelligence (XAI)**, **explanation stability analysis**, and **latency benchmarking** for the FinGuard-XAI credit card fraud detection system.

The objectives are to:
1. Identify the primary global feature drivers influencing fraud detection models.
2. Provide transparent, audit-ready local explanations for individual transactions across diverse classifications (True Positive, True Negative, False Positive, False Negative).
3. Validate mathematical additive consistency between model base values, local feature attributions, and explained model margins.
4. Empirically evaluate the stability of local explanations under controlled feature perturbations.
5. Benchmark prediction, explanation, and combined serving latencies against the research project's **< 5ms** target.

---

## 2. Global Explainability (TreeSHAP)

Global feature importance was evaluated on a stratified validation sample of $N = 1,000$ transactions (including all 74 fraud cases) using `shap.TreeExplainer`.

### 2.1 Top Global Feature Drivers

| Rank | Baseline XGBoost Feature | Mean |SHAP| (Margin) | CatBoost Feature | Mean |SHAP| (Margin) |
| :---: | :--- | :--- | :--- | :--- |
| **1** | **V4** | 1.1957 | **V14** | 0.5604 |
| **2** | **V14** | 1.0335 | **V4** | 0.3980 |
| **3** | **V10** | 0.3476 | **V12** | 0.2220 |
| **4** | **V12** | 0.3005 | **V10** | 0.1669 |
| **5** | **V7** | 0.2490 | **V26** | 0.1492 |
| **6** | **V16** | 0.1937 | **V17** | 0.1184 |

**Key Finding:** Both tree architectures converge on the same primary subset of latent features (`V4`, `V14`, `V10`, `V12`), confirming strong cross-model structural agreement.

---

## 3. Local Explainability & Additive Consistency

Local explanations were generated for four representative transaction archetypes using both TreeSHAP and LIME.

### 3.1 Mathematical Additive Verification in Margin Space
TreeSHAP operates in raw margin space (log-odds). The additive consistency condition holds:
$$\text{Margin} = \text{Base Value} + \sum_{j=1}^{D} \phi_j$$
$$\text{Probability} = \frac{1}{1 + e^{-\text{Margin}}}$$

| Archetype | Val Row | Actual Class | Pred Prob | Base Value | Model Margin | Additive Sum | Difference | Additive Check |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **True Positive (TP)** | 987 | Fraud (1) | 0.9857 | -8.4447 | +4.2346 | +4.2346 | $4.77 \times 10^{-7}$ | **PASSED** |
| **True Negative (TN)** | 0 | Legit (0) | 0.0000 | -8.4447 | -11.5031 | -11.5031 | $9.54 \times 10^{-7}$ | **PASSED** |
| **False Positive (FP)** | 30511 | Legit (0) | 0.7225 | -8.4447 | +0.9567 | +0.9567 | $2.38 \times 10^{-7}$ | **PASSED** |
| **False Negative (FN)** | 1693 | Fraud (1) | 0.0071 | -8.4447 | -4.9476 | -4.9476 | $2.38 \times 10^{-6}$ | **PASSED** |

### 3.2 Comparison of SHAP vs. LIME
- **Consistency:** Both explainers identified the same primary drivers pushing toward fraud on True Positives (e.g., extreme values in `V14` and `V4`).
- **Methodological Trade-Offs:**
  - **TreeSHAP:** Exact, deterministic, satisfies game-theoretic axioms (efficiency, symmetry, additivity), and runs in **2.6 ms**.
  - **LIME:** Linear surrogate approximation on perturbed samples, subject to discretization boundary effects and Monte Carlo variance, requiring **~382 ms**.

---

## 4. Explanation Stability Analysis

Sensitivity was assessed by applying small Gaussian perturbations ($\epsilon = 0.02 \cdot \sigma_j$) to input features without modifying class labels:

- **TreeSHAP Stability:**
  - Mean Spearman Rank Correlation: **0.9647**
  - Top-5 Feature Overlap: **95.0%**
  - Mean Absolute Attribution Change: **0.0617**
  - *Conclusion:* TreeSHAP provides highly stable explanations under input noise.
- **LIME Stability:**
  - Top-5 Feature Overlap under Perturbation: **50.0%**
  - Repeatability Overlap across identical unperturbed evaluations: **20.0%**
  - *Conclusion:* LIME exhibits notable surrogate sampling variance across repeated evaluations.

---

## 5. Latency Benchmarking (5 ms SLA Evaluation)

Latencies were benchmarked over 100 iterations (10 warm-up runs) on the local Windows environment:

| Architecture | Pipeline Mode | Prediction (Median) | Explanation (Median) | Combined Latency (Median) | Combined Latency (Mean) | Meets <5ms Target |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **XGBoost** | **NumPy Serving Path** | **1.168 ms** | **2.605 ms (TreeSHAP)** | **3.850 ms** | **3.950 ms** | **YES (TARGET MET)** |
| **XGBoost** | DataFrame Wrapper | 5.820 ms | 7.950 ms (TreeSHAP) | 13.758 ms | 13.756 ms | NO (pandas overhead) |
| **XGBoost** | LIME Explainer | 1.168 ms | 381.899 ms (LIME) | 383.067 ms | 390.895 ms | NO (surrogate sampling) |
| **CatBoost** | **NumPy Serving Path** | **0.723 ms** | **4.563 ms (TreeSHAP)** | **5.139 ms** | **5.419 ms** | Marginally above 5ms |

### Key Serving Finding:
By providing raw numeric arrays (bypassing pandas DataFrame object construction overhead), **Baseline XGBoost combined with native TreeSHAP successfully achieves the sub-5ms latency target (3.85 ms median, 3.95 ms mean)**.

---

## 6. Generated Artifacts & Files

- **Reports:**
  - `reports/phase5/global_shap_importance.csv`
  - `reports/phase5/global_shap_importance.json`
  - `reports/phase5/local_shap_explanations.json`
  - `reports/phase5/local_lime_explanations.json`
  - `reports/phase5/explanation_stability.json`
  - `reports/phase5/latency_benchmark.json`
  - `reports/phase5/explainability_report.md`
- **Visualizations (`reports/phase5/figures/`):**
  - `shap_global_bar_xgboost.png`, `shap_global_bar_catboost.png`
  - `shap_summary_xgboost.png`, `shap_summary_catboost.png`
  - `global_importance_comparison.png`
  - `local_shap_true_positive.png`, `local_shap_true_negative.png`, `local_shap_false_positive.png`, `local_shap_false_negative.png`
  - `local_lime_true_positive.png`, `local_lime_true_negative.png`, `local_lime_false_positive.png`, `local_lime_false_negative.png`
  - `latency_benchmark_comparison.png`
- **Automated Tests:**
  - `ml-service/tests/test_phase5_explainability.py` (8 passing unit tests)
  - Full suite: 56 passing unit tests across Phases 1–5
