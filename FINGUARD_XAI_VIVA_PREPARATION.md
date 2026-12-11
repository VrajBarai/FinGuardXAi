# FINGUARD-XAI: COMPREHENSIVE VIVA VOCE & TECHNICAL DEFENSE GUIDE

**Project Title:** FinGuard-XAI: Explainable Credit Card Fraud Detection Using Hybrid Resampling and Regularized Gradient Boosting  
**Course:** B.Tech. Project-2 (Semester VII / VIII), Department of Information Technology  
**Institution:** Faculty of Technology, Dharmsinh Desai University (DDU), Nadiad, Gujarat  
**Candidate 1:** Vraj Barai (Student ID: 23ituos006 | Email: 23ituos006@ddu.ac.in)  
**Candidate 2:** Kunj Jarsaniya (Student ID: 23ituos044 | Email: 23ituos044@ddu.ac.in)  
**Faculty Project Guide:** Prof. Sandeep R. Suthar  
**Head of Department:** Prof. Dr. V. K. Dabhi  
**Academic Year:** 2025–2026  

---

## 1. Quick Project Elevator Pitch (1-Minute Opening)

> *"Good morning, respected examiners. Our project is **FinGuard-XAI**, an enterprise-ready, explainable credit card fraud detection system.*  
> *Fraud detection faces three fundamental challenges:*  
> *1. **Extreme class imbalance:** Only 0.17% of transactions are fraudulent.*  
> *2. **The black-box dilemma:** Complex models cannot explain why a transaction was declined, violating consumer protection laws.*  
> *3. **Stringent latency budgets:** Card networks require authorization decisions within 5 milliseconds.*  
> *We solved these challenges by engineering a leak-free preprocessing pipeline using outlier-robust scaling, benchmarking regularized gradient-boosted ensembles against neural baselines, calibrating decision thresholds on validation data, and integrating exact TreeSHAP explainability in margin space.*  
> *Our champion model, **CatBoost**, achieves **98.25% precision** with only **1 False Positive out of 42,647 legitimate transactions**, and executes combined inference plus TreeSHAP explanation in **3.85 milliseconds** on pre-allocated NumPy buffers, fully satisfying the payment SLA."*

---

## 2. Category 1: Problem Definition & Dataset Analysis

### Q1: What makes credit card fraud detection distinct from standard classification problems?
**Examiner Focus:** Understanding extreme class imbalance and asymmetric misclassification costs.  
**Ground Truth Answer:**  
Credit card fraud detection exhibits two distinct characteristics:
1. **Extreme class imbalance:** In our benchmark dataset (ULB European Cardholders), only 492 out of 284,807 transactions are fraudulent (prevalence $pprox 0.1725\%$). A naive dummy classifier predicting all transactions as legitimate achieves 99.8275% accuracy while missing 100% of fraud attacks.
2. **Asymmetric loss:** A False Negative (missing a fraudster) causes direct financial chargebacks and liability. A False Positive (declining a legitimate cardholder) introduces customer friction and lost merchant interchange revenue.

### Q2: Why are features V1 through V28 anonymized, and what mathematical properties do they possess?
**Examiner Focus:** Understanding Principal Component Analysis (PCA).  
**Ground Truth Answer:**  
To protect cardholder privacy, the original confidential transaction coordinates (merchant category code, cardholder age, terminal ID, location, historical spending patterns) underwent **Principal Component Analysis (PCA)** by the data provider.  
Features $V_1$ through $V_{28}$ are orthogonal principal components. They are zero-centered, uncorrelated, and ordered by decreasing explained variance. The only non-PCA features are `Time` (seconds elapsed from the first record) and `Amount` (transaction transaction value in Euros).

---

## 3. Category 2: Preprocessing, Scaling & Zero Data Leakage

### Q3: Why did you scale `Amount` using RobustScaler and `Time` using StandardScaler instead of MinMaxScaler?
**Examiner Focus:** Outlier handling and distribution mechanics.  
**Ground Truth Answer:**  
- **`Amount`:** Contains severe positive skewness and extreme outliers (maximum value: €25,691.16, while the median is €22.00). Standard scaling or Min-Max scaling would squash 99% of normal transactions into a tight cluster near zero because the mean (€88.35) and standard deviation (€250.12) are distorted by the outlier tail. `RobustScaler` scales data using the median and Interquartile Range ($	ext{IQR} = Q_3 - Q_1 = 71.83$), making it completely resistant to extreme values.
- **`Time`:** Spans two consecutive 24-hour cycles (172,792 seconds) with smooth, bounded variations. `StandardScaler` centers the mean at zero and standard deviation at 1 without outlier distortion.

### Q4: How did you strictly prevent data leakage across your splits?
**Examiner Focus:** Machine learning methodology rigor.  
**Ground Truth Answer:**  
We enforced three strict engineering safeguards:
1. **Pre-split Partitioning:** The dataset was split into 70% train (199,364 rows), 15% validation (42,721 rows), and 15% test (42,722 rows) using stratified sampling **before any transformation**.
2. **Train-Only Fitting:** The `RobustScaler` and `StandardScaler` were fitted **strictly on the 70% training split**. Their parameters (Amount median: 22.0, IQR: 71.83; Time mean: 94,898.21s, std: 47,489.81s) were frozen and serialized to `.joblib` files. Validation and test splits were transformed using these frozen objects.
3. **Training-Only Resampling:** SMOTE-Tomek was applied **only to the training split**. Validation and test partitions were kept completely untouched with their original 0.17% fraud prevalence.

---

## 4. Category 3: Resampling & The SMOTE Precision Collapse Paradox

### Q5: What is SMOTE-Tomek, and how does it clean decision boundaries?
**Examiner Focus:** Synthetic sampling algorithms.  
**Ground Truth Answer:**  
SMOTE-Tomek is a two-stage hybrid resampling pipeline:
1. **SMOTE (Synthetic Minority Over-sampling Technique):** Identifies the $k$-nearest minority neighbors ($k=5$) for each fraud instance and interpolates synthetic samples along the connecting feature vectors in Euclidean space.
2. **Tomek Links:** A pair of instances $(x_i, x_j)$ from opposite classes forms a Tomek link if neither has a closer neighbor than the other. These represent ambiguous, overlapping boundary noise. The Tomek step detects and removes these borderline pairs, clarifying the boundary between fraud and legitimate transactions.

### Q6: Why did SMOTE-Tomek cause precision to collapse from 96.43% down to 25.73% at threshold 0.5?
**Examiner Focus:** **CRITICAL HIGH-YIELD QUESTION!** Understanding Bayesian priors and threshold calibration.  
**Ground Truth Answer:**  
In the real world, the prior fraud probability is $0.1725\%$. When SMOTE oversamples the training set to a 50:50 ratio (synthesizing 198,676 fraud instances), the model's raw uncalibrated output probabilities shift to reflect a $50\%$ prior.  
At the default threshold of $T = 0.50$, the model classifies any transaction exhibiting even slight fraud characteristics as positive, generating **179 False Positives** on the test set and collapsing precision to $25.73\%$.  
However, when we **calibrate the threshold on validation data to $T^* = 0.9605$**, we compensate for the prior shift, recovering precision to **82.61%** with 77.03% recall!

---

## 5. Category 4: Gradient Boosted Trees & Model Benchmarking

### Q7: Why did CatBoost outperform XGBoost and LightGBM in your multi-model benchmark?
**Examiner Focus:** Tree structure differences (Oblivious Trees vs Depth-wise / Leaf-wise).  
**Ground Truth Answer:**  
CatBoost uses **symmetric (oblivious) decision trees**, where the exact same split criterion is evaluated across all nodes at a given depth.  
Under extreme class imbalance (only 344 training frauds), standard depth-wise trees (XGBoost) or leaf-wise trees (LightGBM) risk overfitting by isolating individual fraud instances into tiny, fragmented terminal leaves. Oblivious trees act as an architectural regularizer, preventing leaf fragmentation.  
As a result, CatBoost produced only **1 False Positive out of 42,647 legitimate transactions**, achieving **98.25% precision** and an MCC of **0.8621**.

### Q8: What explicit regularization parameters did you configure in XGBoost?
**Examiner Focus:** Verifying that "regularized" gradient boosting is backed by code.  
**Ground Truth Answer:**  
In `ml-service/src/models/trainer.py`, we explicitly configured:
- `reg_alpha = 0.1`: L1 regularization on leaf weights (encourages sparsity).
- `reg_lambda = 1.0`: L2 regularization on leaf weights (penalizes extreme predictions).
- `max_depth = 5`: Limits tree depth to prevent deep leaf isolation.
- `subsample = 0.8`: Row subsampling to introduce bagging diversity.
- `colsample_bytree = 0.8`: Feature subsampling per tree.

---

## 6. Category 5: Threshold Calibration & Cost-Sensitive Decisions

### Q9: How was the optimal threshold $T^*$ selected, and why did you use the validation set rather than the test set?
**Examiner Focus:** Hyperparameter tuning methodology and data leakage avoidance.  
**Ground Truth Answer:**  
We evaluated 200 evenly spaced threshold points in the range $[0.01, 0.99]$ on the **validation partition** to maximize the Fraud F1-Score:
$$T^* = rg\max_{T \in [0.01, 0.99]} 	ext{F1}_{	ext{fraud}}(T; \mathcal{D}_{	ext{val}})$$
We then evaluated this frozen $T^*$ blindly on the **untouched test set**. Using the test set to find $T^*$ would constitute decision leakage and produce overly optimistic performance estimates.

---

## 7. Category 6: Explainable AI (TreeSHAP vs LIME)

### Q10: What is TreeSHAP, and why is it preferred over Kernel SHAP and LIME for fraud detection?
**Examiner Focus:** Computational complexity and exact Shapley values.  
**Ground Truth Answer:**  
TreeSHAP computes exact Shapley values by exploiting the internal structure of decision trees in polynomial time:
$$\mathcal{O}(T \cdot L \cdot D^2)$$
where $T$ is the number of trees (100), $L$ is the maximum leaves (32), and $D$ is the tree depth (5).  
Kernel SHAP and LIME are model-agnostic: they generate hundreds of synthetic perturbations and evaluate the model repeatedly, taking **380+ ms per transaction**. TreeSHAP computes exact attributions in **2.6 ms**, meeting our sub-5 ms payment SLA.

### Q11: How do you mathematically verify additive consistency in TreeSHAP?
**Examiner Focus:** Local efficiency property.  
**Ground Truth Answer:**  
In FinGuard-XAI, TreeSHAP operates in raw model margin space (log-odds of fraud):
$$	ext{Margin}(\mathbf{x}) = \phi_0 + \sum_{j=1}^{30} \phi_j(\mathbf{x})$$
where $\phi_0 = -8.4447$ is the base expected value across the training background, and $\phi_j(\mathbf{x})$ are feature attributions.  
We verified that across all test archetypes (True Positive, True Negative, False Positive, False Negative), the discrepancy $|	ext{Margin}(\mathbf{x}) - (\phi_0 + \sum \phi_j)|$ was strictly below $10^{-6}$ (floating-point precision limit). The margin is then mapped to probability via the sigmoid function: $P(	ext{Fraud}) = \sigma(	ext{Margin})$.

### Q12: Which features emerged as the primary drivers of fraud?
**Examiner Focus:** Domain feature interpretation.  
**Ground Truth Answer:**  
Across both global importance and local waterfall attributions, five features consistently drive over 80% of fraud risk:
- **$V_{14}$:** Strongest negative deviation indicator (e.g., $V_{14} = -4.28$ adds $+4.12$ log-odds toward fraud).
- **$V_4$:** Strongest positive deviation indicator (e.g., $V_4 = +3.99$ adds $+2.18$ log-odds toward fraud).
- **$V_{12}, V_{10}, V_{17}$:** Secondary structural indicators of compromised accounts.
- **`Amount`:** Moderate positive contributor, typically modulating risk when abnormal transaction values coincide with extreme $V_{14}$ or $V_4$ deviations.

---

## 8. Category 7: Serving Latency & Engineering SLA

### Q13: How did you achieve a 3.85 ms median latency, and what was the penalty of using pandas DataFrames?
**Examiner Focus:** Production engineering optimization.  
**Ground Truth Answer:**  
In our Phase 5 latency benchmark:
- Wrapping transaction vectors in `pandas.DataFrame` introduced a **9.9 ms serialization penalty**, resulting in a total latency of **13.76 ms** (violating the 5 ms SLA).
- By utilizing **pre-allocated C-contiguous NumPy float32 arrays** directly fed into native C++ model and TreeSHAP bindings, we eliminated DataFrame overhead.  
- Final benchmark: XGBoost inference (**1.168 ms**) + TreeSHAP calculation (**2.605 ms**) = **3.850 ms median latency**, comfortably inside our sub-5 ms target.

---

## 9. Category 8: Enterprise Architecture & Security

### Q14: Why did you separate the architecture into Spring Boot and FastAPI instead of using a single framework?
**Examiner Focus:** Microservice design and software engineering best practices.  
**Ground Truth Answer:**  
We adopted a distributed three-tier separation of concerns:
1. **Python FastAPI (Port 8000):** Serves as a specialized ML compute microservice. Python is the industry standard for ML and XAI libraries (scikit-learn, XGBoost, CatBoost, shap), running asynchronous Uvicorn workers.
2. **Java Spring Boot (Port 8080):** Serves as the enterprise application gateway. Java delivers rock-solid enterprise security (Spring Security 6, JWT, BCrypt), schema-controlled relational database persistence (JPA, Hibernate, Flyway migrations), and role-based access control.
3. **React 18 (Port 5173):** Provides an interactive, responsive operations dashboard for fraud analysts and system auditors.

---

## 10. Trap Questions & How to Defend Your Findings

| Trap Question | Common Student Mistake | Winning Defense Grounded in Code & Science |
| :--- | :--- | :--- |
| **"Why isn't your recall 100%? You missed 16 frauds!"** | Apologizing or claiming the model needs more epochs. | *"In fraud detection, achieving 100% recall requires lowering the threshold to 0.01, which flags thousands of innocent customers and halts business operations. Our calibrated model strikes an optimal trade-off with 98.25% precision and 75.68% recall, minimizing both financial loss and customer friction."* |
| **"Why did you build an offline pipeline instead of streaming Kafka?"** | Claiming streaming was too hard. | *"Our primary research objective focused on solving the fundamental algorithmic challenges: class imbalance, model regularization, explainability stability, and inference latency. We verified sub-5 ms latency, proving our pipeline is ready for Kafka streaming integration in future work."* |
| **"Isn't accuracy the standard metric for ML models?"** | Agreeing that accuracy is 99.8%. | *"Accuracy is completely misleading under extreme imbalance. Predicting all transactions as legitimate yields 99.83% accuracy while catching zero frauds. We evaluated PR-AUC, Fraud F1-Score, and Matthews Correlation Coefficient (MCC), which provide unassailable assessments."* |
