# FINGUARD-XAI: FINAL PROJECT PRESENTATION (14 SLIDES)
## B.Tech. Information Technology Project-2 Defense & Submission Guide

**Project Title:** FinGuard-XAI: Explainable Credit Card Fraud Detection Using Hybrid Resampling and Regularized Gradient Boosting  
**Course:** B.Tech. Project-2 (Semester VII / VIII), Department of Information Technology  
**Institution:** Faculty of Technology, Dharmsinh Desai University (DDU), Nadiad, Gujarat, India  
**Student Candidates:**  
- Barai Vraj J. (Student ID: `23ituos006` | Email: `23ituos006@ddu.ac.in`)  
- Jarsaniya Kunj B. (Student ID: `23ituos044` | Email: `23ituos044@ddu.ac.in`)  
**Faculty Project Guide:** Prof. Sandeep R. Suthar (*Assistant Professor, IT Dept, DDU*)  
**Head of Department:** Prof. Dr. V. K. Dabhi (*Professor & Head, IT Dept, DDU*)  
**Presentation Files:**  
- `FINGUARD_XAI_FINAL_PROJECT_PRESENTATION.pptx` (Root Directory)  
- `reports/final/FINGUARD_XAI_FINAL_PROJECT_PRESENTATION.pptx` (Final Reports Directory)  
**Aspect Ratio:** 16:9 Widescreen | **Theme:** Dark Executive Cyber-Finance (`#0B132B`, `#1C2541`, `#38BDF8`, `#2DD4BF`)

---

## Slide 1: Title Slide
### Visual Layout
- **Top Banner:** `DEPARTMENT OF INFORMATION TECHNOLOGY | DHARMSINH DESAI UNIVERSITY, NADIAD`
- **Main Heading:** **FinGuard-XAI** (40pt, Sky Blue Accent)
- **Subheading:** Explainable Credit Card Fraud Detection Using Hybrid Resampling and Regularized Gradient Boosting (20pt, White)
- **Academic Context:** B.Tech. Information Technology Project-2 Dissertation Defense | Academic Year 2025–2026
- **Left Card (Candidates):**
  - Barai Vraj M. (ID: `23ituos006`)
  - Jarsaniya Kunj M. (ID: `23ituos044`)
  - B.Tech. Semester-VII / VIII (Information Technology)
- **Right Card (Mentorship):**
  - Project Guide: Prof. Sandeep R. Suthar (*Assistant Professor*)
  - Head of Department: Prof. Dr. V. K. Dabhi (*Professor & Head*)
  - Faculty of Technology, Dharmsinh Desai University, Nadiad
- **Bottom Footer:** November 2025 | DDU Faculty of Technology | Project-2 Examination

### Speaker Notes & Defense Dialogue
> *"Respected examiners, guide Prof. Sandeep R. Suthar, and faculty members: Good morning. Today, we present our B.Tech Information Technology Project-2 dissertation titled **FinGuard-XAI: Explainable Credit Card Fraud Detection Using Hybrid Resampling and Regularized Gradient Boosting**. This project delivers a production-grade, mathematically verified fraud detection architecture that simultaneously solves extreme class imbalance, regulatory explainability, and real-time sub-5 millisecond payment serving constraints."*

---

## Slide 2: Problem Definition & Industrial Context
### Visual Layout
- **Badge:** `01 | PROBLEM DEFINITION`
- **Header:** The Trilemma in Financial Fraud Detection
- **Three Pillar Cards:**
  1. **Extreme Class Imbalance (Data Challenge):**
     - Benchmark ULB dataset: Only 492 fraud cases in 284,807 transactions (0.1725% prevalence).
     - Naive majority baseline achieves 99.83% accuracy but 0% fraud utility.
     - Mandates evaluation via PR-AUC, Recall, and Fraud F1-Score.
     - Asymmetric costs: Missed fraud (chargeback liability) vs. false alarms (customer friction).
  2. **The "Black-Box" Dilemma (Regulatory Requirement):**
     - Non-linear deep models and boosted ensembles function as uninspectable black boxes.
     - Adverse action mandates (FCRA, EU GDPR Art. 22) legally require principal decision rationales.
     - Fraud triage teams receive hundreds of daily alerts requiring immediate feature-level explanations.
  3. **Strict Payment Authorization Latency (Engineering SLA):**
     - Card networks (Visa, Mastercard, RuPay) require round-trip authorization under 100 ms.
     - Internal fraud scoring engine allocated a strict window of < 5 to 10 ms.
     - Model-agnostic explainers (Kernel SHAP, LIME) take 380+ ms, halting real-time card authorization.

### Speaker Notes & Defense Dialogue
> *"Credit card fraud detection is governed by a fundamental trilemma. First, extreme skew: with less than 2 fraud transactions per 1,000, accuracy is completely deceptive. Second, the black-box dilemma: consumer protection laws strictly mandate adverse action explanations when cards are declined. Third, real-time latency: payment gateways budget less than 10 milliseconds for internal risk scoring. Existing research typically sacrifices one of these dimensions. FinGuard-XAI is engineered to conquer all three simultaneously."*

---

## Slide 3: Literature Review & Identified Research Gaps
### Visual Layout
- **Badge:** `02 | LITERATURE REVIEW`
- **Header:** Critical Research Gaps Identified Across 15 Studies (2023–2026)
- **Four Research Gap Cards:**
  1. **Gap 1: Interpretability vs. Predictive Performance:** High-performing GNNs and sequential deep models lack instance-level explainability. Where XAI is applied, it is decoupled from high-throughput architectures.
  2. **Gap 2: The Resampling-Explanation Interaction:** Prior literature applies plain SMOTE or GAN oversampling, pushing training data to 50:50. This distorts Bayesian priors, causing catastrophic precision collapse at standard thresholds.
  3. **Gap 3: Missing Deployment Latency Benchmarks:** Studies focus on offline test metrics without measuring per-transaction latency, P95 latency, or memory footprints under realistic payment serving conditions.
  4. **Gap 4: Instability of Perturbation Explanations:** Local perturbation explainers (LIME) exhibit high variance and diverge from global SHAP drivers under cardholder noise.

### Speaker Notes & Defense Dialogue
> *"We surveyed fifteen recent peer-reviewed studies across IEEE, Springer, and Elsevier from 2023 to 2026. From this comparative taxonomy, we formulated four critical gaps: the disconnection between transaction-level XAI and throughput, the unstudied distortion of Bayesian priors caused by synthetic oversampling, the total absence of real-time latency benchmarks, and the instability of perturbation surrogates like LIME. Our methodology directly targets these four identified gaps."*

---

## Slide 4: Research Objectives & Scope
### Visual Layout
- **Badge:** `03 | RESEARCH OBJECTIVES`
- **Header:** FinGuard-XAI Scientific & Engineering Objectives
- **Six Target Cards:**
  - **Target 1 (Leakage-Safe Preprocessing):** Train-only RobustScaler (Amount) and StandardScaler (Time) on stratified 70/15/15 partitions, guaranteeing zero data leakage.
  - **Target 2 (Resolve Resampling Paradox):** Implement SMOTE-Tomek hybrid resampling and establish validation threshold calibration as the mathematical remedy for precision collapse.
  - **Target 3 (Multi-Model GBDT Benchmarking):** Train, tune, and evaluate CatBoost, XGBoost, and LightGBM against neural baselines (Multi-Layer Perceptron).
  - **Target 4 (Sub-5 ms Serving Architecture):** Achieve sub-5 ms median latency for combined prediction and explanation via pre-allocated NumPy buffers.
  - **Target 5 (Exact Additive TreeSHAP):** Integrate polynomial TreeSHAP in margin log-odds space and prove exact additive consistency (|Margin - Sum(phi_i)| < 1e-6).
  - **Target 6 (Full-Stack Enterprise Deployment):** Deliver a three-tier platform with FastAPI, Spring Boot 3.3.4 (JWT RBAC), PostgreSQL 18 persistence, React 19 UI, and 211 passing tests.

### Speaker Notes & Defense Dialogue
> *"Our project was governed by six concrete, measurable objectives. We did not stop at training a model in a notebook; we enforced strict zero-leakage protocols, resolved the mathematical resampling paradox, proved exact Shapley conservation, met the sub-5 millisecond payment SLA, and built a fully functional enterprise web application backed by 211 automated tests."*

---

## Slide 5: System Architecture & Data Flow
### Visual Layout
- **Badge:** `04 | SYSTEM ARCHITECTURE`
- **Header:** Distributed Three-Tier Enterprise Platform
- **Three Architectural Cards:**
  1. **Tier 1: Presentation Tier (React 19, Port 5173):**
     - Single Page Application built with Vite, Tailwind CSS, and Lucide icons.
     - Live payment transaction simulator, SVG fraud risk gauge (0–100%), interactive waterfall charts.
     - Paginated transaction audit table with feature snapshot inspection.
  2. **Tier 2: Gateway & Persistence Tier (Spring Boot 3.3.4, Java 21, Port 8080):**
     - Spring Security 6.3 with stateless JWT bearer tokens and BCrypt password encryption.
     - Role-Based Access Control: ADMIN, ANALYST, and AUDITOR personas.
     - PostgreSQL 18 relational persistence with Flyway migrations (V1 audits, V2 users).
     - Jackson JavaTimeModule registration and HTTP 503 circuit-breaker fallback.
  3. **Tier 3: ML & Explainability Microservice (FastAPI, Python 3.13, Port 8000):**
     - Asynchronous Uvicorn engine with singleton in-memory ModelRegistry cache.
     - Leakage-safe frozen scaler transformations.
     - High-speed vectorized NumPy serving path executing native C++ GBDT inference and TreeSHAP.

### Speaker Notes & Defense Dialogue
> *"We architected FinGuard-XAI as a distributed three-tier enterprise microservices platform. The browser communicates with a Spring Boot gateway over authenticated REST endpoints. Spring Boot manages enterprise security, JWT tokens, RBAC roles, and PostgreSQL audit persistence. High-performance machine-learning compute is isolated inside an asynchronous Python FastAPI microservice that keeps frozen preprocessors and model binaries pre-warmed in memory."*

---

## Slide 6: Zero-Leakage Preprocessing & Feature Scaling
### Visual Layout
- **Badge:** `05 | DATA ENGINEERING`
- **Header:** Zero-Leakage Preprocessing & Outlier-Robust Scaling
- **Left Card (Stratified Partitioning):**
  - Benchmark Dataset: ULB European Cardholders (284,807 rows, 30 coordinates).
  - 70% Training Split: 199,364 rows (344 fraud, 0.1725%).
  - 15% Validation Split: 42,721 rows (74 fraud, 0.1732%).
  - 15% Test Split (Sequestered): 42,722 rows (74 fraud, 0.1732%).
  - Zero index overlap confirmed across all partitions via automated tests.
- **Right Card (Feature Scaling):**
  - **Amount (RobustScaler):** Median = €22.00, IQR = €71.83. Formula: x_scaled = (x - 22.0) / 71.83. Completely immune to extreme €25,691 outliers!
  - **Time (StandardScaler):** Mean = 94,898.21s, Std = 47,489.81s across two 24-hour cycles. Formula: z = (x - mean) / std.
  - **Zero Leakage Rule:** Scalers fitted strictly on the 70% training split. Frozen scaler artifacts serialized to `.joblib` files.

### Speaker Notes & Defense Dialogue
> *"Data leakage is a fatal flaw in published fraud detection literature (Hayat & Magnier, 2025). If you scale data before splitting, test statistics leak into the training process. In FinGuard-XAI, we split the 284,807 transactions before applying any transformation. Amount has massive positive outliers up to €25,691, so standard z-score scaling would squash 99% of normal transactions into zero. RobustScaler uses the median and interquartile range (71.83), making it completely resistant to extreme values."*

---

## Slide 7: Resampling Investigation & The SMOTE Paradox
### Visual Layout
- **Badge:** `06 | RESAMPLING ANALYSIS`
- **Header:** The SMOTE Precision Collapse Paradox (Phase 3 Results)
- **Data Table:**
  - Baseline XGBoost (T=0.50): 96.43% Precision | 72.97% Recall | 0.8308 F1 | **2 FP** | 0.8204 PR-AUC
  - XGBoost + SMOTE-Tomek (T=0.50): 25.73% Precision | 83.78% Recall | 0.3937 F1 | **179 FP (+177)** | 0.7949 PR-AUC
  - SMOTE-Tomek Calibrated ($T^*=0.9605$): **82.61% Precision** | 77.03% Recall | 0.7972 F1 | **12 FP** | 0.7949 PR-AUC
  - Baseline Calibrated ($T^*=0.1725$): **93.55% Precision** | **78.38% Recall** | **0.8529 F1** | **4 FP** | **0.8204 PR-AUC**
- **Bottom Left Card (Paradox Mechanics):** SMOTE synthesizes 198,676 fraud instances, creating a 50:50 training distribution. The model shifts its prior probability to 50%. At default T=0.50, it flags minor anomalies, creating 179 false alarms!
- **Bottom Right Card (Calibration Remedy):** Sweeping thresholds on validation data yields $T^* = 0.9605$, compensating for the prior shift and recovering precision to 82.61%. However, natural training without resampling achieved superior F1 (0.8529).

### Speaker Notes & Defense Dialogue
> *"This slide highlights one of our most important scientific findings: the **SMOTE Precision Collapse Paradox**. When researchers blindly apply SMOTE, they force the model to learn a 50% prior probability of fraud. In reality, fraud prevalence is 0.17%. At the default threshold of 0.50, false positives explode from 2 to 179, collapsing precision to 25.73%! By calibrating the decision threshold to 0.9605 on validation data, we realign the boundary with real-world priors, restoring precision to 82.61%. However, baseline training without synthetic oversampling achieved even higher F1 (0.8529) without 800 seconds of resampling overhead."*

---

## Slide 8: Multi-Model Competitive Benchmarking
### Visual Layout
- **Badge:** `07 | MODEL BENCHMARKING`
- **Header:** CatBoost Champion: 98.25% Precision with 1 False Positive
- **Leaderboard Table (Untouched Test Set: 42,722 rows, 74 frauds):**
  - **CatBoost (Champion):** $T^*=0.5468$ | **98.25% Prec** | 75.68% Rec | **0.8550 F1** | **0.8621 MCC** | **1 FP** | 18 FN
  - **Baseline XGBoost:** $T^*=0.1725$ | 93.55% Prec | **78.38% Rec** | 0.8529 F1 | 0.8561 MCC | 4 FP | **16 FN**
  - **Scikit-Learn MLP (Neural):** $T^*=0.8176$ | 84.13% Prec | 71.62% Rec | 0.7737 F1 | 0.7759 MCC | 10 FP | 21 FN
  - **LightGBM (Leaf-Wise):** $T^*=0.9752$ | 43.56% Prec | 59.46% Rec | 0.5029 F1 | 0.5080 MCC | 57 FP | 30 FN
- **Bottom Left Card (Why CatBoost Won):** CatBoost constructs symmetric (oblivious) decision trees evaluating identical split criteria across all nodes at depth d. This architectural regularization prevents leaf fragmentation on imbalanced fraud samples.
- **Bottom Right Card (XGBoost Recall Strength):** XGBoost intercepted 58 out of 74 frauds (78.38% recall) with 93.55% precision. Both CatBoost and XGBoost are persisted in the model registry.

### Speaker Notes & Defense Dialogue
> *"On the untouched imbalanced test set, CatBoost emerged as the clear champion. CatBoost produced only **1 False Positive across 42,647 legitimate transactions**, achieving **98.25% precision**, **0.8550 F1**, and **0.8621 MCC**. Why? CatBoost uses oblivious symmetric trees: it evaluates the exact same split criterion across all nodes at a given depth. On extreme class imbalance, leaf-wise trees (like LightGBM) overfit by isolating individual frauds into tiny leaves. CatBoost's symmetric structure acts as a structural regularizer."*

---

## Slide 9: Real-Time Explainability: Exact TreeSHAP in Margin Space
### Visual Layout
- **Badge:** `08 | EXPLAINABLE AI`
- **Header:** Exact Additive TreeSHAP in Log-Odds Margin Space
- **Left Column Card (Mathematical Rigor):**
  - Exact polynomial time $\mathcal{O}(T \cdot L \cdot D^2)$ executes in 2.6 ms (vs $2^{30}$ exponential time for Kernel SHAP).
  - Background base prior value: $\phi_0 = -8.4447$ log-odds (0.0215% prior).
  - Additive Decomposition: $\text{Margin}(\mathbf{x}) = \phi_0 + \sum_{j=1}^{30} \phi_j(\mathbf{x})$, where $P(\text{Fraud}) = \sigma(\text{Margin})$.
  - Mathematical Additive Proof ($\Delta < 10^{-6}$):
    - True Positive (Row 987): Margin = +4.2346 | Discrepancy $\Delta = 4.77 \times 10^{-7}$
    - True Negative (Row 0): Margin = -11.5031 | Discrepancy $\Delta = 9.54 \times 10^{-7}$
    - False Positive (Row 30511): Margin = +0.9567 | Discrepancy $\Delta = 2.38 \times 10^{-7}$
  - Dominant Fraud Drivers: $V_{14}, V_4, V_{12}, V_{10}, V_{17}$ drive over 80% of fraud risk.
- **Right Column:** Embedded high-resolution waterfall attribution figure (`local_shap_true_positive.png`).

### Speaker Notes & Defense Dialogue
> *"For explainability, we deployed TreeSHAP operating in raw model margin space. Margin space is the log-odds of fraud. We mathematically proved the local efficiency property: the sum of the 30 Shapley feature attributions plus the background prior (-8.4447) equals the exact raw model margin to within $10^{-6}$ floating-point precision across all transaction archetypes. Feature V14 was the dominant negative driver, while V4 was the primary positive driver."*

---

## Slide 10: Real-Time Serving Latency Benchmark (<5 ms SLA)
### Visual Layout
- **Badge:** `09 | SERVING LATENCY`
- **Header:** Sub-5 ms Payment SLA Achieved on Vectorized NumPy Buffers
- **Left Table (100-Iteration Latency Distribution):**
  - XGBoost Inference (NumPy): **1.168 ms median** | 1.487 ms P95 | **PASSED**
  - TreeSHAP Attributions (NumPy): **2.605 ms median** | 3.433 ms P95 | **PASSED**
  - **Combined Serving Path (NumPy):** **3.850 ms median** | **4.526 ms P95** | **PASSED (<5 ms SLA)**
  - Combined (pandas DataFrame): 13.758 ms median | 14.705 ms P95 | **FAILED (+9.9 ms Penalty)**
  - LIME Local Explainer (500 samples): 381.899 ms median | 435.152 ms P95 | **FAILED (100x Slower)**
- **Right Side:** Embedded latency distribution chart (`latency_benchmark_comparison.png`).
- **Bottom Callout Card:**
  - *The pandas Overhead Discovery:* Wrapping input vectors in `pandas.DataFrame` objects introduced 9.9 ms of serialization overhead, violating the 5 ms SLA. Enforcing pre-allocated C-contiguous float32 NumPy arrays eliminated this bottleneck.
  - *LIME Infeasibility:* LIME required 381.9 ms, confirming it is suitable solely for offline investigations, whereas TreeSHAP easily satisfies inline card authorization.

### Speaker Notes & Defense Dialogue
> *"Card networks mandate that fraud scoring and decisioning complete within milliseconds. In our 100-iteration benchmark on pre-allocated NumPy buffers, Baseline XGBoost executed inference in **1.168 ms** and exact TreeSHAP attribution in **2.605 ms**, yielding a combined serving latency of **3.850 ms median** and **4.526 ms P95**. This comfortably satisfies our sub-5 ms payment SLA. Furthermore, we discovered that wrapping features in pandas DataFrames adds a 9.9 ms penalty, proving why vectorized NumPy serving is mandatory in high-frequency payment gateways."*

---

## Slide 11: Explanation Stability & Perturbation Sensitivity
### Visual Layout
- **Badge:** `10 | EXPLANATION STABILITY`
- **Header:** Attribution Stability Under Gaussian Noise Perturbations
- **Data Table (2% Gaussian Jitter Test):**
  - **TreeSHAP (Exact Polynomial):** Mean Spearman Correlation = **0.9647 (Near-Perfect)** | Top-5 Feature Overlap = **95.0%** | Repeatability = **100.0%**
  - **LIME (Local Surrogate):** Mean Spearman Correlation = **0.6120 (Moderate)** | Top-5 Feature Overlap = **50.0%** | Repeatability = **20.0%**
- **Left Card (TreeSHAP Robustness):** TreeSHAP exhibits smooth, invariant feature attribution. Minor behavioral cardholder variations do not randomly flip explanation rankings, providing reliable evidence for banking compliance audits.
- **Right Card (LIME Instability):** LIME relies on stochastic neighborhood sampling and feature bin discretization. Small perturbations cause dominant features near bin cut-offs to oscillate wildly, resulting in poor repeatability.

### Speaker Notes & Defense Dialogue
> *"To address Gap 4, we evaluated explanation stability under 2% Gaussian noise jitter. TreeSHAP achieved a near-perfect Spearman rank correlation of **0.9647** and **95% top-5 feature overlap** with **100% repeatability**. By contrast, LIME achieved only 0.6120 rank correlation and 50% overlap. Because LIME relies on stochastic perturbation and histogram discretization, features near bin boundaries oscillate wildly. TreeSHAP is mathematically stable and audit-ready."*

---

## Slide 12: Enterprise Full-Stack Integration & Security
### Visual Layout
- **Badge:** `11 | ENTERPRISE INTEGRATION`
- **Header:** Production-Hardened Spring Boot & React Operations Stack
- **Four Architectural Cards:**
  1. **Spring Security 6.3 & RBAC:** Stateless JWT HMAC bearer tokens (24h lifespan), BCrypt password hashing (work factor 10). Gated roles: ADMIN, ANALYST, and AUDITOR.
  2. **PostgreSQL 18 Persistence:** Flyway schema migrations (V1 audits, V2 users). Immutable transactional audit records persisted for historical compliance.
  3. **Instant Serialization Fix:** Registered Jackson `JavaTimeModule` with `ObjectMapper`, resolving ISO-8601 timestamp serialization in paginated audit queries.
  4. **React 19 Operations Dashboard:** Modern Vite and Tailwind CSS interface featuring a custom transaction simulator, dynamic risk gauge, and feature snapshot inspection modal.

### Speaker Notes & Defense Dialogue
> *"We brought this research into enterprise reality by deploying a full-stack banking platform. The backend gateway runs Spring Boot 3.3.4 with Spring Security 6.3, providing cryptographically signed JWT authentication and role-based access control. All transactions are permanently audited in PostgreSQL 18 via Flyway database migrations. The frontend provides fraud analysts with an interactive operations dashboard."*

---

## Slide 13: Quality Assurance: Multi-Tier Test Suite
### Visual Layout
- **Badge:** `12 | QUALITY ASSURANCE`
- **Header:** Multi-Tier Automated Test Suite: 211 Tests Passing (100% Green)
- **Three Layer Cards:**
  - **Python ML Microservice (`ml-service/tests/`):** 70 Passing Tests (11.46s runtime). Covers split integrity, frozen scalers, model trainers, TreeSHAP conservation, and FastAPI routes.
  - **Spring Boot Gateway (`backend/src/test/`):** 104 Passing Tests (49.12s runtime). Covers SecurityConfig, JWT tokens, RBAC roles, RestClient, JPA persistence, and input validation.
  - **React Frontend (`frontend/src/test/`):** 37 Passing Tests (9.20s runtime). Covers component mounting, role gating, form validation, modal state transitions, and async handlers.
- **Grand Total Banner:** **211 AUTOMATED TESTS PASSING ACROSS REPOSITORY (0 FAILURES, 0 ERRORS).**
- *Verified Guarantees:* Zero statistical data leakage, floating-point additive conservation ($\Delta < 10^{-6}$), and verified production stability.

### Speaker Notes & Defense Dialogue
> *"To ensure engineering rigor, we developed a comprehensive automated test suite. Across the three tiers, **211 automated tests are passing with zero failures and zero errors**: 70 tests in Python, 104 tests in Java Spring Boot, and 37 tests in React Vitest. Our tests verify everything from zero data leakage and scaler parameter freezing to JWT token expiration and modal UI state transitions."*

---

## Slide 14: Conclusions, Contributions & Future Work
### Visual Layout
- **Badge:** `13 | CONCLUSIONS & FUTURE SCOPE`
- **Header:** Summary of Contributions & Academic Milestones
- **Three Summary Pillars:**
  1. **Core Contributions Completed:**
     - Solved the SMOTE precision collapse paradox via validation threshold calibration.
     - Proved CatBoost champion performance (98.25% precision with only 1 FP across 42,647 transactions).
     - Achieved sub-5 ms payment authorization SLA (3.850 ms median) on vectorized NumPy buffers.
     - Verified exact TreeSHAP additive conservation ($\Delta < 10^{-6}$) in margin log-odds space.
  2. **Technical Boundaries:**
     - Evaluated on a static 2-day benchmark dataset; does not capture live streaming fraud adaptation.
     - Anonymized PCA features lack semantic merchant tags, limiting business rule mapping.
  3. **Future Research Roadmap:**
     - Apache Kafka and Flink streaming ingestion for continuous transaction stream scoring.
     - Kolmogorov-Smirnov drift monitors for automated concept drift detection and retraining triggers.
     - Automated tri-state decision routing: Auto-Approve ($P < 0.10$), Review ($0.10 \le P \le 0.54$), Auto-Decline ($P > 0.54$).
- **Closing Banner:** *Thank You! Questions & Discussion.*

### Speaker Notes & Defense Dialogue
> *"In conclusion, FinGuard-XAI proves that high-performance fraud detection, regulatory explainability, and ultra-low latency are not mutually exclusive. We resolved the SMOTE precision paradox, achieved 98.25% precision with CatBoost, proved TreeSHAP additive efficiency, met the sub-5 ms payment SLA, and built an enterprise platform backed by 211 passing tests. In future work, we plan to extend this architecture with Apache Kafka streaming ingestion and automated drift-triggered retraining. Thank you, and we welcome your questions."*

---

## Presentation Checklist for Submission

1. **PowerPoint File:** Open and verify `FINGUARD_XAI_FINAL_PROJECT_PRESENTATION.pptx` in Microsoft PowerPoint or Google Slides.
2. **Aspect Ratio:** Confirm 16:9 widescreen layout fits projection screens.
3. **Embedded Plots:** Confirm that Figures (TreeSHAP waterfall on Slide 9 and Latency Benchmark on Slide 10) render with crisp resolution.
4. **Candidate Details:** Ensure roll numbers (`23ituos006`, `23ituos044`) and guide names are displayed correctly on Slide 1.
5. **Rehearsal Timing:** Practice delivery using the provided speaker notes; target 12–15 minutes total presentation time, leaving 5–10 minutes for examiner Q&A.
