# FINGUARD-XAI: END-TO-END PROJECT FLOW & SYSTEM ARCHITECTURE SPECIFICATION

**Project Title:** FinGuard-XAI: Explainable Credit Card Fraud Detection Using Hybrid Resampling and Regularized Gradient Boosting  
**Institutional Affiliation:** Department of Information Technology, Dharmsinh Desai University (DDU), Nadiad  
**Authors / Candidates:** Vraj Barai (23ituos006), Kunj Jarsaniya (23ituos044)  
**Faculty Project Guide:** Prof. Sandeep R. Suthar  
**Date of Specification:** November 2025 / Academic Year 2025–2026  

---

## 1. High-Level System Architecture Overview

FinGuard-XAI is architected as an enterprise-grade, distributed, three-tier microservices platform. The system decouples the high-performance Python machine learning and explainability microservice from the mission-critical Java Spring Boot business logic, transaction persistence, and authorization gateway.

```mermaid
graph TB
    subgraph Client_Layer ["Client & Presentation Tier (Port 5173)"]
        UI["React 18 Single Page Application<br/>(Vite + Tailwind CSS + Lucide Icons)"]
        State["Client State & AuthContext<br/>(JWT in Memory / LocalStorage)"]
        Charts["Visualization Engine<br/>(Waterfall Attribution & Risk Gauges)"]
    end

    subgraph Gateway_Layer ["Application & Security Gateway Tier (Port 8080)"]
        Security["Spring Security 6.3<br/>(JWT Filter, BCrypt, RBAC Evaluator)"]
        Gateway["TransactionController & AuthController<br/>(Spring Boot 3.3.4 RestController)"]
        Client["MLServiceClient<br/>(Spring 6 HTTP Interfaces / RestClient)"]
        Service["Audit & User Management Services"]
    end

    subgraph Data_Layer ["Enterprise Persistence Tier (Port 5432)"]
        DB[(PostgreSQL 18 Database)]
        Flyway["Flyway Migration Engine<br/>(V1 Schema & V2 Users)"]
        AuditTable[("transaction_audits Table")]
        UserTable[("app_users Table")]
    end

    subgraph ML_Layer ["Machine Learning & XAI Microservice Tier (Port 8000)"]
        FastAPI["FastAPI High-Performance Engine<br/>(Uvicorn ASGI Worker)"]
        Registry["ModelRegistry & PreprocessorRegistry<br/>(In-Memory Singleton Cache)"]
        PredictEng["Gradient Boosted Inference Engine<br/>(XGBoost, CatBoost, LightGBM, MLP)"]
        XAI["Real-Time Explainability Engine<br/>(TreeSHAP & LIME Surrogates)"]
        Artifacts[("Serialized Artifacts (.joblib, .json)<br/>Pre-computed Scalers & Optimal Thresholds")]
    end

    UI -->|HTTP / REST (JWT Bearer)| Security
    Security --> Gateway
    Gateway --> Service
    Service --> Client
    Service --> AuditTable
    Gateway --> UserTable
    DB --- Flyway
    Client -->|HTTP / JSON (Internal Service Network)| FastAPI
    FastAPI --> Registry
    Registry --> PredictEng
    Registry --> XAI
    PredictEng --> Artifacts
    XAI --> Artifacts
```

---

## 2. Complete Offline Training Pipeline

The offline training lifecycle executes non-destructively to produce production-ready, leak-free model artifacts, preprocessors, and calibrated thresholds.

```mermaid
flowchart TD
    RawCSV["data/raw/creditcard.csv<br/>(284,807 Rows x 31 Columns)"] --> Verifier["DatasetVerifier<br/>(SHA-256 Checksum, Zero-Null Assertion)"]
    Verifier --> Splitter["Stratified Splitter (Seed: 42)<br/>(70% Train, 15% Val, 15% Test)"]

    Splitter --> TrainSplit["train.csv (199,364 rows, 344 fraud)"]
    Splitter --> ValSplit["val.csv (42,721 rows, 74 fraud)"]
    Splitter --> TestSplit["test.csv (42,722 rows, 74 fraud)"]

    TrainSplit --> PreprocFit["Fit RobustScaler on 'Amount'<br/>Fit StandardScaler on 'Time'<br/>(STRICTLY FIT ON TRAIN ONLY)"]

    PreprocFit --> AmountArtifact["artifacts/preprocessing/amount_scaler.joblib"]
    PreprocFit --> TimeArtifact["artifacts/preprocessing/time_scaler.joblib"]

    PreprocFit --> TransformTrain["Transform Train Split"]
    PreprocFit --> TransformVal["Transform Val Split (Using Train Scalers)"]
    PreprocFit --> TransformTest["Transform Test Split (Using Train Scalers)"]

    TransformTrain --> TrainScaled["data/processed/preprocessed/train.csv"]
    TransformVal --> ValScaled["data/processed/preprocessed/val.csv"]
    TransformTest --> TestScaled["data/processed/preprocessed/test.csv"]

    TrainScaled --> TrainBranch{"Experiment Mode"}

    TrainBranch -->|Phase 3 Resampling| SMOTE["SMOTE-Tomek Resampling Engine<br/>(Synthesize to 199,020 frauds, prune Tomek links)"]
    TrainBranch -->|Phase 4 Multi-Model| TrainEngines["Train GBDT Ensembles<br/>(XGBoost, CatBoost, LightGBM, MLP)"]

    SMOTE --> TrainSMOTEModel["Train Resampled XGBoost"]

    TrainEngines --> ValSweep["Validation Set Threshold Sweeping<br/>(200 Threshold Points in [0.01, 0.99])"]
    TrainSMOTEModel --> ValSweep

    ValSweep --> Calibrate["Determine Optimal Threshold T*<br/>(Maximize Validation Fraud F1-Score)"]

    Calibrate --> ThresholdArtifacts["artifacts/models/phase4/*_metadata.json<br/>(Save Calibrated T* and Metrics)"]
    Calibrate --> TestEval["Blind Evaluation on Untouched Test Split<br/>(Compute PR-AUC, F1, Recall, Precision, MCC)"]

    TestEval --> EvalReports["reports/phase4/model_comparison.json<br/>reports/phase4/evaluation_summary.md"]
```

### Preprocessing Execution Details:
1. **Amount Scaling:** Handled by `RobustScaler(with_centering=True, with_scaling=True)`.
   - $	ext{Center} = 	ext{Median}(	ext{Amount}_{	ext{train}}) = 22.0$
   - $	ext{Scale} = 	ext{IQR}(	ext{Amount}_{	ext{train}}) = Q_3 - Q_1 = 77.05 - 5.22 = 71.83$
   - Equation: $x_{	ext{scaled}} = rac{x - 22.0}{71.83}$
2. **Time Scaling:** Handled by `StandardScaler(with_mean=True, with_std=True)`.
   - $	ext{Mean}(	ext{Time}_{	ext{train}}) = 94,898.21 	ext{ seconds}$
   - $	ext{Std}(	ext{Time}_{	ext{train}}) = 47,489.81 	ext{ seconds}$
   - Equation: $x_{	ext{scaled}} = rac{x - 94,898.21}{47,489.81}$

---

## 3. Real-Time Online Prediction Pipeline

The online transaction inference path executes under strict sub-5 ms payment SLA requirements:

```mermaid
flowchart LR
    Client["Client Request<br/>(POST /api/predict)"] --> SBFilter["Spring Security<br/>(Verify JWT & ANALYST/ADMIN Role)"]
    SBFilter --> SBController["TransactionController<br/>(Validate DTO Fields)"]
    SBController --> SBRest["MLServiceClient<br/>(RestClient HTTP Call)"]
    SBRest --> FAEndpoint["FastAPI /predict Endpoint<br/>(Pydantic TransactionRequest Validation)"]
    FAEndpoint --> Preproc["PreprocessorRegistry<br/>(Scale Amount & Time via Frozen Scalers)"]
    Preproc --> NumpyConv["Vectorization<br/>(Format as 1x30 Pre-allocated float32 NumPy Array)"]
    NumpyConv --> ModelInference["ModelRegistry<br/>(Execute Native C++ predict_proba)"]
    ModelInference --> Decision["Threshold Evaluator<br/>(Compare Fraud Probability with Calibrated T*)"]
    Decision --> FAResponse["FastAPI JSON Response<br/>(is_fraud, probability, threshold, latency_ms)"]
    FAResponse --> SBService["AuditPersistenceService<br/>(Save to PostgreSQL transaction_audits Table)"]
    SBService --> ClientResponse["Client HTTP 200 OK<br/>(Render Decision & Risk Gauge)"]
```

---

## 4. Real-Time TreeSHAP & LIME Explanation Pipeline

When an investigator flags or inspects a transaction, the explainability pipeline produces mathematically rigorous attribution breakdowns:

```mermaid
flowchart TD
    Req["Explanation Request<br/>(POST /api/explain/shap)"] --> Auth["Spring Security Authentication<br/>(AUDITOR / ANALYST / ADMIN)"]
    Auth --> Forward["Forward to FastAPI /explain/shap"]
    Forward --> Vector["Construct 1x30 Feature Vector<br/>(V1...V28, Scaled Time, Scaled Amount)"]
    
    Vector --> ModelBranch{"Requested Model Type"}
    
    ModelBranch -->|XGBoost / CatBoost / LightGBM| TreeSHAP["TreeSHAP Explainer<br/>(shap.TreeExplainer on Model Binary)"]
    ModelBranch -->|MLP (Neural Net)| Error400["HTTP 400 Bad Request<br/>('MLP does not support TreeSHAP. Use tree models or LIME.')"]
    
    TreeSHAP --> OutputSpace["Compute Raw Margin Attributions<br/>Margin(x) = BaseValue + Sum(ShapleyValues)"]
    OutputSpace --> VerifyAdditive["Verify Additive Consistency<br/>| Margin(x) - Sum(phi_i) | < 1e-6"]
    
    VerifyAdditive --> FormatPayload["Format Explanation JSON<br/>- Base Value: -8.4447 log-odds<br/>- Feature Attributions: Top Drivers Ranked<br/>- Direction: Risk-Elevating (+) vs Risk-Mitigating (-)"]
    
    FormatPayload --> FrontEnd["React UI Waterfall Chart<br/>(Render Horizontal Diverging Bars)"]
```

---

## 5. End-to-End Sequence Diagram

The complete runtime sequence illustrating an end-to-end payment authorization, database persistence, and investigator XAI audit:

```mermaid
sequenceDiagram
    autonumber
    actor Analyst as Fraud Analyst
    participant Frontend as React SPA (Port 5173)
    participant Gateway as Spring Boot Gateway (Port 8080)
    participant Database as PostgreSQL (Port 5432)
    participant MLService as FastAPI ML Engine (Port 8000)

    Note over Analyst,Frontend: Step 1: Authentication & Form Entry
    Analyst->>Frontend: Enter Credentials & Sign In
    Frontend->>Gateway: POST /api/auth/login {username, password}
    Gateway->>Gateway: Authenticate via BCrypt & Issue JWT
    Gateway-->>Frontend: HTTP 200 OK {token, role, username}
    
    Note over Analyst,Frontend: Step 2: Transaction Scoring
    Analyst->>Frontend: Submit Transaction Form (30 Features)
    Frontend->>Gateway: POST /api/predict (Authorization: Bearer JWT)
    Gateway->>Gateway: Check Role (ADMIN or ANALYST permitted)
    Gateway->>MLService: POST /predict (Forward JSON payload)
    MLService->>MLService: Transform Scalers & Run predict_proba()
    MLService->>MLService: Compare Probability with Calibrated T*
    MLService-->>Gateway: HTTP 200 OK {is_fraud: true, probability: 0.9857, latency_ms: 3.2}
    
    Note over Gateway,Database: Step 3: Transaction Audit Persistence
    Gateway->>Database: INSERT INTO transaction_audits (tx_id, amount, is_fraud, prob, timestamp)
    Database-->>Gateway: Row Committed (ID: tx_987213)
    Gateway-->>Frontend: HTTP 200 OK (TransactionAnalysisResponseDto)
    Frontend->>Analyst: Render Red Alert Card & Fraud Risk Gauge (98.57%)

    Note over Analyst,Frontend: Step 4: Explainability Audit
    Analyst->>Frontend: Click 'Generate TreeSHAP Explanation'
    Frontend->>Gateway: POST /api/explain/shap {transaction_id, model_name: 'xgboost'}
    Gateway->>MLService: POST /explain/shap
    MLService->>MLService: Compute TreeSHAP Margins on Model (2.6 ms)
    MLService-->>Gateway: HTTP 200 OK {base_value: -8.44, attributions: {V14: +4.12, V4: +2.18...}}
    Gateway-->>Frontend: HTTP 200 OK (ShapExplanationResponseDto)
    Frontend->>Analyst: Render Interactive Diverging Waterfall Chart
```

---

## 6. Input/Output Data Contracts & Payloads

### A. Prediction Request Payload (`POST /api/predict`)
```json
{
  "transaction_id": "tx_20261011_001",
  "model_name": "xgboost",
  "time": 406.0,
  "amount": 269.0,
  "v1": -2.3122,
  "v2": 1.9519,
  "v3": -1.6098,
  "v4": 3.9979,
  "v5": -0.5221,
  "v6": -1.4265,
  "v7": -2.5373,
  "v8": 1.3916,
  "v9": -2.7700,
  "v10": -2.7722,
  "v11": 3.2020,
  "v12": -2.8999,
  "v13": -0.5952,
  "v14": -4.2892,
  "v15": 0.3897,
  "v16": -1.1407,
  "v17": -2.8300,
  "v18": -0.0168,
  "v19": 0.4169,
  "v20": 0.1269,
  "v21": 0.5172,
  "v22": -0.0350,
  "v23": -0.4652,
  "v24": 0.3201,
  "v25": 0.0445,
  "v26": 0.1778,
  "v27": 0.2611,
  "v28": -0.1432
}
```

### B. Prediction Response Payload (`HTTP 200 OK`)
```json
{
  "transaction_id": "tx_20261011_001",
  "model_name": "xgboost",
  "is_fraud": true,
  "fraud_probability": 0.9857,
  "calibrated_threshold": 0.1725,
  "confidence_score": 0.9857,
  "inference_latency_ms": 3.24,
  "analysis_timestamp": "2026-10-11T18:22:45.102Z"
}
```

### C. TreeSHAP Explanation Response Payload (`POST /api/explain/shap`)
```json
{
  "transaction_id": "tx_20261011_001",
  "model_name": "xgboost",
  "base_value": -8.4447,
  "raw_prediction_margin": 4.2346,
  "fraud_probability": 0.9857,
  "attributions": {
    "V14": 4.1205,
    "V4": 2.1834,
    "V12": 1.9452,
    "V10": 1.7610,
    "V17": 1.3421,
    "Amount": 0.4512,
    "V2": 0.3821,
    "V27": 0.1145,
    "V21": -0.2104,
    "Time": -0.3211
  },
  "top_risk_elevating_features": ["V14", "V4", "V12", "V10", "V17"],
  "top_risk_mitigating_features": ["Time", "V21"],
  "explanation_latency_ms": 2.61,
  "additive_consistency_verified": true
}
```

---

## 7. Failure Handling & Circuit Breakers

| Failure Scenario | Trigger Condition | System Response & Fallback Mechanism |
| :--- | :--- | :--- |
| **FastAPI Microservice Down** | Python process crashed or port 8000 unreachable. | Spring Boot `MLServiceClient` intercepts `ResourceAccessException`. Returns structured HTTP 503 Service Unavailable: `{"error": "ML Service Unavailable", "message": "The fraud detection inference engine is temporarily unreachable."}`. UI shows warning badge without crashing. |
| **Unsupported Explainer Model** | Client calls `/api/explain/shap` with `model_name = "mlp"`. | FastAPI intercepts request; checks model capability. Immediately returns HTTP 400 Bad Request: `{"detail": "MLP does not support TreeSHAP. Use tree models (xgboost, catboost, lightgbm) or LIME."}`. |
| **Invalid Transaction Feature Value** | Feature contains `NaN`, `Infinity`, or string value. | Spring Boot validation annotations (`@NotNull`, `@DecimalMin`, `@DecimalMax`) catch schema violations before network transmission. Returns HTTP 400 with detailed field validation errors. |
| **Token Expiry During Investigation** | JWT lifespan (24 hours) lapses. | React Axios interceptor catches HTTP 401 Unauthorized. Clears authentication context and displays modal: *"Session expired. Please sign in again."* |
