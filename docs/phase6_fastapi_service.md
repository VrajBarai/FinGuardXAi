# FinGuard-XAI: Phase 6 FastAPI ML Inference Service

## 1. Overview & Objective

Phase 6 exposes the trained fraud-detection models and explainability capabilities through a production-minded **FastAPI microservice** with OpenAPI/Swagger documentation, strict Pydantic input validation, and thread-safe artifact lifespan management.

### Key Architectural Capabilities
- **Single-Load Lifespan Management:** Frozen preprocessing scalers, trained models (`Baseline XGBoost`, `CatBoost`, `LightGBM`, `Scikit-Learn MLP`), and explainers are initialized once at application startup (`@asynccontextmanager`). Zero model reload overhead on HTTP requests.
- **Strict Input Schema Validation:** Enforces the exact 30-feature benchmark specification (`Time`, `V1`–`V28`, `Amount`). Rejects extraneous attributes (specifically ground-truth `Class`), missing features, NaNs, and infinities with structured HTTP 422 responses.
- **Leakage-Safe Frozen Preprocessing:** Transforms `Time` via `StandardScaler` and `Amount` via `RobustScaler` using frozen parameters fitted strictly on the training partition. Incoming inference data is never used to fit or update scalers.
- **High-Efficiency NumPy Serving Path:** Vectorized array inference yields ~1.5–2.0 ms prediction latency for single transactions, ensuring sub-5ms SLA compliance for real-time scoring.
- **Dual XAI Integration:** Provides local TreeSHAP margin attributions with exact mathematical additive consistency ($Margin = Base + \sum \phi$), alongside local LIME linear surrogate rules with latency safeguards.
- **Sanitized Error Handling:** Prevents leakage of filesystem paths, stack traces, internal parameters, or secrets to external callers.

---

## 2. API Endpoints Reference

| Method | Endpoint | Description | Status Codes |
| :--- | :--- | :--- | :--- |
| `GET` | `/` | Basic service metadata, version, and endpoint sitemap | 200 |
| `GET` | `/health` | Service health, model readiness, uptime, and resident models | 200, 503 |
| `GET` | `/models` | Available model inventory, architectures, thresholds, and XAI support | 200 |
| `POST` | `/predict` | Calibrated fraud probability and binary classification decision | 200, 400, 422, 503 |
| `POST` | `/explain/shap` | Local TreeSHAP feature attributions, margin additive check, and caveats | 200, 400, 422, 503 |
| `POST` | `/explain/lime` | Local LIME surrogate feature rules, weights, surrogate $R^2$, and caveats | 200, 400, 422, 503 |
| `GET` | `/docs` | Interactive Swagger / OpenAPI documentation UI | 200 |
| `GET` | `/redoc` | Interactive ReDoc documentation UI | 200 |

---

## 3. Input Feature Schema & Preprocessing

The model requires exactly 30 numeric input features in standard European Cardholders benchmark format:

| Feature | Type | Preprocessing Transformation | Domain / Description |
| :--- | :--- | :--- | :--- |
| `Time` | `float` | `StandardScaler` (Mean: 94,898.21, Scale: 47,489.81) | Seconds elapsed since initial dataset transaction |
| `V1`–`V28` | `float` | Identity (Unscaled / Unmodified) | Anonymized PCA components preserving confidential cardholder data |
| `Amount` | `float` | `RobustScaler` (Center: 22.00, Scale: 71.83) | Raw transaction amount in original currency units |

### Input Validation Rules
- **Extra Fields Forbidden (`extra="forbid"`):** Ground-truth `Class` is strictly prohibited. Including `Class` returns HTTP 422 Unprocessable Content.
- **Finite Numeric Values:** Every feature must be a finite float. `NaN`, `+Infinity`, `-Infinity`, strings, or `null` return HTTP 422.
- **Dimension & Completeness:** All 30 features must be present. Missing any feature returns HTTP 422 detailing the missing field.

---

## 4. Model Catalog & Decision Thresholds

| Model ID | Model Name | Architecture | Default Threshold | Optimal Threshold ($T^*$) | Supported XAI |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `baseline_xgboost` *(Default)* | Baseline XGBoost | Histogram-based Gradient Boosted Trees | 0.50 | 0.1725 | `TreeSHAP`, `LIME` |
| `catboost` | CatBoost | Symmetric Oblivious Decision Trees | 0.50 | 0.5468 | `TreeSHAP`, `LIME` |
| `lightgbm` | LightGBM | Leaf-wise Histogram Gradient Boosted Trees | 0.50 | 0.9752 | `TreeSHAP`, `LIME` |
| `mlp` | Scikit-Learn MLP | Feed-forward Neural Network (64, 32) | 0.50 | 0.8176 | `LIME` |

If no threshold is specified in requests, the model's calibrated optimal threshold ($T^*$) is applied automatically.

---

## 5. Explainability Integration & Methodological Caveats

### TreeSHAP (`POST /explain/shap`)
- **Output Space:** Raw margin (log-odds). Margin relates to probability via logistic sigmoid:
  $$P(\text{Fraud} \mid X) = \frac{1}{1 + e^{-\text{Margin}}}$$
- **Mathematical Additivity Check:** Verifies that the base value plus all 30 SHAP contributions matches the raw model margin output within $10^{-4}$:
  $$\text{Margin} = \text{Base Value} + \sum_{j=1}^{30} \phi_j$$
- **Latency:** ~2.5–5 ms. Suitable for low-latency real-time scoring.

### LIME (`POST /explain/lime`)
- **Output Space:** Local linear surrogate probability space around the perturbed neighborhood.
- **Surrogate Metric:** Reports surrogate linear regression $R^2$ fit quality and intercept.
- **Latency:** ~150–450 ms due to Monte Carlo synthetic perturbation generation. Intended for post-hoc fraud investigations and audit reporting.
- **Safety Bounds:** Perturbation sample count is bounded between 50 and 2,000 to prevent denial-of-service latency degradation.

### Ethical & Methodological Caveats Attached to All Responses
1. **Attribution $\ne$ Causation:** Feature attributions quantify the statistical contribution of a feature to the model's decision margin or probability; they do **NOT** prove real-world causality.
2. **PCA Latent Space:** Features `V1`–`V28` are anonymized latent PCA components derived from confidential cardholder data.

---

## 6. How to Run the Service & Execute Tests

### 6.1 Start the Server

```powershell
# Using the dedicated CLI runner script:
& ".\.venv\Scripts\python.exe" ml-service/scripts/run_service.py --host 127.0.0.1 --port 8000

# Or directly with Uvicorn:
& ".\.venv\Scripts\python.exe" -m uvicorn api.app:app --host 127.0.0.1 --port 8000 --app-dir ml-service/src
```

### 6.2 Run Automated Tests

```powershell
# Run the Phase 6 API test suite:
& ".\.venv\Scripts\python.exe" -m unittest ml-service/tests/test_api.py

# Run the complete project test suite (70 tests across Phases 1–6):
& ".\.venv\Scripts\python.exe" -m unittest discover -s ml-service/tests
```

---

## 7. Example HTTP Requests & Responses

### 7.1 Health & Readiness Check
**Request:**
```bash
curl -X GET http://127.0.0.1:8000/health
```

**Response (200 OK):**
```json
{
  "status": "healthy",
  "ready": true,
  "service": "FinGuard-XAI ML Inference Service",
  "version": "0.1.0",
  "uptime_seconds": 45.2,
  "models_loaded": true,
  "loaded_models": [
    "baseline_xgboost",
    "catboost",
    "lightgbm",
    "mlp"
  ],
  "default_model": "baseline_xgboost",
  "preprocessor_loaded": true,
  "timestamp": "2026-10-11T06:15:22.124567+00:00"
}
```

---

### 7.2 Model Inventory
**Request:**
```bash
curl -X GET http://127.0.0.1:8000/models
```

**Response (200 OK):**
```json
{
  "models": [
    {
      "id": "baseline_xgboost",
      "name": "Baseline XGBoost",
      "is_default": true,
      "architecture": "Histogram-based Gradient Boosted Decision Trees (hist)",
      "default_threshold": 0.5,
      "optimal_threshold": 0.1725,
      "supported_explainers": ["shap", "lime"],
      "feature_count": 30,
      "metrics_summary": {
        "pr_auc": 0.8204,
        "roc_auc": 0.9755,
        "f1_at_optimal_threshold": 0.8529,
        "precision_at_optimal_threshold": 0.9355,
        "recall_at_optimal_threshold": 0.7838
      }
    },
    {
      "id": "catboost",
      "name": "CatBoost",
      "is_default": false,
      "architecture": "Symmetric Oblivious Decision Trees",
      "default_threshold": 0.5,
      "optimal_threshold": 0.5468,
      "supported_explainers": ["shap", "lime"],
      "feature_count": 30,
      "metrics_summary": {
        "pr_auc": 0.8183,
        "roc_auc": 0.9754,
        "f1_at_optimal_threshold": 0.8550
      }
    }
  ],
  "default_model": "baseline_xgboost",
  "total_models": 4
}
```

---

### 7.3 Fraud Prediction (`POST /predict`)
**Request:**
```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "transaction": {
      "Time": 406.0,
      "V1": -2.312, "V2": 1.952, "V3": -1.610, "V4": 3.998,
      "V5": -0.522, "V6": -1.426, "V7": -2.537, "V8": 1.392,
      "V9": -2.770, "V10": -2.772, "V11": 3.202, "V12": -2.900,
      "V13": -0.595, "V14": -4.289, "V15": 0.390, "V16": -1.141,
      "V17": -2.830, "V18": -0.017, "V19": 0.417, "V20": 0.127,
      "V21": 0.517, "V22": -0.035, "V23": -0.465, "V24": 0.320,
      "V25": 0.045, "V26": 0.178, "V27": 0.261, "V28": -0.143,
      "Amount": 239.93
    },
    "transaction_id": "tx_req_987",
    "model_name": "baseline_xgboost"
  }'
```

**Response (200 OK):**
```json
{
  "transaction_id": "tx_req_987",
  "model_name": "baseline_xgboost",
  "fraud_probability": 0.9857,
  "predicted_class": 1,
  "threshold": 0.1725,
  "is_fraud": true,
  "latency_ms": 1.64
}
```

---

### 7.4 Local TreeSHAP Explanation (`POST /explain/shap`)
**Request:**
```bash
curl -X POST http://127.0.0.1:8000/explain/shap \
  -H "Content-Type: application/json" \
  -d '{
    "transaction": {
      "Time": 406.0,
      "V1": -2.312, "V2": 1.952, "V3": -1.610, "V4": 3.998,
      "V5": -0.522, "V6": -1.426, "V7": -2.537, "V8": 1.392,
      "V9": -2.770, "V10": -2.772, "V11": 3.202, "V12": -2.900,
      "V13": -0.595, "V14": -4.289, "V15": 0.390, "V16": -1.141,
      "V17": -2.830, "V18": -0.017, "V19": 0.417, "V20": 0.127,
      "V21": 0.517, "V22": -0.035, "V23": -0.465, "V24": 0.320,
      "V25": 0.045, "V26": 0.178, "V27": 0.261, "V28": -0.143,
      "Amount": 239.93
    },
    "transaction_id": "tx_req_987",
    "top_k": 3
  }'
```

**Response (200 OK):**
```json
{
  "transaction_id": "tx_req_987",
  "model_name": "baseline_xgboost",
  "fraud_probability": 0.9857,
  "predicted_class": 1,
  "threshold": 0.1725,
  "explanation_method": "TreeSHAP",
  "output_space": "raw margin / log-odds",
  "base_value": -8.4447,
  "raw_model_output": 4.2346,
  "additive_sum": 4.2346,
  "additive_difference": 0.00000047,
  "is_additively_consistent": true,
  "top_positive_contributions": [
    {"feature": "V14", "contribution": 4.8122, "value": -4.289},
    {"feature": "V4", "contribution": 3.6541, "value": 3.998},
    {"feature": "V10", "contribution": 1.9840, "value": -2.772}
  ],
  "top_negative_contributions": [
    {"feature": "V8", "contribution": -0.4512, "value": 1.392},
    {"feature": "V22", "contribution": -0.2105, "value": -0.035},
    {"feature": "Time", "contribution": -0.1240, "value": -1.989}
  ],
  "prediction_latency_ms": 1.53,
  "explanation_latency_ms": 2.45,
  "total_latency_ms": 4.12,
  "caveats": [
    "Feature attribution reflects marginal statistical contribution to the model's decision output; it does NOT establish real-world causality.",
    "TreeSHAP attributions are computed in raw margin / log-odds space. The fraud probability is derived via the logistic sigmoid transform: P = 1 / (1 + exp(-margin)).",
    "Features V1-V28 are anonymized principal components derived via PCA from sensitive financial transactions.",
    "Amount and Time features have been transformed using frozen training scalers (RobustScaler on Amount, StandardScaler on Time)."
  ]
}
```

---

### 7.5 Validation Error Handling (`Class` Forbidden)
**Request:**
```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "transaction": {
      "Time": 406.0, "V1": 0.0, ..., "Amount": 100.0,
      "Class": 1
    }
  }'
```

**Response (422 Unprocessable Content):**
```json
{
  "error": "Validation Error",
  "detail": [
    {
      "field": "transaction.Class",
      "message": "Extra inputs are not permitted"
    }
  ]
}
```
