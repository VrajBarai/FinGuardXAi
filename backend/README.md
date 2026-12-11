# FinGuard-XAI: Core Banking Backend Service (Phase 7)

Enterprise backend microservice built with **Spring Boot 3.3.4** and **Java 21 LTS**, orchestrating transaction fraud detection, model inventory discovery, and explainability workflows with the FastAPI machine-learning inference service.

---

## 1. Architecture & Responsibilities

The request flow is structured as:
```text
[React Frontend] (Future Phase)
       │
       ▼ HTTP /api/*
[Spring Boot Backend] (Port 8080)
       │
       ▼ HTTP RestClient (JSON)
[FastAPI ML Service] (Port 8000)
       │
       ▼ Vectorized NumPy (Frozen Scalers)
[Trained Gradient Boosting Ensembles & XAI]
```

### Backend Responsibilities:
- **API Gateway & Orchestration:** Exposes `/api/predict`, `/api/explain/shap`, `/api/explain/lime`, `/api/models`, and `/api/health`.
- **Strict Input Validation:** Enforces the 30-feature schema (`Time`, `V1`–`V28`, `Amount`). Rejects extraneous fields (specifically ground-truth `Class`), missing attributes, and non-finite numbers (`NaN`, `Infinity`) with HTTP 422.
- **Resilient Upstream Communication:** Communicates with the Python service via Spring `RestClient` with configurable connection and read timeouts.
- **Sanitized Error Handling:** Intercepts upstream exceptions, parsing validation errors and returning clean JSON responses without leaking internal filesystem paths, stack traces, or confidential transaction parameters.

---

## 2. Prerequisites & Environment

- **Java Development Kit (JDK):** Version 21 LTS (`Microsoft OpenJDK 21.0.12` or equivalent)
- **Apache Maven:** Version 3.9+
- **Python ML Service:** Running on `http://127.0.0.1:8000` (from `ml-service/`)

---

## 3. Configuration

Configured via `src/main/resources/application.yml` and environment variables:

```yaml
server:
  port: 8080

finguard:
  ml-service:
    base-url: ${ML_SERVICE_URL:http://127.0.0.1:8000}
    connect-timeout: 3s
    read-timeout: 10s
    lime-read-timeout: 30s
```

---

## 4. Build & Run Commands

### 4.1 Run Unit & Integration Tests (22 Tests)

```powershell
cd backend
mvn test
```

### 4.2 Build Executable JAR

```powershell
cd backend
mvn clean package -DskipTests
```

### 4.3 Launch Spring Boot Application

```powershell
# Using Maven:
cd backend
mvn spring-boot:run

# Or running the packaged JAR:
java -jar target/finguard-backend-0.1.0.jar
```

---

## 5. API Endpoints

### 5.1 Health Check (`GET /api/health`)
Returns backend operational status and probes the upstream ML service:
```bash
curl -X GET http://127.0.0.1:8080/api/health
```

**Response (200 OK):**
```json
{
  "status": "UP",
  "backend_version": "0.1.0",
  "timestamp": "2026-10-11T07:40:00Z",
  "ml_service": {
    "status": "UP",
    "url": "http://127.0.0.1:8000",
    "details": {
      "status": "healthy",
      "ready": true,
      "loaded_models": ["baseline_xgboost", "catboost", "lightgbm", "mlp"],
      "default_model": "baseline_xgboost"
    }
  }
}
```

### 5.2 Model Catalog (`GET /api/models`)
Retrieves available models and calibrated decision thresholds from the ML service:
```bash
curl -X GET http://127.0.0.1:8080/api/models
```

### 5.3 Fraud Prediction (`POST /api/predict`)
Validates the transaction and requests model scoring:
```bash
curl -X POST http://127.0.0.1:8080/api/predict \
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
    "transaction_id": "tx_req_001",
    "model_name": "baseline_xgboost"
  }'
```

**Response (200 OK):**
```json
{
  "transaction_id": "tx_req_001",
  "model_name": "baseline_xgboost",
  "fraud_probability": 0.9857,
  "predicted_class": 1,
  "threshold": 0.1725,
  "is_fraud": true,
  "latency_ms": 1.64
}
```

### 5.4 TreeSHAP Explanation (`POST /api/explain/shap`)
Requests local TreeSHAP attributions and verifies margin additive consistency:
```bash
curl -X POST http://127.0.0.1:8080/api/explain/shap \
  -H "Content-Type: application/json" \
  -d '{
    "transaction": { ... },
    "transaction_id": "tx_req_001",
    "top_k": 5
  }'
```

### 5.5 LIME Explanation (`POST /api/explain/lime`)
Requests local LIME linear surrogate feature weights:
```bash
curl -X POST http://127.0.0.1:8080/api/explain/lime \
  -H "Content-Type: application/json" \
  -d '{
    "transaction": { ... },
    "transaction_id": "tx_req_001",
    "num_features": 8,
    "num_samples": 500
  }'
```

---

## 6. Validation & Error Handling

- **Extra inputs (e.g. `Class`):** Returns HTTP 422 with `Extra inputs are not permitted: unrecognized field 'Class'`.
- **Missing inputs:** Returns HTTP 422 detailing missing mandatory features.
- **NaN / Infinity:** Returns HTTP 422 with `Malformed JSON or non-finite numerical value detected`.
- **Unreachable ML Service:** Returns HTTP 503 Service Unavailable with `ML inference service is currently unreachable or timed out`.
- **Unknown Model Name:** Propagates HTTP 400 with model catalog listing.
