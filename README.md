# FinGuard-XAI: Explainable Credit Card Fraud Detection Using Hybrid Resampling and Regularized Gradient Boosting

An enterprise-grade, explainable machine-learning system for credit card fraud detection. Combines SMOTE-Tomek hybrid resampling, regularized gradient boosting ensembles (XGBoost, LightGBM, CatBoost), neural baselines (MLP), and dual-layer XAI (TreeSHAP & LIME).

---

## Architecture Overview
- **Presentation Tier:** `frontend/` (React + Vite)
- **Core Banking Application:** `backend/` (Spring Boot 3.x, Java 21, PostgreSQL 18)
- **ML & XAI Microservice:** `ml-service/` (Python 3.13, FastAPI, scikit-learn, XGBoost, LightGBM, CatBoost, SHAP, LIME)
- **Data & Artifacts:** `data/` (raw & processed), `artifacts/` (model registry), `reports/` (benchmarks)

---

## Phase 1 Status & Usage

### 1. Manual Dataset Download
Download `creditcard.csv` from [Kaggle ULB Dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place it at:
```
data/raw/creditcard.csv
```

### 2. Verify Dataset Integrity
Run the non-destructive verification script:
```powershell
& ".\.venv\Scripts\python.exe" ml-service/scripts/verify_dataset.py
```

### 3. Generate Stratified Splits
Generate reproducible, leakage-free 70/15/15 train/validation/test partitions:
```powershell
& ".\.venv\Scripts\python.exe" ml-service/scripts/split_dataset.py
```

### 4. Run Unit & Integration Tests
Execute the complete unit and integration test suite (70 tests across Phases 1–6):
```powershell
& ".\.venv\Scripts\python.exe" -m unittest discover -s ml-service/tests
```

---

## Phase 6: FastAPI ML Inference Service

Launch the high-performance ML inference and explainability microservice:

```powershell
# Run using the CLI runner script:
& ".\.venv\Scripts\python.exe" ml-service/scripts/run_service.py --host 127.0.0.1 --port 8000

# Or directly with Uvicorn:
& ".\.venv\Scripts\python.exe" -m uvicorn api.app:app --host 127.0.0.1 --port 8000 --app-dir ml-service/src
```

Access the interactive API documentation and health endpoints:
- **OpenAPI Swagger UI:** [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- **ReDoc UI:** [http://127.0.0.1:8000/redoc](http://127.0.0.1:8000/redoc)
- **Health Check:** [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)
- **Model Inventory:** [http://127.0.0.1:8000/models](http://127.0.0.1:8000/models)

---

## Phase 7: Spring Boot Backend Integration

Enterprise core banking backend integrating with the Python FastAPI ML microservice.

### 1. Run Backend Unit & Integration Tests (22 Tests)
```powershell
cd backend
mvn test
```

### 2. Launch Spring Boot Service
```powershell
cd backend
mvn spring-boot:run
```

Access the backend endpoints:
- **Backend Health & ML Connectivity:** [http://127.0.0.1:8080/api/health](http://127.0.0.1:8080/api/health)
- **Model Catalog Proxy:** [http://127.0.0.1:8080/api/models](http://127.0.0.1:8080/api/models)
- **Fraud Prediction:** `POST http://127.0.0.1:8080/api/predict`
- **TreeSHAP Explanation:** `POST http://127.0.0.1:8080/api/explain/shap`
- **LIME Explanation:** `POST http://127.0.0.1:8080/api/explain/lime`
- **Audit History:** `GET http://127.0.0.1:8080/api/transactions`
- **Transaction Inspection:** `GET http://127.0.0.1:8080/api/transactions/{id}`

---

## Phase 8: React Frontend Dashboard

Launch the developer dashboard:
```powershell
cd frontend
npm install
npm run dev
```

Run frontend unit & integration tests:
```powershell
cd frontend
npm test -- --run
```

---

## Phase 10: Security and Reliability Hardening

### 1. Security Protections Implemented
- **Strict 30-Feature Input Validation:** Requires all 30 benchmark features (`Time`, `V1`–`V28`, and `Amount`). Rejects missing, null, NaN, and Infinite values.
- **Forbidden Attribute Rejection:** Strictly forbids extra or unexpected properties (e.g., ground-truth target label `'Class'`) at both FastAPI and Spring Boot layers using `extra="forbid"` and `@JsonIgnoreProperties(ignoreUnknown = false)`.
- **Domain Constraint Enforcement:** Requires non-negative bounds for transaction `Time` (`>= 0.0`) and currency `Amount` (`>= 0.0`).
- **Calibrated Parameter Bounding:** Bounds decision thresholds to finite floats in `[0.0, 1.0]`, TreeSHAP `top_k` to `[1, 28]`, and LIME `num_samples` to `[50, 2000]` to prevent denial-of-service latency spikes.
- **Model Architecture Compatibility:** Validates model names against loaded artifacts. Rejects TreeSHAP requests on non-tree architectures (such as MLP neural networks).
- **Audit Query Hardening:** Validates pagination bounds (`page >= 0`, `1 <= size <= 100`), sanitizes sort fields against an explicit whitelist (`createdAt`, `analysisTimestamp`, `fraudProbability`, `inferenceLatencyMs`, `transactionId`), enforces date range ordering (`from <= to`), and sanitizes identifier lookups against path injection.
- **Information Leakage Prevention:** Sanitizes all API error responses. Internal stack traces, raw SQL queries, database credentials, internal filesystem paths, and Postgres table names are NEVER returned to HTTP clients.
- **Persistence Failure Visibility:** Ensures that database persistence errors return HTTP 500 without masking failures as successful predictions or returning unrecorded transactions.
- **Tightened CORS Policy:** Restricts browser access to `/api/**`, whitelisting development origins (`localhost:5173`, `5174`, `5175`, `3000`), restricting HTTP methods to `GET`, `POST`, `OPTIONS`, and disallowing wildcard patterns.

### 2. Environment Variables
| Variable | Default Value | Description |
| :--- | :--- | :--- |
| `SPRING_DATASOURCE_URL` | `jdbc:postgresql://localhost:5432/finguard_db` | PostgreSQL JDBC connection URL |
| `SPRING_DATASOURCE_USERNAME` | `postgres` | Database username |
| `SPRING_DATASOURCE_PASSWORD` | `postgres` | Database password |
| `SPRING_FLYWAY_ENABLED` | `true` | Enable automated database migrations |
| `ML_SERVICE_URL` | `http://127.0.0.1:8000` | FastAPI ML Microservice base URL |
| `VITE_API_BASE_URL` | `http://127.0.0.1:8080` | Spring Boot gateway endpoint for frontend |
| `JWT_SECRET` | *Ephemeral random 256-bit key* | 256-bit HMAC-SHA256 signing secret for JWT verification |
| `JWT_EXPIRATION_MS` | `3600000` (1 hour) | JWT access token validity duration in milliseconds |
| `ADMIN_BOOTSTRAP_ENABLED` | `true` | Create initial administrator if no admin exists in DB |
| `ADMIN_USERNAME` | `admin` | Bootstrap administrator username |
| `ADMIN_EMAIL` | `admin@finguard.local` | Bootstrap administrator email |
| `ADMIN_PASSWORD` | *Randomly generated* | Bootstrap administrator password (logged on initial startup) |

### 3. Phase 11: Authentication & Role-Based Access Control (RBAC)

#### Security Architecture
```
+--------------------+       Authorization: Bearer <JWT>       +---------------------+
|  React Dashboard   | =====================================>  | Spring Boot Gateway |
|  (Vite + Tailwind) |                                         |     (Port 8080)     |
+--------------------+                                         +----------+----------+
                                                                          |
                                                                          |  1. Authenticate JWT
                                                                          |  2. Enforce Server RBAC:
                                                                          |     - ADMIN
                                                                          |     - ANALYST
                                                                          |     - AUDITOR
                                                                          |
                                               +--------------------------+--------------------------+
                                               |                                                     |
                                      (Inference / Explanations)                             (Audit Logs / Users)
                                               |                                                     |
                                               v                                                     v
                                     +-------------------+                                 +-------------------+
                                     |  FastAPI ML Svc   |                                 |    PostgreSQL     |
                                     |    (Port 8000)    |                                 |    (Port 5432)    |
                                     +-------------------+                                 +-------------------+
```

#### Roles & Permissions Matrix
| Endpoint | Method | Public | AUDITOR | ANALYST | ADMIN | Description |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `/api/auth/register` | POST | ✅ | ✅ | ✅ | ✅ | User registration (default `ANALYST` role) |
| `/api/auth/login` | POST | ✅ | ✅ | ✅ | ✅ | Authenticate user & issue JWT access token |
| `/api/auth/me` | GET | ❌ | ✅ | ✅ | ✅ | Retrieve authenticated session identity |
| `/api/auth/change-password` | POST | ❌ | ✅ | ✅ | ✅ | Change authenticated user password (requires current password) |
| `/api/health` | GET | ✅ | ✅ | ✅ | ✅ | Unified gateway & ML microservice health |
| `/api/models` | GET | ❌ | ✅ | ✅ | ✅ | Inspect available ML models and thresholds |
| `/api/transactions/**` | GET | ❌ | ✅ | ✅ | ✅ | Inspect paginated audit history & snapshots |
| `/api/predict` | POST | ❌ | ❌ | ✅ | ✅ | Submit transaction for fraud scoring |
| `/api/explain/shap` | POST | ❌ | ❌ | ✅ | ✅ | Compute local TreeSHAP feature attributions |
| `/api/explain/lime` | POST | ❌ | ❌ | ✅ | ✅ | Compute local LIME surrogate explanation |
| `/api/admin/users/**` | GET, PUT | ❌ | ❌ | ❌ | ✅ | User administration and role governance |
| `/api/admin/users/{id}/password` | PUT | ❌ | ❌ | ❌ | ✅ | Admin reset password for managed user account |

#### Role Descriptions
- **ADMIN:** Complete system oversight. Can manage users, promote/demote roles, activate/deactivate accounts, execute predictions, generate explanations, inspect audit logs, and reset user passwords.
- **ANALYST:** Operational fraud investigation. Can submit transactions for inference, generate TreeSHAP and LIME explanations, inspect the model catalog, review historical audit records, and update own password.
- **AUDITOR:** Independent supervisory oversight. Read-only access to transaction history, detailed feature snapshots, and model inventory. Cannot execute new predictions or trigger explainability computations. Can update own password.

#### Secure Administrator Bootstrapping & Password Preservation
On startup, Spring Boot checks if an `ADMIN` account or configured username/email already exists in PostgreSQL (`countByRole(Role.ADMIN) > 0 || existsByUsernameIgnoreCase(username)`).
- **First Boot (Bootstrap):** Creates the initial administrator. If `ADMIN_PASSWORD` is omitted, generates a 16-character secure random password logged once to the console.
- **Application Restarts:** Bootstrapping is **strictly skipped** whenever an administrator exists. It will **never** overwrite or reset an administrator's password on subsequent restarts after you have changed it.

#### Authenticated Password Change
Any authenticated user (`ADMIN`, `ANALYST`, or `AUDITOR`) can change their own password. The user identity is securely derived directly from the verified JWT access token, preventing any user from altering another account's password.

**Endpoint:** `POST /api/auth/change-password`  
**Headers:**
```http
Authorization: Bearer <your_jwt_access_token>
Content-Type: application/json
```
**Request Body:**
```json
{
  "current_password": "YourCurrentPassword123!",
  "new_password": "YourNewStrongPassword456!",
  "confirm_password": "YourNewStrongPassword456!"
}
```
*Note: Both snake_case (`current_password`, `new_password`) and camelCase (`currentPassword`, `newPassword`) are supported.*

**Validation Rules:**
- `current_password` must match the user's existing BCrypt hash.
- `new_password` must be at least 8 characters long and contain at least one digit or special symbol.
- `new_password` cannot be identical to the current password.
- `confirm_password` (if provided) must match `new_password`.

**Example PowerShell Command (Changing Admin Password):**
```powershell
# 1. Login to obtain access token
$login = Invoke-RestMethod -Uri "http://localhost:8080/api/auth/login" -Method Post `
  -Body (@{ username = "admin"; password = "InitialGeneratedPassword!" } | ConvertTo-Json) `
  -ContentType "application/json"
$token = $login.token

# 2. Change password
$body = @{
  current_password = "InitialGeneratedPassword!"
  new_password     = "MyPermanentAdminPass2026!"
} | ConvertTo-Json

Invoke-RestMethod -Uri "http://localhost:8080/api/auth/change-password" -Method Post `
  -Headers @{ Authorization = "Bearer $token" } `
  -Body $body `
  -ContentType "application/json"
```

#### Administrative Password Reset (Admin-Only)
Administrators can reset another user's password without needing the current password:

**Endpoint:** `PUT /api/admin/users/{userId}/password`  
**Headers:**
```http
Authorization: Bearer <admin_jwt_token>
Content-Type: application/json
```
**Request Body:**
```json
{
  "new_password": "SecureResetPassword789!"
}
```

#### Password & Registration Security Policies
- **No Plaintext Passwords:** Stored exclusively as salted BCrypt hashes.
- **Public Registration Safety:** New users are automatically assigned `ANALYST` (or requested `AUDITOR`). Public registrations attempting to self-assign `ADMIN` are strictly rejected with HTTP 400.
- **Password Strength Policy:** Minimum 8 characters with at least one number or special character.
- **Enumeration Defense:** Login failures return generic `"Invalid username or password"` with HTTP 401 without exposing account existence.


### 4. Local Startup Instructions
1. **Start PostgreSQL 18:** Ensure PostgreSQL is running on port 5432 with database `finguard_db`.
2. **Start FastAPI Service (Port 8000):**
   ```powershell
   & ".\.venv\Scripts\python.exe" -m uvicorn api.app:app --host 127.0.0.1 --port 8000 --app-dir ml-service/src
   ```
3. **Start Spring Boot Backend (Port 8080):**
   ```powershell
   cd backend
   mvn spring-boot:run
   ```
4. **Start React Frontend (Port 5173):**
   ```powershell
   cd frontend
   npm run dev
   ```

### 5. API Error Status Conventions
- **HTTP 400 Bad Request:** Client input validation failures (missing/extra fields, non-finite values, negative amounts, out-of-range thresholds, invalid sort/filter parameters, unauthorized role escalation attempts).
- **HTTP 401 Unauthorized:** Missing, expired, or malformed JWT Bearer token, or invalid login credentials.
- **HTTP 403 Forbidden:** Authenticated user lacking the necessary role (e.g. AUDITOR attempting prediction or ANALYST attempting user administration).
- **HTTP 404 Not Found:** Requested transaction audit record not found in PostgreSQL.
- **HTTP 405 Method Not Allowed:** Unsupported HTTP method on an endpoint.
- **HTTP 500 Internal Server Error:** Audit persistence failures or unexpected server errors (sanitized without stack trace leakage).
- **HTTP 503 Service Unavailable:** Upstream FastAPI ML inference service is offline or timed out.

### 6. Remaining Limitations & Next Phase Recommendations
- **API Rate Limiting:** Implement token-bucket rate limiting (e.g., Bucket4j or Redis-backed rate limiter) to guard against brute-force transaction flooding and expensive LIME perturbation requests.
- **Refresh Token Rotation:** Currently short-lived access tokens are supported. In future production hardening, introduce HTTP-only refresh tokens stored in a secure Redis token blacklist for immediate revocation.
- **TLS / HTTPS:** Ensure TLS termination is configured at an ingress reverse proxy (e.g. NGINX or Envoy) in front of Spring Boot and FastAPI.

