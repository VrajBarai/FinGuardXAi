/**
 * FinGuard-XAI Centralized API Client
 * Interfaces exclusively with the Spring Boot backend on http://127.0.0.1:8080.
 * Preserves strict request/response DTO structures and handles connection diagnostics.
 * Attaches JWT Bearer token to all protected requests.
 */

const BASE_URL = import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8080';

// In-memory token backed by sessionStorage (tab-scoped session for enhanced security)
let authToken = typeof window !== 'undefined' && window.sessionStorage ? sessionStorage.getItem('finguard_token') : null;
let unauthorizedHandler = null;

export function setAuthToken(token) {
  authToken = token;
  if (typeof window !== 'undefined' && window.sessionStorage) {
    if (token) {
      sessionStorage.setItem('finguard_token', token);
    } else {
      sessionStorage.removeItem('finguard_token');
    }
  }
}

export function getAuthToken() {
  return authToken;
}

export function onUnauthorized(callback) {
  unauthorizedHandler = callback;
}

class ApiError extends Error {
  constructor(message, status = null, details = null) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.details = details;
  }
}

/**
 * Standard fetch wrapper with timeout, Authorization header injection, and standardized error handling.
 */
async function request(endpoint, options = {}, timeoutMs = 15000) {
  const url = `${BASE_URL}${endpoint}`;
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), timeoutMs);

  try {
    const headers = {
      Accept: 'application/json',
      ...(options.headers || {}),
    };

    if (authToken && !headers['Authorization']) {
      headers['Authorization'] = `Bearer ${authToken}`;
    }

    if (options.body && !headers['Content-Type']) {
      headers['Content-Type'] = 'application/json';
    }

    const response = await fetch(url, {
      ...options,
      signal: controller.signal,
      headers,
    });

    clearTimeout(timeoutId);

    if (!response.ok) {
      let errorData = null;
      try {
        errorData = await response.json();
      } catch {
        // Non-JSON response
      }

      if (response.status === 401 && endpoint !== '/api/auth/login' && endpoint !== '/api/auth/register') {
        if (typeof unauthorizedHandler === 'function') {
          unauthorizedHandler();
        }
      }

      const errorMessage =
        errorData?.message ||
        errorData?.error ||
        `HTTP Error ${response.status}: ${response.statusText}`;

      throw new ApiError(errorMessage, response.status, errorData);
    }

    return await response.json();
  } catch (error) {
    clearTimeout(timeoutId);
    if (error.name === 'AbortError') {
      throw new ApiError(`Request timed out after ${timeoutMs / 1000}s. Service might be busy.`, 408);
    }
    if (error instanceof ApiError) {
      throw error;
    }
    // Network / connection refusal
    throw new ApiError(
      `Unable to connect to Spring Boot backend at ${BASE_URL}. Ensure the service is running.`,
      0,
      { originalError: error.message }
    );
  }
}

/**
 * Authentication Endpoints (Spring Boot /api/auth)
 */
export async function loginUser({ username, password }) {
  const data = await request('/api/auth/login', {
    method: 'POST',
    body: JSON.stringify({ username, password }),
  }, 10000);
  if (data?.token) {
    setAuthToken(data.token);
  }
  return data;
}

export async function registerUser({ username, email, password, role }) {
  const payload = { username, email, password };
  if (role) payload.role = role;
  const data = await request('/api/auth/register', {
    method: 'POST',
    body: JSON.stringify(payload),
  }, 10000);
  if (data?.token) {
    setAuthToken(data.token);
  }
  return data;
}

export async function fetchCurrentUser() {
  return request('/api/auth/me', { method: 'GET' }, 8000);
}

export function logoutUser() {
  setAuthToken(null);
}

export async function changePassword({ currentPassword, newPassword, confirmPassword }) {
  const payload = {
    current_password: currentPassword,
    new_password: newPassword,
    ...(confirmPassword ? { confirm_password: confirmPassword } : {}),
  };
  return request('/api/auth/change-password', {
    method: 'POST',
    body: JSON.stringify(payload),
  }, 10000);
}

/**
 * Administrator Governance Endpoints (Spring Boot /api/admin/users)
 */
export async function fetchAdminUsers() {
  return request('/api/admin/users', { method: 'GET' }, 10000);
}

export async function updateUserRole(userId, role) {
  return request(`/api/admin/users/${userId}/role`, {
    method: 'PUT',
    body: JSON.stringify({ role }),
  }, 10000);
}

export async function updateUserStatus(userId, enabled) {
  return request(`/api/admin/users/${userId}/status`, {
    method: 'PUT',
    body: JSON.stringify({ enabled }),
  }, 10000);
}

export async function adminResetPassword(userId, newPassword) {
  return request(`/api/admin/users/${userId}/password`, {
    method: 'PUT',
    body: JSON.stringify({ new_password: newPassword }),
  }, 10000);
}


/**
 * Fetch unified health status (Spring Boot backend and upstream FastAPI ML microservice).
 */
export async function fetchHealth() {
  return request('/api/health', { method: 'GET' }, 8000);
}

/**
 * Fetch model inventory and metadata.
 */
export async function fetchModels() {
  return request('/api/models', { method: 'GET' }, 8000);
}

/**
 * Send transaction for fraud classification.
 */
export async function predictFraud({ transaction, transactionId, modelName, threshold }) {
  const payload = {
    transaction,
    transaction_id: transactionId || `tx_${Date.now()}`,
    model_name: modelName || 'baseline_xgboost',
  };

  if (threshold !== undefined && threshold !== null && threshold !== '') {
    payload.threshold = Number(threshold);
  }

  return request('/api/predict', {
    method: 'POST',
    body: JSON.stringify(payload),
  }, 12000);
}

/**
 * Request TreeSHAP local additive explanation.
 */
export async function explainShap({ transaction, transactionId, modelName, threshold, topK = 5 }) {
  const payload = {
    transaction,
    transaction_id: transactionId || `tx_${Date.now()}`,
    model_name: modelName || 'baseline_xgboost',
    top_k: Number(topK),
  };

  if (threshold !== undefined && threshold !== null && threshold !== '') {
    payload.threshold = Number(threshold);
  }

  return request('/api/explain/shap', {
    method: 'POST',
    body: JSON.stringify(payload),
  }, 25000);
}

/**
 * Request LIME local surrogate rule explanation.
 */
export async function explainLime({
  transaction,
  transactionId,
  modelName,
  threshold,
  numFeatures = 8,
  numSamples = 500,
}) {
  const payload = {
    transaction,
    transaction_id: transactionId || `tx_${Date.now()}`,
    model_name: modelName || 'baseline_xgboost',
    num_features: Number(numFeatures),
    num_samples: Number(numSamples),
  };

  if (threshold !== undefined && threshold !== null && threshold !== '') {
    payload.threshold = Number(threshold);
  }

  // LIME sampling can take several seconds on CPU
  return request('/api/explain/lime', {
    method: 'POST',
    body: JSON.stringify(payload),
  }, 45000);
}

/**
 * Fetch paginated transaction analysis audit history from Spring Boot PostgreSQL persistence.
 */
export async function fetchTransactions({
  verdict,
  model,
  from,
  to,
  page = 0,
  size = 10,
  sortBy = 'createdAt',
  sortDir = 'desc',
} = {}) {
  const query = new URLSearchParams();
  if (verdict && verdict !== 'ALL') query.set('verdict', verdict);
  if (model && model !== 'ALL') query.set('model', model);
  if (from) query.set('from', from);
  if (to) query.set('to', to);
  query.set('page', String(page));
  query.set('size', String(size));
  query.set('sortBy', sortBy);
  query.set('sortDir', sortDir);

  return request(`/api/transactions?${query.toString()}`, { method: 'GET' }, 10000);
}

/**
 * Retrieve a single historical transaction analysis by UUID or transaction ID.
 */
export async function fetchTransactionById(id) {
  if (!id) throw new Error('Transaction identifier is required');
  return request(`/api/transactions/${encodeURIComponent(id)}`, { method: 'GET' }, 10000);
}

export { ApiError, BASE_URL };
