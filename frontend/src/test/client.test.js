import { describe, it, expect, vi, beforeEach } from 'vitest';
import { fetchHealth, fetchModels, predictFraud, explainShap, explainLime } from '../api/client';

describe('API Client', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it('fetchHealth queries /api/health and returns unified health response', async () => {
    const mockHealth = {
      status: 'UP',
      backend_version: '0.1.0',
      ml_service: { status: 'UP', details: { ready: true } },
    };

    global.fetch = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => mockHealth,
    });

    const res = await fetchHealth();
    expect(res.status).toBe('UP');
    expect(res.ml_service.status).toBe('UP');
    expect(global.fetch).toHaveBeenCalledWith(
      expect.stringContaining('/api/health'),
      expect.objectContaining({ method: 'GET' })
    );
  });

  it('fetchModels queries /api/models and returns catalog', async () => {
    const mockCatalog = {
      models: [{ id: 'xgboost_baseline', name: 'Baseline XGBoost' }],
      default_model: 'xgboost_baseline',
    };

    global.fetch = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => mockCatalog,
    });

    const res = await fetchModels();
    expect(res.default_model).toBe('xgboost_baseline');
    expect(res.models.length).toBe(1);
  });

  it('predictFraud properly structures the 30-feature payload and threshold', async () => {
    const mockPrediction = {
      model_name: 'xgboost_baseline',
      fraud_probability: 0.0000054,
      predicted_class: 0,
      is_fraud: false,
      threshold: 0.1725,
      latency_ms: 10.5,
    };

    global.fetch = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => mockPrediction,
    });

    const sampleTx = { Time: 100, Amount: 50 };
    for (let i = 1; i <= 28; i++) sampleTx[`V${i}`] = 0.1;

    const res = await predictFraud({
      transaction: sampleTx,
      transactionId: 'tx_unit_1',
      modelName: 'xgboost_baseline',
      threshold: 0.1725,
    });

    expect(res.is_fraud).toBe(false);
    expect(res.predicted_class).toBe(0);

    const callArgs = global.fetch.mock.calls[0];
    const body = JSON.parse(callArgs[1].body);
    expect(body.transaction_id).toBe('tx_unit_1');
    expect(body.model_name).toBe('xgboost_baseline');
    expect(body.threshold).toBe(0.1725);
    expect(body.transaction.Time).toBe(100);
    expect(body.transaction.Amount).toBe(50);
    expect(body.transaction.V14).toBe(0.1);
  });

  it('explainShap forwards top_k and threshold', async () => {
    const mockShap = {
      explanation_method: 'TreeSHAP',
      is_additively_consistent: true,
      base_value: -8.44,
      raw_model_output: 4.23,
      top_positive_contributions: [{ feature: 'V14', contribution: 2.5, value: -6.4 }],
    };

    global.fetch = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => mockShap,
    });

    const res = await explainShap({
      transaction: { Time: 0, Amount: 10 },
      transactionId: 'tx_unit_shap',
      modelName: 'xgboost_baseline',
      threshold: 0.1725,
      topK: 8,
    });

    expect(res.is_additively_consistent).toBe(true);
    const body = JSON.parse(global.fetch.mock.calls[0][1].body);
    expect(body.top_k).toBe(8);
  });

  it('explainLime forwards num_features and num_samples', async () => {
    const mockLime = {
      explanation_method: 'LIME',
      surrogate_score_r2: 0.62,
      top_supporting_features: [{ rule: 'V14 <= -1.2', weight: 0.05 }],
    };

    global.fetch = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => mockLime,
    });

    const res = await explainLime({
      transaction: { Time: 0, Amount: 10 },
      transactionId: 'tx_unit_lime',
      modelName: 'xgboost_baseline',
      threshold: 0.1725,
      numFeatures: 10,
      numSamples: 300,
    });

    expect(res.surrogate_score_r2).toBe(0.62);
    const body = JSON.parse(global.fetch.mock.calls[0][1].body);
    expect(body.num_features).toBe(10);
    expect(body.num_samples).toBe(300);
  });

  it('handles backend HTTP error response with ApiError', async () => {
    global.fetch = vi.fn().mockResolvedValue({
      ok: false,
      status: 400,
      statusText: 'Bad Request',
      json: async () => ({ message: 'Model not supported', status: 400 }),
    });

    await expect(
      predictFraud({
        transaction: {},
        modelName: 'unknown_model',
      })
    ).rejects.toThrow('Model not supported');
  });

  it('handles network failure with helpful diagnostic message', async () => {
    global.fetch = vi.fn().mockRejectedValue(new TypeError('Failed to fetch'));

    await expect(fetchHealth()).rejects.toThrow('Unable to connect to Spring Boot backend');
  });

  it('fetchTransactions properly formats query parameters', async () => {
    const mockPage = {
      items: [
        {
          id: 'b149b1a0-4f93-4a1e-84b2-c0e86b464a66',
          transaction_id: 'tx_hist_1',
          model_name: 'baseline_xgboost',
          verdict: 'FRAUD',
          fraud_probability: 0.95,
          decision_threshold: 0.1725,
          is_fraud: true,
        },
      ],
      page: 0,
      size: 10,
      total_elements: 1,
      total_pages: 1,
    };

    global.fetch = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => mockPage,
    });

    const res = await (await import('../api/client')).fetchTransactions({
      verdict: 'FRAUD',
      model: 'baseline_xgboost',
      page: 0,
      size: 10,
    });

    expect(res.total_elements).toBe(1);
    expect(res.items[0].transaction_id).toBe('tx_hist_1');
    const calledUrl = global.fetch.mock.calls[0][0];
    expect(calledUrl).toContain('/api/transactions?');
    expect(calledUrl).toContain('verdict=FRAUD');
    expect(calledUrl).toContain('model=baseline_xgboost');
    expect(calledUrl).toContain('page=0');
    expect(calledUrl).toContain('size=10');
  });

  it('fetchTransactionById queries /api/transactions/:id', async () => {
    const mockDetail = {
      id: 'uuid-123',
      transaction_id: 'tx_test_123',
      verdict: 'LEGITIMATE',
      feature_snapshot: { Time: 100, Amount: 42.5 },
    };

    global.fetch = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => mockDetail,
    });

    const res = await (await import('../api/client')).fetchTransactionById('uuid-123');
    expect(res.transaction_id).toBe('tx_test_123');
    expect(res.feature_snapshot.Amount).toBe(42.5);
    expect(global.fetch).toHaveBeenCalledWith(
      expect.stringContaining('/api/transactions/uuid-123'),
      expect.anything()
    );
  });
});
