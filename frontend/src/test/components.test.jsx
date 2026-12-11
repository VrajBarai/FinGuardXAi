import React from 'react';
import { describe, it, expect, vi } from 'vitest';
import { render, screen, fireEvent } from '@testing-library/react';
import { Header } from '../components/Header';
import { ModelCards } from '../components/ModelCards';
import { TransactionForm } from '../components/TransactionForm';
import { PredictionResult } from '../components/PredictionResult';
import { ShapExplanationView } from '../components/ShapExplanationView';
import { LimeExplanationView } from '../components/LimeExplanationView';

describe('Frontend Component Tests', () => {
  it('Header displays system health status badges', () => {
    const health = {
      status: 'UP',
      ml_service: {
        status: 'UP',
        details: { models_loaded: 4 },
      },
    };

    render(
      <Header
        health={health}
        isHealthLoading={false}
        onRefreshHealth={() => {}}
        healthError=""
      />
    );

    expect(screen.getByText(/FinGuard/i)).toBeInTheDocument();
    expect(screen.getByText(/Spring Boot:/i)).toBeInTheDocument();
    expect(screen.getByText(/FastAPI ML:/i)).toBeInTheDocument();
  });

  it('ModelCards renders available models and triggers selection callback', () => {
    const mockModels = [
      {
        id: 'xgboost_baseline',
        name: 'Baseline XGBoost',
        architecture: 'Histogram GBDT',
        default_threshold: 0.5,
        optimal_threshold: 0.1725,
        supported_explainers: ['shap', 'lime'],
        is_default: true,
      },
      {
        id: 'catboost',
        name: 'CatBoost Classifier',
        architecture: 'Symmetric Trees',
        default_threshold: 0.5,
        optimal_threshold: 0.1850,
        supported_explainers: ['shap', 'lime'],
        is_default: false,
      },
    ];

    const onSelect = vi.fn();

    render(
      <ModelCards
        models={mockModels}
        selectedModelId="xgboost_baseline"
        onSelectModel={onSelect}
        isLoading={false}
      />
    );

    expect(screen.getByText('Baseline XGBoost')).toBeInTheDocument();
    expect(screen.getByText('CatBoost Classifier')).toBeInTheDocument();

    const catboostCard = screen.getByText('CatBoost Classifier');
    fireEvent.click(catboostCard);
    expect(onSelect).toHaveBeenCalledWith(mockModels[1]);
  });

  it('TransactionForm validates missing features and alerts user', () => {
    const onSubmit = vi.fn();
    const setTx = vi.fn();

    render(
      <TransactionForm
        transaction={{ Time: '', Amount: '' }}
        setTransaction={setTx}
        transactionId="tx_test"
        setTransactionId={() => {}}
        threshold={0.1725}
        setThreshold={() => {}}
        selectedModel={{ id: 'xgboost_baseline', optimal_threshold: 0.1725 }}
        onSubmit={onSubmit}
        isPredicting={false}
      />
    );

    const submitBtn = screen.getByRole('button', { name: /Evaluate Fraud Risk/i });
    fireEvent.click(submitBtn);

    expect(onSubmit).not.toHaveBeenCalled();
    expect(screen.getByText(/Missing required feature/i)).toBeInTheDocument();
  });

  it('PredictionResult displays high-risk verdict when is_fraud is true', () => {
    const fraudResult = {
      transaction_id: 'tx_fraud_test',
      model_name: 'xgboost_baseline',
      fraud_probability: 0.9421,
      predicted_class: 1,
      threshold: 0.1725,
      is_fraud: true,
      latency_ms: 12.4,
    };

    render(
      <PredictionResult
        result={fraudResult}
        onExplainShap={() => {}}
        onExplainLime={() => {}}
        isShapLoading={false}
        isLimeLoading={false}
        activeExplanationType={null}
      />
    );

    expect(screen.getByText(/POTENTIAL FRAUD DETECTED/i)).toBeInTheDocument();
    expect(screen.getAllByText(/94.2100%/i).length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText(/12.40 ms/i)).toBeInTheDocument();
  });

  it('ShapExplanationView renders additive consistency and top contributions', () => {
    const shapData = {
      transaction_id: 'tx_shap',
      base_value: -8.4447,
      raw_model_output: 4.2346,
      is_additively_consistent: true,
      explanation_latency_ms: 15.2,
      top_positive_contributions: [
        { feature: 'V14', contribution: 2.5123, value: -6.488 },
      ],
      top_negative_contributions: [
        { feature: 'V4', contribution: -1.2145, value: 1.25 },
      ],
      all_contributions: { V14: 2.5123, V4: -1.2145 },
      feature_values: { V14: -6.488, V4: 1.25 },
    };

    render(<ShapExplanationView shapData={shapData} />);

    expect(screen.getByText(/TreeSHAP Feature Attribution/i)).toBeInTheDocument();
    expect(screen.getByText(/Consistency:/i)).toBeInTheDocument();
    expect(screen.getByText(/Verified/i)).toBeInTheDocument();
    expect(screen.getByText('+2.5123')).toBeInTheDocument();
  });

  it('LimeExplanationView displays warning when surrogate R2 is low (< 0.5)', () => {
    const limeData = {
      surrogate_score_r2: 0.3421, // Low fidelity
      intercept: 0.0002,
      explanation_latency_ms: 320.0,
      top_supporting_features: [{ rule: 'V14 <= -1.20', weight: 0.04 }],
      top_opposing_features: [{ rule: 'V4 <= 0.85', weight: -0.02 }],
    };

    render(<LimeExplanationView limeData={limeData} />);

    expect(screen.getAllByText(/Low Fidelity/i).length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText(/Surrogate Reliability Warning/i)).toBeInTheDocument();
    expect(screen.getByText('V14 <= -1.20')).toBeInTheDocument();
  });
});
