import React from 'react';
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import { TransactionHistory } from '../components/TransactionHistory';
import * as client from '../api/client';

describe('TransactionHistory Component Tests', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it('renders empty state when no historical transactions exist', async () => {
    vi.spyOn(client, 'fetchTransactions').mockResolvedValue({
      items: [],
      page: 0,
      size: 10,
      total_elements: 0,
      total_pages: 0,
    });

    render(<TransactionHistory />);

    await waitFor(() => {
      expect(screen.getByText(/No transaction analyses recorded yet/i)).toBeInTheDocument();
    });

    expect(screen.getByText(/Audit Transaction History/i)).toBeInTheDocument();
    expect(screen.getByText(/Auditing Policy:/i)).toBeInTheDocument();
  });

  it('renders table rows with transaction details, probability, and verdict', async () => {
    const mockItems = [
      {
        id: '11111111-2222-3333-4444-555555555555',
        transaction_id: 'tx_audit_001',
        created_at: new Date().toISOString(),
        model_name: 'baseline_xgboost',
        fraud_probability: 0.9852,
        decision_threshold: 0.1725,
        verdict: 'FRAUD',
        is_fraud: true,
        inference_latency_ms: 3.4,
      },
    ];

    vi.spyOn(client, 'fetchTransactions').mockResolvedValue({
      items: mockItems,
      page: 0,
      size: 10,
      total_elements: 1,
      total_pages: 1,
    });

    render(<TransactionHistory />);

    await waitFor(() => {
      expect(screen.getByText('tx_audit_001')).toBeInTheDocument();
    });

    expect(screen.getByText('98.52%')).toBeInTheDocument();
    expect(screen.getByText('FRAUD')).toBeInTheDocument();
    expect(screen.getAllByText(/Model Prediction/i).length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText('3.4 ms')).toBeInTheDocument();
  });

  it('displays error alert with retry button when query fails', async () => {
    vi.spyOn(client, 'fetchTransactions').mockRejectedValue(
      new Error('PostgreSQL connection refused')
    );

    render(<TransactionHistory />);

    await waitFor(() => {
      expect(screen.getByText(/Failed to retrieve audit records/i)).toBeInTheDocument();
    });

    expect(screen.getByText(/PostgreSQL connection refused/i)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Retry/i })).toBeInTheDocument();
  });

  it('opens detail inspection modal when Inspect button is clicked and shows feature snapshot', async () => {
    const mockItem = {
      id: '22222222-3333-4444-5555-666666666666',
      transaction_id: 'tx_detail_modal',
      created_at: new Date().toISOString(),
      model_name: 'baseline_xgboost',
      fraud_probability: 0.0012,
      decision_threshold: 0.1725,
      verdict: 'LEGITIMATE',
      is_fraud: false,
      inference_latency_ms: 2.1,
      feature_snapshot: {
        Time: 500,
        Amount: 120.5,
        V1: -0.25,
      },
    };

    vi.spyOn(client, 'fetchTransactions').mockResolvedValue({
      items: [mockItem],
      page: 0,
      size: 10,
      total_elements: 1,
      total_pages: 1,
    });

    vi.spyOn(client, 'fetchTransactionById').mockResolvedValue(mockItem);

    const onLoad = vi.fn();

    render(<TransactionHistory onLoadTransaction={onLoad} />);

    await waitFor(() => {
      expect(screen.getByText('tx_detail_modal')).toBeInTheDocument();
    });

    const inspectBtn = screen.getByRole('button', { name: /Inspect/i });
    fireEvent.click(inspectBtn);

    await waitFor(() => {
      expect(screen.getByText(/Transaction Audit Detail/i)).toBeInTheDocument();
    });

    expect(screen.getByText(/Audit Feature Snapshot/i)).toBeInTheDocument();
    expect(screen.getByText('Amount:')).toBeInTheDocument();
    expect(screen.getByText('120.500')).toBeInTheDocument();

    const loadBtn = screen.getByRole('button', { name: /Load Features Into Form/i });
    fireEvent.click(loadBtn);

    expect(onLoad).toHaveBeenCalledWith(mockItem.feature_snapshot, 'tx_detail_modal');
  });
});
