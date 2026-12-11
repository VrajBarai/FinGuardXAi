-- V1: Create transaction analyses persistence table for FinGuard-XAI
-- Stores completed fraud analyses for auditability and historical tracking.
-- Note: Does NOT store ground-truth labels. Verdict represents model inference outcome.
-- Sensitive card data (PAN, CVV, passwords) is never stored. Feature snapshot preserves Kaggle PCA features.

CREATE TABLE IF NOT EXISTS transaction_analyses (
    id UUID PRIMARY KEY,
    transaction_id VARCHAR(64) NOT NULL,
    analysis_timestamp TIMESTAMP WITH TIME ZONE NOT NULL,
    model_name VARCHAR(64) NOT NULL,
    decision_threshold DOUBLE PRECISION NOT NULL,
    fraud_probability DOUBLE PRECISION NOT NULL,
    predicted_class INTEGER NOT NULL,
    verdict VARCHAR(20) NOT NULL,
    inference_latency_ms DOUBLE PRECISION,
    analysis_status VARCHAR(20) NOT NULL,
    feature_snapshot TEXT NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT uq_tx_analysis_tx_model UNIQUE (transaction_id, model_name)
);

CREATE INDEX IF NOT EXISTS idx_tx_analysis_tx_id ON transaction_analyses (transaction_id);
CREATE INDEX IF NOT EXISTS idx_tx_analysis_created_at ON transaction_analyses (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_tx_analysis_verdict ON transaction_analyses (verdict);
CREATE INDEX IF NOT EXISTS idx_tx_analysis_model_name ON transaction_analyses (model_name);
