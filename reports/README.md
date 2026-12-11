# FinGuard-XAI Reports Directory

This directory stores generated evaluation reports, charts, and benchmarking outputs:

- `model_comparison_table.csv`: Complete metrics comparison across XGBoost, LightGBM, CatBoost, and MLP baseline.
- `latency_benchmarks.json`: Detailed latency percentiles (p50, p95, p99) disaggregated into:
  - Prediction-only latency
  - TreeSHAP explanation latency
  - Combined prediction-plus-explanation serving latency (Target: < 5 ms)
  - LIME explanation latency
- `explanation_stability_report.json`: Quantitative stability metrics under input perturbation (Top-k Jaccard, Spearman correlation, Attribution cosine similarity).
