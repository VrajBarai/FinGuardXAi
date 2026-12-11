# FinGuard-XAI Artifacts Directory

This directory stores serialized models and experiment metadata generated during training:

- `champion_model.joblib`: Serialized champion gradient boosting model.
- `robust_scaler.joblib`: Serialized RobustScaler fitted strictly on training data.
- `metadata.json`: Comprehensive model registry metadata including:
  - Exact data hashes and feature names
  - Cross-validation metric summaries (PR-AUC, ROC-AUC, F1, MCC)
  - Calibrated decision threshold ($T^*$) determined on validation data
  - Training timestamps and library versions
- `background_summary.npy`: Precomputed background data sample for TreeSHAP/KernelSHAP reference values.
