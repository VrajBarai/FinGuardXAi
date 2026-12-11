"""FinGuard-XAI Models and Evaluation Package."""
from .evaluation import (
    EvaluationMetrics,
    evaluate_predictions,
    find_optimal_threshold,
)
from .trainer import (
    DEFAULT_XGB_PARAMS,
    DEFAULT_LGBM_PARAMS,
    DEFAULT_CATBOOST_PARAMS,
    DEFAULT_MLP_PARAMS,
    MLPConvergenceInfo,
    ResamplingDistribution,
    train_baseline_xgboost,
    train_smote_tomek_xgboost,
    train_class_weighted_xgboost,
    train_lightgbm,
    train_catboost,
    train_mlp,
)

__all__ = [
    "EvaluationMetrics",
    "evaluate_predictions",
    "find_optimal_threshold",
    "DEFAULT_XGB_PARAMS",
    "DEFAULT_LGBM_PARAMS",
    "DEFAULT_CATBOOST_PARAMS",
    "DEFAULT_MLP_PARAMS",
    "MLPConvergenceInfo",
    "ResamplingDistribution",
    "train_baseline_xgboost",
    "train_smote_tomek_xgboost",
    "train_class_weighted_xgboost",
    "train_lightgbm",
    "train_catboost",
    "train_mlp",
]
