"""Model Training Pipelines for FinGuard-XAI Phase 3 and Phase 4.

Implements:
1. Baseline XGBoost: trained directly on original imbalanced training partition.
2. SMOTE-Tomek XGBoost: trained on SMOTE-Tomek resampled training partition.
3. Class-Weighted XGBoost: trained on original imbalanced training partition with scale_pos_weight.
4. LightGBM: gradient-boosted decision trees using histogram-based leaf-wise/depth-wise splitting.
5. CatBoost: gradient-boosted decision trees using symmetric oblivious trees.
6. Multi-Layer Perceptron (MLP): feed-forward neural network using scikit-learn.

Enforces strict leakage-prevention: resampling and weight calculation apply exclusively to training data.
"""

from dataclasses import dataclass, asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Dict, Any, Tuple, Optional
import warnings

from catboost import CatBoostClassifier
from imblearn.combine import SMOTETomek
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import TomekLinks
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier
import xgboost as xgb

from .evaluation import EvaluationMetrics, evaluate_predictions, find_optimal_threshold


DEFAULT_XGB_PARAMS: Dict[str, Any] = {
    "n_estimators": 100,
    "max_depth": 5,
    "learning_rate": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "tree_method": "hist",
    "random_state": 42,
    "eval_metric": "logloss",
    "n_jobs": -1,
}

DEFAULT_LGBM_PARAMS: Dict[str, Any] = {
    "n_estimators": 100,
    "max_depth": 5,
    "num_leaves": 31,
    "learning_rate": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": 42,
    "n_jobs": -1,
    "verbose": -1,
}

DEFAULT_CATBOOST_PARAMS: Dict[str, Any] = {
    "iterations": 100,
    "depth": 5,
    "learning_rate": 0.1,
    "random_seed": 42,
    "thread_count": -1,
    "verbose": False,
}

DEFAULT_MLP_PARAMS: Dict[str, Any] = {
    "hidden_layer_sizes": (64, 32),
    "activation": "relu",
    "solver": "adam",
    "alpha": 0.0001,
    "batch_size": 256,
    "learning_rate_init": 0.001,
    "max_iter": 50,
    "random_state": 42,
    "early_stopping": True,
    "validation_fraction": 0.1,
    "n_iter_no_change": 5,
    "verbose": False,
}


@dataclass
class MLPConvergenceInfo:
    """Diagnostic details regarding MLP training convergence."""
    n_iter: int
    max_iter: int
    loss: float
    best_loss: Optional[float]
    converged: bool
    warning_message: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ResamplingDistribution:
    """Summary of class distribution before and after resampling."""
    before_counts: Dict[str, int]
    before_frauds: int
    before_legit: int
    before_total: int
    after_counts: Dict[str, int]
    after_frauds: int
    after_legit: int
    after_total: int
    resampling_duration_sec: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def train_baseline_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    params: Optional[Dict[str, Any]] = None,
) -> Tuple[xgb.XGBClassifier, float]:
    """Trains baseline XGBoost on original imbalanced training data."""
    xgb_params = dict(DEFAULT_XGB_PARAMS)
    if params:
        xgb_params.update(params)

    model = xgb.XGBClassifier(**xgb_params)
    start_time = time.time()
    model.fit(X_train, y_train)
    duration = time.time() - start_time

    return model, duration


def train_smote_tomek_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    xgb_params: Optional[Dict[str, Any]] = None,
    smote_k_neighbors: int = 5,
    random_seed: int = 42,
    sampling_strategy: Any = "auto",
) -> Tuple[xgb.XGBClassifier, ResamplingDistribution, float]:
    """Applies SMOTE-Tomek to training data and trains XGBoost on the resampled data."""
    # 1. Resampling
    start_resample = time.time()
    before_counts = y_train.value_counts().to_dict()
    before_legit = before_counts.get(0, 0)
    before_fraud = before_counts.get(1, 0)

    smote = SMOTE(
        k_neighbors=smote_k_neighbors,
        sampling_strategy=sampling_strategy,
        random_state=random_seed,
    )
    tomek = TomekLinks(n_jobs=-1)
    smote_tomek = SMOTETomek(
        smote=smote,
        tomek=tomek,
        random_state=random_seed,
    )

    resampled = smote_tomek.fit_resample(X_train, y_train)
    X_resampled, y_resampled = resampled[0], resampled[1]
    resample_duration = time.time() - start_resample

    after_legit = int((y_resampled == 0).sum())
    after_fraud = int((y_resampled == 1).sum())

    resampling_dist = ResamplingDistribution(
        before_counts={"legitimate": before_legit, "fraud": before_fraud},
        before_frauds=before_fraud,
        before_legit=before_legit,
        before_total=len(y_train),
        after_counts={"legitimate": after_legit, "fraud": after_fraud},
        after_frauds=after_fraud,
        after_legit=after_legit,
        after_total=len(y_resampled),
        resampling_duration_sec=resample_duration,
    )

    # 2. Train XGBoost on resampled data
    model_params = dict(DEFAULT_XGB_PARAMS)
    if xgb_params:
        model_params.update(xgb_params)
    model_params["random_state"] = random_seed

    model = xgb.XGBClassifier(**model_params)
    start_train = time.time()
    model.fit(X_resampled, y_resampled)
    train_duration = time.time() - start_train
    total_duration = resample_duration + train_duration

    return model, resampling_dist, total_duration


def train_class_weighted_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    params: Optional[Dict[str, Any]] = None,
) -> Tuple[xgb.XGBClassifier, float, float]:
    """Trains class-weighted XGBoost on original training data with scale_pos_weight = N_neg / N_pos."""
    n_neg = (y_train == 0).sum()
    n_pos = (y_train == 1).sum()
    scale_pos_weight = float(n_neg / n_pos) if n_pos > 0 else 1.0

    xgb_params = dict(DEFAULT_XGB_PARAMS)
    if params:
        xgb_params.update(params)
    xgb_params["scale_pos_weight"] = scale_pos_weight

    model = xgb.XGBClassifier(**xgb_params)
    start_time = time.time()
    model.fit(X_train, y_train)
    duration = time.time() - start_time

    return model, duration, scale_pos_weight


def train_lightgbm(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    params: Optional[Dict[str, Any]] = None,
    eval_set: Optional[list] = None,
    early_stopping_rounds: Optional[int] = None,
) -> Tuple[lgb.LGBMClassifier, float]:
    """Trains LightGBM classifier on training data."""
    lgbm_params = dict(DEFAULT_LGBM_PARAMS)
    if params:
        lgbm_params.update(params)

    model = lgb.LGBMClassifier(**lgbm_params)
    callbacks = []
    if early_stopping_rounds and eval_set:
        callbacks.append(lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=False))

    start_time = time.time()
    if eval_set:
        model.fit(X_train, y_train, eval_set=eval_set, callbacks=callbacks if callbacks else None)
    else:
        model.fit(X_train, y_train)
    duration = time.time() - start_time

    return model, duration


def train_catboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    params: Optional[Dict[str, Any]] = None,
    eval_set: Optional[Any] = None,
    early_stopping_rounds: Optional[int] = None,
) -> Tuple[CatBoostClassifier, float]:
    """Trains CatBoost classifier on training data."""
    cb_params = dict(DEFAULT_CATBOOST_PARAMS)
    if params:
        cb_params.update(params)

    if early_stopping_rounds and eval_set:
        cb_params["early_stopping_rounds"] = early_stopping_rounds

    model = CatBoostClassifier(**cb_params)
    start_time = time.time()
    if eval_set:
        model.fit(X_train, y_train, eval_set=eval_set, verbose=False)
    else:
        model.fit(X_train, y_train, verbose=False)
    duration = time.time() - start_time

    return model, duration


def train_mlp(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    params: Optional[Dict[str, Any]] = None,
) -> Tuple[MLPClassifier, float, MLPConvergenceInfo]:
    """Trains scikit-learn MLPClassifier on training data and monitors convergence."""
    mlp_params = dict(DEFAULT_MLP_PARAMS)
    if params:
        mlp_params.update(params)

    model = MLPClassifier(**mlp_params)
    start_time = time.time()
    warning_caught = None
    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always", category=ConvergenceWarning)
        model.fit(X_train, y_train)
        for w in caught_warnings:
            if issubclass(w.category, ConvergenceWarning):
                warning_caught = str(w.message)

    duration = time.time() - start_time

    n_iter = getattr(model, "n_iter_", 0)
    max_iter = mlp_params.get("max_iter", 50)
    converged = (n_iter < max_iter) and (warning_caught is None)
    best_loss = getattr(model, "best_loss_", None)
    loss = float(getattr(model, "loss_", 0.0))

    info = MLPConvergenceInfo(
        n_iter=n_iter,
        max_iter=max_iter,
        loss=loss,
        best_loss=float(best_loss) if best_loss is not None else None,
        converged=converged,
        warning_message=warning_caught,
    )

    return model, duration, info
