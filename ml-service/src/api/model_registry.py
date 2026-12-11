"""Model Registry and Inference Engine for FinGuard-XAI Microservice.

Manages:
- Single-point lifecycle artifact loading during FastAPI lifespan startup.
- Leakage-safe, frozen feature preprocessing (RobustScaler for Amount, StandardScaler for Time).
- High-efficiency NumPy serving path for low-latency inference.
- Explainability dispatching (TreeSHAP and LIME).
- Service readiness and health diagnostics.
"""

from datetime import datetime, timezone
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple
import joblib
import numpy as np
import pandas as pd

from explainability import TreeSHAPExplainer, FinGuardLIMEExplainer
from .schemas import (
    FEATURE_COLUMNS,
    FeatureContribution,
    HealthResponse,
    LimeExplanationResponse,
    LimeRuleWeight,
    ModelInfo,
    PredictionResponse,
    ShapExplanationResponse,
    TransactionFeatures,
)


class ModelNotFoundError(Exception):
    """Raised when an unrecognized model is requested."""
    def __init__(self, requested_name: str, available_models: List[str]):
        self.requested_name = requested_name
        self.available_models = available_models
        super().__init__(
            f"Requested model '{requested_name}' is not recognized. "
            f"Available models: {available_models}."
        )


class ModelNotReadyError(Exception):
    """Raised when the service is queried before artifacts are loaded or if loading failed."""
    def __init__(self, message: str):
        self.message = message
        super().__init__(message)


class ExplainerNotSupportedError(Exception):
    """Raised when an explainer is requested for an incompatible model architecture."""
    def __init__(self, model_name: str, explainer: str):
        self.model_name = model_name
        self.explainer = explainer
        super().__init__(
            f"Explanation method '{explainer}' is not supported for model '{model_name}'."
        )


CAVEATS_SHAP = [
    "Feature attribution reflects marginal statistical contribution to the model's decision output; it does NOT establish real-world causality.",
    "TreeSHAP attributions are computed in raw margin / log-odds space. The fraud probability is derived via the logistic sigmoid transform: P = 1 / (1 + exp(-margin)).",
    "Features V1-V28 are anonymized principal components derived via PCA from sensitive financial transactions.",
    "Amount and Time features have been transformed using frozen training scalers (RobustScaler on Amount, StandardScaler on Time).",
]

CAVEATS_LIME = [
    "LIME feature weights reflect a local linear surrogate model fitted on perturbed instances; they do NOT establish real-world causality.",
    "LIME explanations exhibit Monte Carlo sampling variance across repeated evaluations on identical transactions.",
    "Features V1-V28 are anonymized principal components derived via PCA.",
    "Surrogate rule bounds reflect local neighborhood discretization and may vary slightly with sampling density.",
]

LATENCY_WARNING_LIME = (
    "LIME requires iterative perturbation sampling and local linear surrogate fitting, "
    "introducing substantial computational latency (~150-500ms). It is intended for post-hoc "
    "audit trails and investigations, rather than ultra-low-latency real-time transaction screening."
)


class ModelRegistry:
    """Thread-safe, singleton model registry and inference execution manager."""

    def __init__(self, project_root: Optional[Path] = None):
        self.project_root = project_root or Path(__file__).resolve().parent.parent.parent.parent
        self.artifacts_dir = self.project_root / "artifacts"
        self.models_dir = self.artifacts_dir / "models"
        self.prep_dir = self.artifacts_dir / "preprocessing"

        # State flags
        self.is_ready: bool = False
        self.startup_time: Optional[float] = None
        self.load_errors: Dict[str, str] = {}

        # Preprocessing parameters
        self.amount_center: float = 22.0
        self.amount_scale: float = 71.83
        self.time_mean: float = 94898.2115
        self.time_scale: float = 47489.8121
        self.preprocessor_loaded: bool = False

        # Models & explainers
        self.models: Dict[str, Any] = {}
        self.shap_explainers: Dict[str, TreeSHAPExplainer] = {}
        self.lime_explainer: Optional[FinGuardLIMEExplainer] = None
        self.default_model: str = "baseline_xgboost"

        # Model metadata definitions
        self.model_metadata: Dict[str, Dict[str, Any]] = {
            "baseline_xgboost": {
                "name": "Baseline XGBoost",
                "architecture": "Histogram-based Gradient Boosted Decision Trees (hist)",
                "default_threshold": 0.5,
                "optimal_threshold": 0.1725,
                "supported_explainers": ["shap", "lime"],
                "path": self.models_dir / "baseline_xgboost.joblib",
                "metrics_summary": {
                    "pr_auc": 0.8204,
                    "roc_auc": 0.9755,
                    "f1_at_optimal_threshold": 0.8529,
                    "precision_at_optimal_threshold": 0.9355,
                    "recall_at_optimal_threshold": 0.7838,
                },
            },
            "catboost": {
                "name": "CatBoost",
                "architecture": "Symmetric Oblivious Decision Trees",
                "default_threshold": 0.5,
                "optimal_threshold": 0.5468,
                "supported_explainers": ["shap", "lime"],
                "path": self.models_dir / "phase4" / "catboost_model.joblib",
                "metrics_summary": {
                    "pr_auc": 0.8183,
                    "roc_auc": 0.9754,
                    "f1_at_optimal_threshold": 0.8550,
                    "precision_at_optimal_threshold": 0.9825,
                    "recall_at_optimal_threshold": 0.7568,
                },
            },
            "lightgbm": {
                "name": "LightGBM",
                "architecture": "Histogram Leaf-wise Gradient Boosted Trees",
                "default_threshold": 0.5,
                "optimal_threshold": 0.9752,
                "supported_explainers": ["shap", "lime"],
                "path": self.models_dir / "phase4" / "lightgbm_model.joblib",
                "metrics_summary": {
                    "pr_auc": 0.3230,
                    "roc_auc": 0.7896,
                    "f1_at_optimal_threshold": 0.5029,
                    "precision_at_optimal_threshold": 0.4356,
                    "recall_at_optimal_threshold": 0.5946,
                },
            },
            "mlp": {
                "name": "Scikit-Learn MLP",
                "architecture": "Multi-Layer Perceptron Neural Network (64, 32)",
                "default_threshold": 0.5,
                "optimal_threshold": 0.8176,
                "supported_explainers": ["lime"],
                "path": self.models_dir / "phase4" / "mlp_model.joblib",
                "metrics_summary": {
                    "pr_auc": 0.7821,
                    "roc_auc": 0.9849,
                    "f1_at_optimal_threshold": 0.7737,
                    "precision_at_optimal_threshold": 0.8413,
                    "recall_at_optimal_threshold": 0.7162,
                },
            },
        }

    def load_artifacts(self) -> None:
        """Loads frozen scalers, model artifacts, and pre-initializes explainers once on startup."""
        self.startup_time = time.time()
        self.load_errors.clear()

        # 1. Load Preprocessor Parameters
        try:
            amt_scaler_path = self.prep_dir / "amount_scaler.joblib"
            time_scaler_path = self.prep_dir / "time_scaler.joblib"

            if amt_scaler_path.exists() and time_scaler_path.exists():
                amt_scaler = joblib.load(amt_scaler_path)
                time_scaler = joblib.load(time_scaler_path)
                self.amount_center = float(amt_scaler.center_[0])
                self.amount_scale = float(amt_scaler.scale_[0])
                self.time_mean = float(time_scaler.mean_[0])
                self.time_scale = float(time_scaler.scale_[0])
                self.preprocessor_loaded = True
            else:
                self.load_errors["preprocessor"] = "Scaler artifacts missing in artifacts/preprocessing"
        except Exception as e:
            self.load_errors["preprocessor"] = f"Failed to load scalers: {str(e)}"

        # 2. Load Models and Build TreeSHAP Explainers
        for model_id, meta in self.model_metadata.items():
            model_path: Path = meta["path"]
            if not model_path.exists():
                self.load_errors[model_id] = f"Artifact not found at {model_path}"
                continue

            try:
                model = joblib.load(model_path)
                self.models[model_id] = model

                # Pre-initialize TreeSHAP explainer for tree ensembles
                if "shap" in meta["supported_explainers"]:
                    self.shap_explainers[model_id] = TreeSHAPExplainer(
                        model=model,
                        model_name=meta["name"],
                        feature_names=FEATURE_COLUMNS,
                    )
            except Exception as e:
                self.load_errors[model_id] = f"Failed to load model {model_id}: {str(e)}"

        # 3. Initialize LIME Explainer with Background Sample
        try:
            bg_path = self.prep_dir / "lime_background.joblib"
            train_csv_path = self.project_root / "data" / "processed" / "preprocessed" / "train.csv"

            if bg_path.exists():
                bg_sample = joblib.load(bg_path)
            elif train_csv_path.exists():
                train_df = pd.read_csv(train_csv_path)
                drop_cols = [c for c in ["Class"] if c in train_df.columns]
                X_train = train_df.drop(columns=drop_cols)
                bg_sample = X_train.sample(n=min(500, len(X_train)), random_state=42)
                # Cache for future instantaneous startup
                try:
                    joblib.dump(bg_sample, bg_path)
                except Exception:
                    pass
            else:
                # Synthetic reference centered on standardized feature space
                bg_sample = np.zeros((100, 30), dtype=np.float64)

            self.lime_explainer = FinGuardLIMEExplainer(
                training_data=bg_sample,
                feature_names=FEATURE_COLUMNS,
                class_names=["Legitimate", "Fraud"],
                random_state=42,
            )
        except Exception as e:
            self.load_errors["lime"] = f"Failed to initialize LIME explainer: {str(e)}"

        # Readiness is True if default model and preprocessor are available
        self.is_ready = bool(
            self.preprocessor_loaded
            and self.default_model in self.models
        )

    def preprocess_features(
        self, features: TransactionFeatures
    ) -> Tuple[np.ndarray, pd.DataFrame]:
        """Applies frozen training scalers without data leakage.
        
        Transforms:
        - Time: StandardScaler: (Time - time_mean) / time_scale
        - Amount: RobustScaler: (Amount - amount_center) / amount_scale
        - V1-V28: Identity / Unchanged
        
        Returns:
            arr_2d: 2D NumPy array with shape (1, 30) for fast inference.
            df_1row: 1-row pandas DataFrame with preserved column schema for explainers.
        """
        raw_vec = features.to_array()  # (30,)
        scaled_vec = raw_vec.copy()

        # Transform Time (index 0) and Amount (index 29)
        scaled_vec[0] = (raw_vec[0] - self.time_mean) / self.time_scale
        scaled_vec[29] = (raw_vec[29] - self.amount_center) / self.amount_scale

        arr_2d = scaled_vec.reshape(1, -1)
        df_1row = pd.DataFrame(arr_2d, columns=FEATURE_COLUMNS)
        return arr_2d, df_1row

    def get_model(self, model_name: Optional[str] = None) -> Tuple[str, Any, float]:
        """Retrieves model by identifier, verifying readiness and validating name."""
        if not self.is_ready:
            err = self.load_errors.get(self.default_model, "Model artifacts not loaded.")
            raise ModelNotReadyError(f"Inference service is not ready: {err}")

        target_name = (model_name or self.default_model).strip().lower()
        if target_name not in self.models:
            available = list(self.models.keys())
            raise ModelNotFoundError(target_name, available)

        meta = self.model_metadata.get(target_name, {})
        opt_thresh = meta.get("optimal_threshold", 0.5)
        return target_name, self.models[target_name], opt_thresh

    def predict(
        self,
        features: TransactionFeatures,
        model_name: Optional[str] = None,
        threshold: Optional[float] = None,
        transaction_id: Optional[str] = None,
    ) -> PredictionResponse:
        """Executes fraud inference via high-efficiency NumPy serving path."""
        t0 = time.perf_counter()

        model_id, model, opt_thresh = self.get_model(model_name)
        active_threshold = threshold if threshold is not None else opt_thresh
        tx_id = transaction_id or f"tx_{int(time.time() * 1000)}"

        # Preprocess features
        arr_2d, df_1row = self.preprocess_features(features)

        # High-efficiency inference path
        try:
            # NumPy 2D array prediction
            prob = float(model.predict_proba(arr_2d)[0, 1])
        except Exception:
            # Fallback to DataFrame if model strictly enforces column metadata
            prob = float(model.predict_proba(df_1row)[0, 1])

        pred_class = int(prob >= active_threshold)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return PredictionResponse(
            transaction_id=tx_id,
            model_name=model_id,
            fraud_probability=prob,
            predicted_class=pred_class,
            threshold=float(active_threshold),
            is_fraud=bool(pred_class == 1),
            latency_ms=round(latency_ms, 3),
        )

    def explain_shap(
        self,
        features: TransactionFeatures,
        model_name: Optional[str] = None,
        threshold: Optional[float] = None,
        top_k: int = 5,
        transaction_id: Optional[str] = None,
    ) -> ShapExplanationResponse:
        """Generates local TreeSHAP feature attributions and verifies margin additive consistency."""
        t0_total = time.perf_counter()

        model_id, model, opt_thresh = self.get_model(model_name)
        if model_id not in self.shap_explainers:
            raise ExplainerNotSupportedError(model_id, "TreeSHAP")

        active_threshold = threshold if threshold is not None else opt_thresh
        tx_id = transaction_id or f"tx_{int(time.time() * 1000)}"

        # Preprocess features
        arr_2d, df_1row = self.preprocess_features(features)

        # Measure prediction latency separately
        t0_pred = time.perf_counter()
        prob = float(model.predict_proba(arr_2d)[0, 1])
        pred_class = int(prob >= active_threshold)
        pred_latency_ms = (time.perf_counter() - t0_pred) * 1000.0

        # Measure TreeSHAP explanation latency separately
        t0_exp = time.perf_counter()
        explainer = self.shap_explainers[model_id]
        local_exp = explainer.explain_instance(
            row=df_1row,
            transaction_id=tx_id,
            threshold=active_threshold,
            top_k=top_k,
        )
        exp_latency_ms = (time.perf_counter() - t0_exp) * 1000.0
        total_latency_ms = (time.perf_counter() - t0_total) * 1000.0

        # Format contributions
        top_pos = [
            FeatureContribution(
                feature=feat,
                contribution=float(val),
                value=float(local_exp.feature_values.get(feat, 0.0)),
            )
            for feat, val in local_exp.top_positive_features
        ]
        top_neg = [
            FeatureContribution(
                feature=feat,
                contribution=float(val),
                value=float(local_exp.feature_values.get(feat, 0.0)),
            )
            for feat, val in local_exp.top_negative_features
        ]

        return ShapExplanationResponse(
            transaction_id=tx_id,
            model_name=model_id,
            fraud_probability=prob,
            predicted_class=pred_class,
            threshold=float(active_threshold),
            explanation_method="TreeSHAP",
            output_space="raw margin / log-odds",
            base_value=float(local_exp.base_value),
            raw_model_output=float(local_exp.raw_model_output),
            additive_sum=float(local_exp.additive_sum),
            additive_difference=float(local_exp.additive_difference),
            is_additively_consistent=bool(local_exp.is_additively_consistent),
            top_positive_contributions=top_pos,
            top_negative_contributions=top_neg,
            all_contributions=local_exp.feature_contributions,
            feature_values=local_exp.feature_values,
            prediction_latency_ms=round(pred_latency_ms, 3),
            explanation_latency_ms=round(exp_latency_ms, 3),
            total_latency_ms=round(total_latency_ms, 3),
            caveats=CAVEATS_SHAP,
        )

    def explain_lime(
        self,
        features: TransactionFeatures,
        model_name: Optional[str] = None,
        threshold: Optional[float] = None,
        num_features: int = 8,
        num_samples: int = 500,
        transaction_id: Optional[str] = None,
    ) -> LimeExplanationResponse:
        """Generates local LIME surrogate explanation with safety bounds on perturbation samples."""
        t0_total = time.perf_counter()

        model_id, model, opt_thresh = self.get_model(model_name)
        if self.lime_explainer is None:
            raise ModelNotReadyError("LIME explainer is not initialized.")

        active_threshold = threshold if threshold is not None else opt_thresh
        tx_id = transaction_id or f"tx_{int(time.time() * 1000)}"

        # Clamp num_samples between 50 and 2000 to safeguard against timeout/DoS
        safe_num_samples = max(50, min(num_samples, 2000))
        safe_num_features = max(1, min(num_features, 28))

        # Preprocess features
        arr_2d, df_1row = self.preprocess_features(features)

        # Measure prediction latency separately
        t0_pred = time.perf_counter()
        prob = float(model.predict_proba(arr_2d)[0, 1])
        pred_class = int(prob >= active_threshold)
        pred_latency_ms = (time.perf_counter() - t0_pred) * 1000.0

        # Measure LIME explanation latency separately
        t0_exp = time.perf_counter()
        lime_res = self.lime_explainer.explain_instance(
            row=df_1row,
            model=model,
            transaction_id=tx_id,
            model_name=model_id,
            threshold=active_threshold,
            num_features=safe_num_features,
            num_samples=safe_num_samples,
        )
        exp_latency_ms = (time.perf_counter() - t0_exp) * 1000.0
        total_latency_ms = (time.perf_counter() - t0_total) * 1000.0

        top_supp = [LimeRuleWeight(rule=r, weight=float(w)) for r, w in lime_res.top_supporting_features]
        top_opp = [LimeRuleWeight(rule=r, weight=float(w)) for r, w in lime_res.top_opposing_features]
        all_weights = [LimeRuleWeight(rule=r, weight=float(w)) for r, w in lime_res.all_weights]

        return LimeExplanationResponse(
            transaction_id=tx_id,
            model_name=model_id,
            fraud_probability=prob,
            predicted_class=pred_class,
            threshold=float(active_threshold),
            explanation_method="LIME (Local Interpretable Model-agnostic Explanations)",
            output_space="local linear surrogate fraud probability space",
            intercept=float(lime_res.intercept),
            surrogate_score_r2=float(lime_res.score),
            top_supporting_features=top_supp,
            top_opposing_features=top_opp,
            all_weights=all_weights,
            prediction_latency_ms=round(pred_latency_ms, 3),
            explanation_latency_ms=round(exp_latency_ms, 3),
            total_latency_ms=round(total_latency_ms, 3),
            latency_warning=LATENCY_WARNING_LIME,
            caveats=CAVEATS_LIME,
        )

    def list_models(self) -> List[ModelInfo]:
        """Returns details and capabilities for all supported models."""
        infos: List[ModelInfo] = []
        for model_id, meta in self.model_metadata.items():
            if model_id in self.models:
                infos.append(
                    ModelInfo(
                        id=model_id,
                        name=meta["name"],
                        is_default=(model_id == self.default_model),
                        architecture=meta["architecture"],
                        default_threshold=meta["default_threshold"],
                        optimal_threshold=meta["optimal_threshold"],
                        supported_explainers=meta["supported_explainers"],
                        feature_count=30,
                        metrics_summary=meta["metrics_summary"],
                    )
                )
        return infos

    def get_health(self) -> HealthResponse:
        """Returns health status, uptime, and artifact readiness."""
        uptime = (time.time() - self.startup_time) if self.startup_time else 0.0
        status = "healthy" if self.is_ready else "unhealthy"

        return HealthResponse(
            status=status,
            service="FinGuard-XAI ML Inference Service",
            version="0.1.0",
            ready=self.is_ready,
            uptime_seconds=round(uptime, 2),
            models_loaded=bool(len(self.models) > 0),
            loaded_models=list(self.models.keys()),
            default_model=self.default_model,
            preprocessor_loaded=self.preprocessor_loaded,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )
