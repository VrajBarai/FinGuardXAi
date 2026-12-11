"""Pydantic Request and Response Schemas for FinGuard-XAI API.

Validates:
- Exact 30 feature columns: Time, V1-V28, Amount.
- Strictly finite numeric values (rejects NaN, Inf, -Inf).
- Forbids extraneous fields (e.g., ground-truth 'Class' is strictly rejected).
- Documents that V1-V28 are anonymized PCA components.
"""

from datetime import datetime, timezone
import math
from typing import Any, Dict, List, Optional
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


FEATURE_V_COLS = [f"V{i}" for i in range(1, 29)]
FEATURE_COLUMNS = ["Time"] + FEATURE_V_COLS + ["Amount"]


class TransactionFeatures(BaseModel):
    """Transaction input features containing exact 30 benchmark columns.
    
    V1-V28 are anonymized PCA components obtained through dimensionality reduction
    due to confidentiality constraints on customer financial records.
    Time represents seconds elapsed since the dataset initial transaction.
    Amount represents raw transaction amount before robust scaling.
    """
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "Time": 406.0,
                "V1": -2.3122,
                "V2": 1.9519,
                "V3": -1.6098,
                "V4": 3.9979,
                "V5": -0.5221,
                "V6": -1.4265,
                "V7": -2.5373,
                "V8": 1.3916,
                "V9": -2.7700,
                "V10": -2.7722,
                "V11": 3.2020,
                "V12": -2.8999,
                "V13": -0.5952,
                "V14": -4.2892,
                "V15": 0.3897,
                "V16": -1.1407,
                "V17": -2.8300,
                "V18": -0.0168,
                "V19": 0.4169,
                "V20": 0.1269,
                "V21": 0.5172,
                "V22": -0.0350,
                "V23": -0.4652,
                "V24": 0.3201,
                "V25": 0.0445,
                "V26": 0.1778,
                "V27": 0.2611,
                "V28": -0.1432,
                "Amount": 239.93,
            }
        },
    )

    Time: float = Field(..., ge=0.0, description="Seconds elapsed since the initial reference transaction.")
    V1: float = Field(..., description="Anonymized PCA component V1.")
    V2: float = Field(..., description="Anonymized PCA component V2.")
    V3: float = Field(..., description="Anonymized PCA component V3.")
    V4: float = Field(..., description="Anonymized PCA component V4.")
    V5: float = Field(..., description="Anonymized PCA component V5.")
    V6: float = Field(..., description="Anonymized PCA component V6.")
    V7: float = Field(..., description="Anonymized PCA component V7.")
    V8: float = Field(..., description="Anonymized PCA component V8.")
    V9: float = Field(..., description="Anonymized PCA component V9.")
    V10: float = Field(..., description="Anonymized PCA component V10.")
    V11: float = Field(..., description="Anonymized PCA component V11.")
    V12: float = Field(..., description="Anonymized PCA component V12.")
    V13: float = Field(..., description="Anonymized PCA component V13.")
    V14: float = Field(..., description="Anonymized PCA component V14.")
    V15: float = Field(..., description="Anonymized PCA component V15.")
    V16: float = Field(..., description="Anonymized PCA component V16.")
    V17: float = Field(..., description="Anonymized PCA component V17.")
    V18: float = Field(..., description="Anonymized PCA component V18.")
    V19: float = Field(..., description="Anonymized PCA component V19.")
    V20: float = Field(..., description="Anonymized PCA component V20.")
    V21: float = Field(..., description="Anonymized PCA component V21.")
    V22: float = Field(..., description="Anonymized PCA component V22.")
    V23: float = Field(..., description="Anonymized PCA component V23.")
    V24: float = Field(..., description="Anonymized PCA component V24.")
    V25: float = Field(..., description="Anonymized PCA component V25.")
    V26: float = Field(..., description="Anonymized PCA component V26.")
    V27: float = Field(..., description="Anonymized PCA component V27.")
    V28: float = Field(..., description="Anonymized PCA component V28.")
    Amount: float = Field(..., ge=0.0, description="Raw transaction currency amount (unscaled).")

    @field_validator("*", mode="after")
    @classmethod
    def validate_finite_floats(cls, v: Any) -> float:
        """Ensures every feature is a finite float (no NaN, inf, or -inf)."""
        if isinstance(v, (int, float)):
            if math.isnan(v) or math.isinf(v):
                raise ValueError("Feature value must be a finite numeric value (NaN and Inf are prohibited).")
            return float(v)
        raise ValueError("Feature value must be a numeric float.")

    def to_dict(self) -> Dict[str, float]:
        """Returns features in exact expected order."""
        return {col: getattr(self, col) for col in FEATURE_COLUMNS}

    def to_array(self) -> np.ndarray:
        """Returns ordered 1D NumPy float64 vector of all 30 features."""
        return np.array([getattr(self, col) for col in FEATURE_COLUMNS], dtype=np.float64)


# ============================================================================
# Prediction Schemas
# ============================================================================

class PredictionRequest(BaseModel):
    """Request payload for fraud prediction."""
    model_config = ConfigDict(extra="forbid")

    transaction: TransactionFeatures = Field(
        ..., description="30 raw feature values for the credit card transaction."
    )
    transaction_id: Optional[str] = Field(
        default=None, description="Optional caller-specified transaction identifier."
    )
    model_name: Optional[str] = Field(
        default="baseline_xgboost",
        description="Model identifier to invoke. Defaults to 'baseline_xgboost'. Supported: 'baseline_xgboost', 'catboost', 'lightgbm'.",
    )
    threshold: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Custom decision threshold in [0.0, 1.0]. If omitted, the model's calibrated optimal threshold is used.",
    )


class PredictionResponse(BaseModel):
    """Response payload for fraud prediction."""
    transaction_id: str = Field(..., description="Unique transaction identifier.")
    model_name: str = Field(..., description="Model identifier used for inference.")
    fraud_probability: float = Field(..., description="Calibrated probability of fraudulent activity P(Fraud | X).")
    predicted_class: int = Field(..., description="Binary classification outcome (0 = Legitimate, 1 = Fraud).")
    threshold: float = Field(..., description="Decision threshold applied for classification.")
    is_fraud: bool = Field(..., description="Convenience boolean flag indicating whether predicted_class == 1.")
    latency_ms: float = Field(..., description="Inference latency measured in milliseconds.")


# ============================================================================
# Explainability Schemas
# ============================================================================

class FeatureContribution(BaseModel):
    """Feature contribution entry for local attribution."""
    feature: str = Field(..., description="Feature identifier (e.g. V14, V4, Amount).")
    contribution: float = Field(..., description="Attribution value (SHAP margin log-odds contribution or weight).")
    value: float = Field(..., description="Transaction's feature value.")


class ShapExplanationRequest(BaseModel):
    """Request payload for local TreeSHAP explanation."""
    model_config = ConfigDict(extra="forbid")

    transaction: TransactionFeatures = Field(..., description="30 raw feature values.")
    transaction_id: Optional[str] = Field(default=None, description="Optional transaction identifier.")
    model_name: Optional[str] = Field(
        default="baseline_xgboost",
        description="Tree model identifier ('baseline_xgboost', 'catboost', 'lightgbm').",
    )
    threshold: Optional[float] = Field(
        default=None, ge=0.0, le=1.0, description="Custom decision threshold."
    )
    top_k: int = Field(
        default=5, ge=1, le=28, description="Number of top positive and negative features to extract."
    )


class ShapExplanationResponse(BaseModel):
    """Response payload for local TreeSHAP explanation."""
    transaction_id: str = Field(..., description="Unique transaction identifier.")
    model_name: str = Field(..., description="Model identifier used for attribution.")
    fraud_probability: float = Field(..., description="Estimated fraud probability P(Fraud | X).")
    predicted_class: int = Field(..., description="Binary decision (0 = Legitimate, 1 = Fraud).")
    threshold: float = Field(..., description="Decision threshold applied.")
    explanation_method: str = Field(default="TreeSHAP", description="XAI method employed.")
    output_space: str = Field(default="raw margin / log-odds", description="Mathematical output domain for SHAP values.")
    base_value: float = Field(..., description="Global expected margin (base log-odds prior to feature conditioning).")
    raw_model_output: float = Field(..., description="Model un-normalized margin / log-odds output.")
    additive_sum: float = Field(..., description="base_value + sum(shap_values).")
    additive_difference: float = Field(..., description="Absolute difference |additive_sum - raw_model_output|.")
    is_additively_consistent: bool = Field(..., description="Strict verification that base_value + sum(shap) == raw_margin.")
    top_positive_contributions: List[FeatureContribution] = Field(
        ..., description="Top features pushing toward fraud (positive margin shift), sorted descending."
    )
    top_negative_contributions: List[FeatureContribution] = Field(
        ..., description="Top features pushing away from fraud (negative margin shift), sorted ascending."
    )
    all_contributions: Dict[str, float] = Field(..., description="Full 30-feature SHAP attributions.")
    feature_values: Dict[str, float] = Field(..., description="Input feature values.")
    prediction_latency_ms: float = Field(..., description="Model prediction latency in milliseconds.")
    explanation_latency_ms: float = Field(..., description="TreeSHAP calculation latency in milliseconds.")
    total_latency_ms: float = Field(..., description="Combined serving latency in milliseconds.")
    caveats: List[str] = Field(..., description="Methodological and ethical caveats for explainability interpretation.")


class LimeRuleWeight(BaseModel):
    """LIME surrogate decision rule and its linear contribution weight."""
    rule: str = Field(..., description="Feature interval rule (e.g. 'V14 <= -1.82').")
    weight: float = Field(..., description="Surrogate linear regression weight pushing probability.")


class LimeExplanationRequest(BaseModel):
    """Request payload for local LIME explanation."""
    model_config = ConfigDict(extra="forbid")

    transaction: TransactionFeatures = Field(..., description="30 raw feature values.")
    transaction_id: Optional[str] = Field(default=None, description="Optional transaction identifier.")
    model_name: Optional[str] = Field(
        default="baseline_xgboost",
        description="Model identifier ('baseline_xgboost', 'catboost', 'lightgbm').",
    )
    threshold: Optional[float] = Field(
        default=None, ge=0.0, le=1.0, description="Custom decision threshold."
    )
    num_features: int = Field(
        default=8, ge=1, le=28, description="Number of surrogate rules to extract."
    )
    num_samples: int = Field(
        default=500,
        ge=50,
        le=2000,
        description="Number of synthetic perturbation samples for LIME surrogate fitting (bounded to protect API latency).",
    )


class LimeExplanationResponse(BaseModel):
    """Response payload for local LIME explanation."""
    transaction_id: str = Field(..., description="Unique transaction identifier.")
    model_name: str = Field(..., description="Model identifier used.")
    fraud_probability: float = Field(..., description="Model predicted fraud probability.")
    predicted_class: int = Field(..., description="Binary classification (0 = Legitimate, 1 = Fraud).")
    threshold: float = Field(..., description="Decision threshold applied.")
    explanation_method: str = Field(default="LIME (Local Interpretable Model-agnostic Explanations)")
    output_space: str = Field(default="local linear surrogate fraud probability space")
    intercept: float = Field(..., description="Local surrogate intercept.")
    surrogate_score_r2: float = Field(..., description="Local surrogate model R^2 fit quality.")
    top_supporting_features: List[LimeRuleWeight] = Field(
        ..., description="Rules increasing estimated fraud likelihood (weight > 0)."
    )
    top_opposing_features: List[LimeRuleWeight] = Field(
        ..., description="Rules decreasing estimated fraud likelihood (weight < 0)."
    )
    all_weights: List[LimeRuleWeight] = Field(..., description="All extracted rule weights.")
    prediction_latency_ms: float = Field(..., description="Model inference latency in milliseconds.")
    explanation_latency_ms: float = Field(..., description="LIME sampling & fitting latency in milliseconds.")
    total_latency_ms: float = Field(..., description="Combined serving latency in milliseconds.")
    latency_warning: str = Field(..., description="Operational warning regarding LIME latency overhead.")
    caveats: List[str] = Field(..., description="Interpretability caveats and assumptions.")


# ============================================================================
# Metadata & System Schemas
# ============================================================================

class ModelInfo(BaseModel):
    """Metadata describing an available machine learning model."""
    id: str = Field(..., description="Unique model identifier used in API requests.")
    name: str = Field(..., description="Human-readable model name.")
    is_default: bool = Field(..., description="Whether this model is invoked by default.")
    architecture: str = Field(..., description="Model family and algorithmic architecture.")
    default_threshold: float = Field(default=0.5, description="Standard default decision threshold.")
    optimal_threshold: float = Field(..., description="Calibrated optimal F1 threshold from validation experiments.")
    supported_explainers: List[str] = Field(..., description="List of supported XAI methods (e.g. ['shap', 'lime']).")
    feature_count: int = Field(default=30, description="Expected feature vector dimensionality.")
    metrics_summary: Dict[str, Any] = Field(..., description="Validation performance summary (PR-AUC, ROC-AUC, F1).")


class ModelListResponse(BaseModel):
    """Response payload listing all loaded models."""
    models: List[ModelInfo] = Field(..., description="List of models available for inference.")
    default_model: str = Field(..., description="Default model ID.")
    total_models: int = Field(..., description="Total count of available models.")


class HealthResponse(BaseModel):
    """Response payload for service health and readiness."""
    status: str = Field(..., description="'healthy' when fully ready, 'degraded' or 'unhealthy' otherwise.")
    ready: bool = Field(..., description="Readiness status flag indicating whether models can accept inference requests.")
    service: str = Field(..., description="Service name.")
    version: str = Field(..., description="Application version.")
    uptime_seconds: float = Field(..., description="Seconds since service initialization.")
    models_loaded: bool = Field(..., description="Whether model artifacts are resident in memory.")
    loaded_models: List[str] = Field(..., description="List of initialized model IDs.")
    default_model: str = Field(..., description="Active default model.")
    preprocessor_loaded: bool = Field(..., description="Whether frozen scalers are loaded.")
    timestamp: str = Field(..., description="Current UTC timestamp.")


class ServiceInfoResponse(BaseModel):
    """Root service information response."""
    service_name: str
    version: str
    status: str
    description: str
    documentation_url: str
    openapi_url: str
    endpoints: Dict[str, str]


class ErrorDetail(BaseModel):
    """Standardized error item."""
    field: Optional[str] = None
    message: str


class ErrorResponse(BaseModel):
    """Sanitized API error response structure."""
    error: str = Field(..., description="High-level error classification.")
    detail: Any = Field(..., description="Detailed sanitised error information.")
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
