"""FastAPI Application for FinGuard-XAI Inference Service.

Exposes:
- GET /               : Basic service metadata and documentation URLs.
- GET /health         : Health and readiness diagnostics.
- GET /models         : Model inventory and capability listing.
- POST /predict       : Low-latency fraud inference.
- POST /explain/shap  : Local TreeSHAP attribution with additive margin verification.
- POST /explain/lime  : Local LIME surrogate rule extraction.

Security & Resilience:
- Sanitized exception handlers preventing stack trace or system path leakage.
- Strict Pydantic input schemas forbidding extraneous fields.
- Bounded input safety validation.
"""

from contextlib import asynccontextmanager
import logging
from typing import Any, AsyncGenerator, Dict, List
from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from .model_registry import (
    ExplainerNotSupportedError,
    ModelNotFoundError,
    ModelNotReadyError,
    ModelRegistry,
)
from .schemas import (
    ErrorResponse,
    HealthResponse,
    LimeExplanationRequest,
    LimeExplanationResponse,
    ModelListResponse,
    PredictionRequest,
    PredictionResponse,
    ServiceInfoResponse,
    ShapExplanationRequest,
    ShapExplanationResponse,
)

logger = logging.getLogger("finguard.api")


def get_registry(request: Request) -> ModelRegistry:
    """Dependency injector retrieving the singleton ModelRegistry from application state."""
    registry = getattr(request.app.state, "registry", None)
    if registry is None:
        raise ModelNotReadyError("Model registry is not initialized on application state.")
    return registry


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """FastAPI Lifespan Context Manager.
    
    Loads preprocessors, models, and explainers once during application startup.
    Ensures zero artifact reloading latency on incoming HTTP requests.
    """
    logger.info("FinGuard-XAI Service starting up: Loading models and artifacts...")
    registry = ModelRegistry()
    registry.load_artifacts()
    app.state.registry = registry

    if registry.is_ready:
        logger.info(
            "FinGuard-XAI Service ready. Loaded models: %s (Default: %s)",
            list(registry.models.keys()),
            registry.default_model,
        )
    else:
        logger.warning(
            "FinGuard-XAI Service started in DEGRADED/UNHEALTHY state: %s",
            registry.load_errors,
        )

    yield

    logger.info("FinGuard-XAI Service shutting down: Cleaning up resources.")


def create_app() -> FastAPI:
    """Factory function initializing configured FastAPI application."""
    app = FastAPI(
        title="FinGuard-XAI ML Inference Service",
        version="0.1.0",
        description=(
            "Production-grade microservice for real-time credit card fraud detection "
            "and transparent explainability using TreeSHAP and LIME."
        ),
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    # ========================================================================
    # Exception Handlers
    # ========================================================================

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        """Sanitizes Pydantic validation errors into client-friendly format without internal details."""
        sanitized_details: List[Dict[str, Any]] = []
        for error in exc.errors():
            loc = ".".join(str(x) for x in error.get("loc", []) if x not in ("body",))
            msg = error.get("msg", "Invalid input value.")
            sanitized_details.append({"field": loc or "request_body", "message": msg})

        return JSONResponse(
            status_code=422,
            content={
                "error": "Validation Error",
                "detail": sanitized_details,
            },
        )

    @app.exception_handler(ModelNotFoundError)
    async def model_not_found_handler(
        request: Request, exc: ModelNotFoundError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={
                "error": "Model Not Found",
                "detail": {
                    "requested_model": exc.requested_name,
                    "available_models": exc.available_models,
                    "message": str(exc),
                },
            },
        )

    @app.exception_handler(ModelNotReadyError)
    async def model_not_ready_handler(
        request: Request, exc: ModelNotReadyError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "error": "Service Unavailable",
                "detail": {"message": str(exc)},
            },
        )

    @app.exception_handler(ExplainerNotSupportedError)
    async def explainer_not_supported_handler(
        request: Request, exc: ExplainerNotSupportedError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={
                "error": "Explainer Incompatible",
                "detail": {"message": str(exc)},
            },
        )

    @app.exception_handler(HTTPException)
    async def http_exception_handler(
        request: Request, exc: HTTPException
    ) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": "HTTP Error", "detail": exc.detail},
        )

    @app.exception_handler(Exception)
    async def global_exception_handler(
        request: Request, exc: Exception
    ) -> JSONResponse:
        """Catches uncaught exceptions without leaking server internals or paths."""
        logger.error("Unhandled internal server exception: %s", str(exc), exc_info=True)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "error": "Internal Server Error",
                "detail": "An internal server error occurred while processing the request.",
            },
        )

    # ========================================================================
    # API Routes
    # ========================================================================

    @app.get(
        "/",
        response_model=ServiceInfoResponse,
        summary="Service Metadata",
        tags=["System"],
    )
    async def root_info() -> ServiceInfoResponse:
        """Returns root service identification, version, and documentation references."""
        return ServiceInfoResponse(
            service_name="FinGuard-XAI ML Inference Service",
            version="0.1.0",
            status="running",
            description=(
                "High-performance fraud detection inference and XAI microservice "
                "supporting XGBoost, CatBoost, LightGBM, TreeSHAP, and LIME."
            ),
            documentation_url="/docs",
            openapi_url="/openapi.json",
            endpoints={
                "health": "/health",
                "models": "/models",
                "predict": "/predict",
                "explain_shap": "/explain/shap",
                "explain_lime": "/explain/lime",
            },
        )

    @app.get(
        "/health",
        response_model=HealthResponse,
        summary="Health and Readiness Check",
        tags=["System"],
    )
    async def health_check(
        registry: ModelRegistry = Depends(get_registry),
    ) -> HealthResponse:
        """Reports service operational health, uptime, and resident model readiness."""
        health = registry.get_health()
        if not health.ready:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=health.model_dump(),
            )
        return health

    @app.get(
        "/models",
        response_model=ModelListResponse,
        summary="List Available Models",
        tags=["Models"],
    )
    async def list_models(
        registry: ModelRegistry = Depends(get_registry),
    ) -> ModelListResponse:
        """Enumerates available model architectures, optimal thresholds, and supported explainers."""
        models = registry.list_models()
        return ModelListResponse(
            models=models,
            default_model=registry.default_model,
            total_models=len(models),
        )

    @app.post(
        "/predict",
        response_model=PredictionResponse,
        summary="Predict Fraud Likelihood",
        tags=["Inference"],
    )
    async def predict_fraud(
        req: PredictionRequest,
        registry: ModelRegistry = Depends(get_registry),
    ) -> PredictionResponse:
        """Computes calibrated fraud probability and binary classification decision.
        
        Uses the high-efficiency NumPy serving path to achieve minimal inference latency.
        """
        return registry.predict(
            features=req.transaction,
            model_name=req.model_name,
            threshold=req.threshold,
            transaction_id=req.transaction_id,
        )

    @app.post(
        "/explain/shap",
        response_model=ShapExplanationResponse,
        summary="Local TreeSHAP Attribution",
        tags=["Explainability"],
    )
    async def explain_shap(
        req: ShapExplanationRequest,
        registry: ModelRegistry = Depends(get_registry),
    ) -> ShapExplanationResponse:
        """Generates exact local TreeSHAP feature attributions and verifies margin additive consistency."""
        return registry.explain_shap(
            features=req.transaction,
            model_name=req.model_name,
            threshold=req.threshold,
            top_k=req.top_k,
            transaction_id=req.transaction_id,
        )

    @app.post(
        "/explain/lime",
        response_model=LimeExplanationResponse,
        summary="Local LIME Surrogate Explanation",
        tags=["Explainability"],
    )
    async def explain_lime(
        req: LimeExplanationRequest,
        registry: ModelRegistry = Depends(get_registry),
    ) -> LimeExplanationResponse:
        """Extracts interpretable local surrogate rules and weights using LIME.
        
        Note: Due to perturbation sampling, LIME incurs higher latency (~200-500ms).
        """
        return registry.explain_lime(
            features=req.transaction,
            model_name=req.model_name,
            threshold=req.threshold,
            num_features=req.num_features,
            num_samples=req.num_samples,
            transaction_id=req.transaction_id,
        )

    return app


# Default ASGI application instance for uvicorn
app = create_app()
