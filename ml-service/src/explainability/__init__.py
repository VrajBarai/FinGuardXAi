"""FinGuard-XAI Explainability Package.

Exposes:
- TreeSHAPExplainer, KernelSHAPExplainer, GlobalImportanceResult, LocalShapExplanation
- FinGuardLIMEExplainer, LocalLimeExplanation
- ExplanationStabilityAnalyzer, InstanceStabilityResult, ExplanationStabilitySummary
- LatencyBenchmarker, LatencyMetric, ModelLatencyBenchmark
"""

from .shap_explainer import (
    GlobalImportanceResult,
    LocalShapExplanation,
    TreeSHAPExplainer,
    KernelSHAPExplainer,
    plot_global_bar,
    plot_summary_scatter,
    plot_local_attribution_bar,
)
from .lime_explainer import (
    LocalLimeExplanation,
    FinGuardLIMEExplainer,
    plot_local_lime,
)
from .stability import (
    InstanceStabilityResult,
    ExplanationStabilitySummary,
    ExplanationStabilityAnalyzer,
)
from .latency_benchmarker import (
    LatencyMetric,
    ModelLatencyBenchmark,
    LatencyBenchmarker,
    compute_metric_stats,
)

__all__ = [
    "GlobalImportanceResult",
    "LocalShapExplanation",
    "TreeSHAPExplainer",
    "KernelSHAPExplainer",
    "plot_global_bar",
    "plot_summary_scatter",
    "plot_local_attribution_bar",
    "LocalLimeExplanation",
    "FinGuardLIMEExplainer",
    "plot_local_lime",
    "InstanceStabilityResult",
    "ExplanationStabilitySummary",
    "ExplanationStabilityAnalyzer",
    "LatencyMetric",
    "ModelLatencyBenchmark",
    "LatencyBenchmarker",
    "compute_metric_stats",
]
