"""Latency Benchmarking Module for FinGuard-XAI.

Empirically benchmarks end-to-end inference and explanation generation latencies
for fraud detection models, specifically testing the research specification target
of sub-5ms prediction-and-explanation latency.

Measures:
1. Model loading latency.
2. Steady-state prediction latency (single-instance DataFrame, single-instance NumPy, batch=100).
3. SHAP explanation latency (single-instance DataFrame, single-instance NumPy, batch=100).
4. LIME explanation latency (single-instance).
5. Combined prediction plus explanation serving latency.
"""

from dataclasses import dataclass, asdict
from pathlib import Path
import time
from typing import Dict, Any, List, Optional, Union
import joblib
import numpy as np
import pandas as pd
import shap
import lime.lime_tabular


@dataclass
class LatencyMetric:
    """Latency distribution statistics in milliseconds."""
    operation_name: str
    iterations: int
    mean_ms: float
    median_ms: float
    p95_ms: float
    std_ms: float
    min_ms: float
    max_ms: float
    meets_sub_5ms_target: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "operation_name": self.operation_name,
            "iterations": self.iterations,
            "mean_ms": round(float(self.mean_ms), 3),
            "median_ms": round(float(self.median_ms), 3),
            "p95_ms": round(float(self.p95_ms), 3),
            "std_ms": round(float(self.std_ms), 3),
            "min_ms": round(float(self.min_ms), 3),
            "max_ms": round(float(self.max_ms), 3),
            "meets_sub_5ms_target": bool(self.meets_sub_5ms_target),
        }


@dataclass
class ModelLatencyBenchmark:
    """Complete latency benchmark results for a machine learning model."""
    model_name: str
    model_load_ms: float
    prediction_single_df: LatencyMetric
    prediction_single_numpy: LatencyMetric
    prediction_batch_100: LatencyMetric
    shap_single_df: LatencyMetric
    shap_single_numpy: LatencyMetric
    shap_batch_100: LatencyMetric
    lime_single: Optional[LatencyMetric]
    combined_single_df: LatencyMetric
    combined_single_numpy: LatencyMetric

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "model_load_ms": round(float(self.model_load_ms), 3),
            "prediction_single_df": self.prediction_single_df.to_dict(),
            "prediction_single_numpy": self.prediction_single_numpy.to_dict(),
            "prediction_batch_100": self.prediction_batch_100.to_dict(),
            "shap_single_df": self.shap_single_df.to_dict(),
            "shap_single_numpy": self.shap_single_numpy.to_dict(),
            "shap_batch_100": self.shap_batch_100.to_dict(),
            "lime_single": self.lime_single.to_dict() if self.lime_single else None,
            "combined_single_df": self.combined_single_df.to_dict(),
            "combined_single_numpy": self.combined_single_numpy.to_dict(),
        }


def compute_metric_stats(name: str, times_ms: List[float]) -> LatencyMetric:
    """Computes distribution statistics for latency measurements in milliseconds."""
    arr = np.array(times_ms)
    mean_val = float(np.mean(arr))
    median_val = float(np.median(arr))
    p95_val = float(np.percentile(arr, 95))
    std_val = float(np.std(arr))
    min_val = float(np.min(arr))
    max_val = float(np.max(arr))
    meets = bool(median_val < 5.0)

    return LatencyMetric(
        operation_name=name,
        iterations=len(times_ms),
        mean_ms=mean_val,
        median_ms=median_val,
        p95_ms=p95_val,
        std_ms=std_val,
        min_ms=min_val,
        max_ms=max_val,
        meets_sub_5ms_target=meets,
    )


class LatencyBenchmarker:
    """Benchmarks inference and explanation runtimes under reproducible conditions."""

    def __init__(self, n_runs: int = 100, warm_up: int = 10):
        self.n_runs = n_runs
        self.warm_up = warm_up

    def benchmark_tree_model(
        self,
        model_path: Union[str, Path],
        model: Any,
        X_val: pd.DataFrame,
        model_name: str,
        benchmark_lime: bool = True,
        lime_background: Optional[pd.DataFrame] = None,
    ) -> ModelLatencyBenchmark:
        """Benchmarks model loading, prediction, TreeSHAP, and optional LIME latencies."""
        model_path = Path(model_path)
        feature_names = list(X_val.columns)

        # 1. Model Loading Latency
        load_start = time.perf_counter()
        _ = joblib.load(model_path)
        model_load_ms = (time.perf_counter() - load_start) * 1000.0

        # Prepare test inputs
        single_df = X_val.iloc[0:1]
        single_numpy = single_df.values
        batch_100_df = X_val.iloc[0:100]

        # Initialize TreeSHAP explainer
        explainer = shap.TreeExplainer(model)

        # 2. Warm-Up Runs
        for _ in range(self.warm_up):
            _ = model.predict_proba(single_df)
            _ = model.predict_proba(single_numpy)
            _ = explainer(single_df)
            _ = explainer(single_numpy)

        # 3. Benchmark Prediction (Single DataFrame)
        pred_df_times = []
        for _ in range(self.n_runs):
            t0 = time.perf_counter()
            _ = model.predict_proba(single_df)
            pred_df_times.append((time.perf_counter() - t0) * 1000.0)
        m_pred_df = compute_metric_stats("Prediction (Single DataFrame)", pred_df_times)

        # 4. Benchmark Prediction (Single NumPy)
        pred_np_times = []
        for _ in range(self.n_runs):
            t0 = time.perf_counter()
            _ = model.predict_proba(single_numpy)
            pred_np_times.append((time.perf_counter() - t0) * 1000.0)
        m_pred_np = compute_metric_stats("Prediction (Single NumPy Array)", pred_np_times)

        # 5. Benchmark Prediction (Batch = 100)
        pred_batch_times = []
        for _ in range(self.n_runs):
            t0 = time.perf_counter()
            _ = model.predict_proba(batch_100_df)
            pred_batch_times.append((time.perf_counter() - t0) * 1000.0)
        m_pred_batch = compute_metric_stats("Prediction (Batch = 100)", pred_batch_times)

        # 6. Benchmark TreeSHAP (Single DataFrame)
        shap_df_times = []
        for _ in range(self.n_runs):
            t0 = time.perf_counter()
            _ = explainer(single_df)
            shap_df_times.append((time.perf_counter() - t0) * 1000.0)
        m_shap_df = compute_metric_stats("TreeSHAP (Single DataFrame)", shap_df_times)

        # 7. Benchmark TreeSHAP (Single NumPy)
        shap_np_times = []
        for _ in range(self.n_runs):
            t0 = time.perf_counter()
            _ = explainer(single_numpy)
            shap_np_times.append((time.perf_counter() - t0) * 1000.0)
        m_shap_np = compute_metric_stats("TreeSHAP (Single NumPy Array)", shap_np_times)

        # 8. Benchmark TreeSHAP (Batch = 100)
        shap_batch_times = []
        for _ in range(max(10, self.n_runs // 5)):  # Batch SHAP is slightly heavier
            t0 = time.perf_counter()
            _ = explainer(batch_100_df)
            shap_batch_times.append((time.perf_counter() - t0) * 1000.0)
        m_shap_batch = compute_metric_stats("TreeSHAP (Batch = 100)", shap_batch_times)

        # 9. Benchmark Combined Prediction + SHAP (Single DataFrame)
        comb_df_times = []
        for _ in range(self.n_runs):
            t0 = time.perf_counter()
            _ = model.predict_proba(single_df)
            _ = explainer(single_df)
            comb_df_times.append((time.perf_counter() - t0) * 1000.0)
        m_comb_df = compute_metric_stats("Combined Pred + TreeSHAP (DataFrame)", comb_df_times)

        # 10. Benchmark Combined Prediction + SHAP (Single NumPy)
        comb_np_times = []
        for _ in range(self.n_runs):
            t0 = time.perf_counter()
            _ = model.predict_proba(single_numpy)
            _ = explainer(single_numpy)
            comb_np_times.append((time.perf_counter() - t0) * 1000.0)
        m_comb_np = compute_metric_stats("Combined Pred + TreeSHAP (NumPy Array)", comb_np_times)

        # 11. Optional LIME Benchmark (Single sample)
        m_lime = None
        if benchmark_lime and lime_background is not None:
            lime_expl = lime.lime_tabular.LimeTabularExplainer(
                training_data=lime_background.values,
                feature_names=feature_names,
                class_names=["Legitimate", "Fraud"],
                mode="classification",
                random_state=42,
            )
            # Run 5 iterations due to LIME runtime (~100-200ms per call)
            lime_times = []
            for _ in range(10):
                t0 = time.perf_counter()
                _ = lime_expl.explain_instance(
                    data_row=single_numpy[0],
                    predict_fn=lambda x: model.predict_proba(pd.DataFrame(x, columns=feature_names)),
                    num_features=5,
                    num_samples=500,
                )
                lime_times.append((time.perf_counter() - t0) * 1000.0)
            m_lime = compute_metric_stats("LIME (Single Sample, num_samples=500)", lime_times)

        return ModelLatencyBenchmark(
            model_name=model_name,
            model_load_ms=model_load_ms,
            prediction_single_df=m_pred_df,
            prediction_single_numpy=m_pred_np,
            prediction_batch_100=m_pred_batch,
            shap_single_df=m_shap_df,
            shap_single_numpy=m_shap_np,
            shap_batch_100=m_shap_batch,
            lime_single=m_lime,
            combined_single_df=m_comb_df,
            combined_single_numpy=m_comb_np,
        )
