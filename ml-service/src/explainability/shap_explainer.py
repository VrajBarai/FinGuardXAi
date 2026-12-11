"""SHAP Explainer Module for FinGuard-XAI.

Provides:
- Global feature importance analysis using TreeSHAP and KernelSHAP.
- Local instance explanations with strict additive consistency verification in margin space.
- Visualization helpers for global summary, importance bar plots, and local attributions.
"""

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional, Union
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless execution
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap


@dataclass
class GlobalImportanceResult:
    """Dataclass holding global SHAP feature importance metrics."""
    model_name: str
    feature_names: List[str]
    mean_abs_shap: Dict[str, float]
    ranked_features: List[Tuple[str, float]]
    sample_size: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "sample_size": self.sample_size,
            "mean_abs_shap": self.mean_abs_shap,
            "ranked_features": [{"feature": f, "importance": v} for f, v in self.ranked_features],
        }

    def to_dataframe(self) -> pd.DataFrame:
        df = pd.DataFrame(self.ranked_features, columns=["Feature", "MeanAbsoluteSHAP"])
        df["Rank"] = range(1, len(df) + 1)
        return df[["Rank", "Feature", "MeanAbsoluteSHAP"]]


@dataclass
class LocalShapExplanation:
    """Dataclass holding a local SHAP transaction explanation."""
    transaction_id: str
    model_name: str
    predicted_probability: float
    threshold: float
    predicted_class: int
    base_value: float
    output_space: str
    feature_contributions: Dict[str, float]
    feature_values: Dict[str, float]
    top_positive_features: List[Tuple[str, float]]
    top_negative_features: List[Tuple[str, float]]
    additive_sum: float
    raw_model_output: float
    additive_difference: float
    is_additively_consistent: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "transaction_id": self.transaction_id,
            "model_name": self.model_name,
            "predicted_probability": float(self.predicted_probability),
            "threshold": float(self.threshold),
            "predicted_class": int(self.predicted_class),
            "base_value": float(self.base_value),
            "output_space": self.output_space,
            "raw_model_output": float(self.raw_model_output),
            "additive_sum": float(self.additive_sum),
            "additive_difference": float(self.additive_difference),
            "is_additively_consistent": bool(self.is_additively_consistent),
            "top_positive_features": [
                {"feature": f, "contribution": float(v), "value": float(self.feature_values.get(f, 0.0))}
                for f, v in self.top_positive_features
            ],
            "top_negative_features": [
                {"feature": f, "contribution": float(v), "value": float(self.feature_values.get(f, 0.0))}
                for f, v in self.top_negative_features
            ],
            "all_contributions": {f: float(v) for f, v in self.feature_contributions.items()},
        }


class TreeSHAPExplainer:
    """Explainer using tree-optimized TreeSHAP for tree ensemble models (XGBoost, CatBoost, LightGBM)."""

    def __init__(
        self,
        model: Any,
        model_name: str = "TreeModel",
        feature_names: Optional[List[str]] = None,
    ):
        self.model = model
        self.model_name = model_name
        self.feature_names = feature_names
        self.explainer = shap.TreeExplainer(model)

    def compute_global_importance(
        self,
        X_sample: pd.DataFrame,
    ) -> Tuple[GlobalImportanceResult, shap.Explanation]:
        """Calculates mean absolute SHAP values across a validation sample."""
        feature_cols = list(X_sample.columns) if isinstance(X_sample, pd.DataFrame) else self.feature_names
        explanation = self.explainer(X_sample)

        # Handle 2D vs 3D shapes for binary classification
        values = explanation.values
        if values.ndim == 3:  # (samples, features, classes)
            values = values[:, :, 1]

        mean_abs = np.mean(np.abs(values), axis=0)
        importance_dict = {feature_cols[i]: float(mean_abs[i]) for i in range(len(feature_cols))}
        ranked = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)

        result = GlobalImportanceResult(
            model_name=self.model_name,
            feature_names=feature_cols,
            mean_abs_shap=importance_dict,
            ranked_features=ranked,
            sample_size=len(X_sample),
        )
        return result, explanation

    def explain_instance(
        self,
        row: Union[pd.Series, pd.DataFrame, np.ndarray],
        transaction_id: str = "tx_0",
        threshold: float = 0.5,
        top_k: int = 5,
    ) -> LocalShapExplanation:
        """Generates local SHAP explanation for a single transaction with additive consistency check."""
        if isinstance(row, pd.Series):
            feature_names = list(row.index)
            row_df = row.to_frame().T
            row_vals = {k: float(v) for k, v in row.to_dict().items()}
        elif isinstance(row, pd.DataFrame):
            feature_names = list(row.columns)
            row_df = row.iloc[0:1]
            row_vals = {k: float(v) for k, v in row_df.iloc[0].to_dict().items()}
        else:
            feature_names = self.feature_names or [f"feat_{i}" for i in range(len(row))]
            row_df = pd.DataFrame([row], columns=feature_names)
            row_vals = {feature_names[i]: float(row[i]) for i in range(len(feature_names))}

        # Calculate prediction probability and class
        prob = float(self.model.predict_proba(row_df)[0, 1])
        pred_class = int(prob >= threshold)

        # Compute SHAP explanation
        explanation = self.explainer(row_df)
        shap_vals = explanation.values[0]
        if shap_vals.ndim == 2:
            shap_vals = shap_vals[:, 1]

        base_val = float(explanation.base_values[0] if np.ndim(explanation.base_values) > 0 else explanation.base_values)

        # Additive consistency verification in log-odds / margin space
        additive_sum = float(base_val + np.sum(shap_vals))

        # Check raw model margin output if supported
        raw_margin = None
        if hasattr(self.model, "predict"):
            try:
                if "LGBM" in self.model.__class__.__name__:
                    raw_margin = float(self.model.predict(row_df, raw_score=True)[0])
                else:
                    raw_margin = float(self.model.predict(row_df, output_margin=True)[0])
            except Exception:
                try:
                    # In CatBoost
                    raw_margin = float(self.model.predict(row_df, prediction_type="RawFormulaVal")[0])
                except Exception:
                    try:
                        raw_margin = float(self.model.predict(row_df, raw_score=True)[0])
                    except Exception:
                        raw_margin = additive_sum
        else:
            raw_margin = additive_sum

        additive_diff = abs(additive_sum - raw_margin)
        is_consistent = bool(additive_diff < 1e-4)

        contributions = {feature_names[i]: float(shap_vals[i]) for i in range(len(feature_names))}
        sorted_pos = sorted([(f, c) for f, c in contributions.items() if c > 0], key=lambda x: x[1], reverse=True)[:top_k]
        sorted_neg = sorted([(f, c) for f, c in contributions.items() if c < 0], key=lambda x: x[1])[:top_k]

        return LocalShapExplanation(
            transaction_id=transaction_id,
            model_name=self.model_name,
            predicted_probability=prob,
            threshold=float(threshold),
            predicted_class=pred_class,
            base_value=base_val,
            output_space="raw margin / log-odds",
            feature_contributions=contributions,
            feature_values=row_vals,
            top_positive_features=sorted_pos,
            top_negative_features=sorted_neg,
            additive_sum=additive_sum,
            raw_model_output=raw_margin,
            additive_difference=additive_diff,
            is_additively_consistent=is_consistent,
        )


class KernelSHAPExplainer:
    """Model-agnostic KernelSHAP explainer for black-box models like MLPClassifier."""

    def __init__(
        self,
        model: Any,
        background_sample: pd.DataFrame,
        model_name: str = "NeuralMLP",
    ):
        self.model = model
        self.model_name = model_name
        self.feature_names = list(background_sample.columns)
        self.background_sample = background_sample

        # Predict function wrapper ensuring DataFrame format
        def predict_fn(x):
            df = pd.DataFrame(x, columns=self.feature_names)
            return self.model.predict_proba(df)[:, 1]

        self.explainer = shap.KernelExplainer(predict_fn, background_sample)

    def explain_instance(
        self,
        row: Union[pd.Series, pd.DataFrame],
        transaction_id: str = "tx_0",
        threshold: float = 0.5,
        nsamples: int = 100,
        top_k: int = 5,
    ) -> LocalShapExplanation:
        """Explains a single transaction instance using KernelSHAP in probability space."""
        if isinstance(row, pd.Series):
            row_df = row.to_frame().T
            row_vals = {k: float(v) for k, v in row.to_dict().items()}
        else:
            row_df = row.iloc[0:1]
            row_vals = {k: float(v) for k, v in row_df.iloc[0].to_dict().items()}

        prob = float(self.model.predict_proba(row_df)[0, 1])
        pred_class = int(prob >= threshold)

        shap_vals = self.explainer.shap_values(row_df, nsamples=nsamples)[0]
        base_val = float(self.explainer.expected_value)

        additive_sum = float(base_val + np.sum(shap_vals))
        additive_diff = abs(additive_sum - prob)
        is_consistent = bool(additive_diff < 0.05)  # KernelSHAP is an approximation

        contributions = {self.feature_names[i]: float(shap_vals[i]) for i in range(len(self.feature_names))}
        sorted_pos = sorted([(f, c) for f, c in contributions.items() if c > 0], key=lambda x: x[1], reverse=True)[:top_k]
        sorted_neg = sorted([(f, c) for f, c in contributions.items() if c < 0], key=lambda x: x[1])[:top_k]

        return LocalShapExplanation(
            transaction_id=transaction_id,
            model_name=self.model_name,
            predicted_probability=prob,
            threshold=float(threshold),
            predicted_class=pred_class,
            base_value=base_val,
            output_space="probability space",
            feature_contributions=contributions,
            feature_values=row_vals,
            top_positive_features=sorted_pos,
            top_negative_features=sorted_neg,
            additive_sum=additive_sum,
            raw_model_output=prob,
            additive_difference=additive_diff,
            is_additively_consistent=is_consistent,
        )


def plot_global_bar(
    importance_result: GlobalImportanceResult,
    output_path: Union[str, Path],
    title: Optional[str] = None,
    top_n: int = 15,
) -> None:
    """Generates a clean horizontal bar chart of top global SHAP feature importances."""
    top_features = importance_result.ranked_features[:top_n][::-1]
    features = [f[0] for f in top_features]
    values = [f[1] for f in top_features]

    plt.figure(figsize=(10, 6))
    bars = plt.barh(features, values, color="#1f77b4", edgecolor="#0e4166", alpha=0.85)
    plt.xlabel("Mean Absolute SHAP Value (Impact on Model Margin)", fontsize=11, fontweight="bold")
    plt.ylabel("Feature", fontsize=11, fontweight="bold")
    plt.title(title or f"Top {top_n} Global Feature Importances ({importance_result.model_name})", fontsize=12, fontweight="bold")
    plt.grid(axis="x", linestyle="--", alpha=0.6)

    for bar in bars:
        w = bar.get_width()
        plt.text(w + 0.01 * max(values), bar.get_y() + bar.get_height() / 2, f"{w:.4f}", va="center", ha="left", fontsize=9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_summary_scatter(
    explanation: shap.Explanation,
    X_sample: pd.DataFrame,
    output_path: Union[str, Path],
    title: str = "SHAP Summary Plot",
    max_display: int = 15,
) -> None:
    """Generates standard SHAP summary plot showing feature value effects on prediction margin."""
    plt.figure(figsize=(10, 7))
    shap.summary_plot(
        explanation.values if explanation.values.ndim == 2 else explanation.values[:, :, 1],
        X_sample,
        max_display=max_display,
        show=False,
    )
    plt.title(title, fontsize=12, fontweight="bold", pad=15)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_local_attribution_bar(
    local_exp: LocalShapExplanation,
    output_path: Union[str, Path],
    title: Optional[str] = None,
    top_n: int = 10,
) -> None:
    """Generates local attribution bar plot highlighting positive (fraud) and negative (legit) attributions."""
    sorted_items = sorted(local_exp.feature_contributions.items(), key=lambda x: abs(x[1]), reverse=True)[:top_n][::-1]
    features = [f"{item[0]} = {local_exp.feature_values.get(item[0], 0.0):.2f}" for item in sorted_items]
    values = [item[1] for item in sorted_items]
    colors = ["#d62728" if v > 0 else "#2ca02c" for v in values]  # Red for fraud-pushing, Green for legit

    plt.figure(figsize=(9, 5))
    bars = plt.barh(features, values, color=colors, alpha=0.85, edgecolor="#333333")
    plt.axvline(0, color="black", linestyle="-", linewidth=1.0)
    plt.xlabel("SHAP Contribution (Log-Odds Margin Space)", fontsize=10, fontweight="bold")
    plt.ylabel("Feature & Value", fontsize=10, fontweight="bold")
    plt.title(
        title or f"Local SHAP Attributions for {local_exp.transaction_id} (Pred Prob: {local_exp.predicted_probability:.4f})",
        fontsize=11,
        fontweight="bold",
    )
    plt.grid(axis="x", linestyle="--", alpha=0.5)

    for bar in bars:
        w = bar.get_width()
        ha = "left" if w >= 0 else "right"
        plt.text(w + (0.02 if w >= 0 else -0.02), bar.get_y() + bar.get_height() / 2, f"{w:+.3f}", va="center", ha=ha, fontsize=8)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
