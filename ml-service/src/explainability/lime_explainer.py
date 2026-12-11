"""LIME Explainer Module for FinGuard-XAI.

Provides:
- Local surrogate explainability for individual transactions using LimeTabularExplainer.
- Extraction of supporting and opposing feature rules for fraud classification.
- Plotting utilities for tabular surrogate explanation visualizations.
"""

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional, Union, Callable
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import lime
import lime.lime_tabular


@dataclass
class LocalLimeExplanation:
    """Dataclass holding a local LIME surrogate explanation."""
    transaction_id: str
    model_name: str
    predicted_probability: float
    threshold: float
    predicted_class: int
    intercept: float
    score: float  # Surrogate local linear model R^2
    top_supporting_features: List[Tuple[str, float]]  # Pushing towards fraud (class 1)
    top_opposing_features: List[Tuple[str, float]]    # Pushing away from fraud
    all_weights: List[Tuple[str, float]]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "transaction_id": self.transaction_id,
            "model_name": self.model_name,
            "predicted_probability": float(self.predicted_probability),
            "threshold": float(self.threshold),
            "predicted_class": int(self.predicted_class),
            "intercept": float(self.intercept),
            "surrogate_score_r2": float(self.score),
            "top_supporting_features": [{"rule": r, "weight": float(w)} for r, w in self.top_supporting_features],
            "top_opposing_features": [{"rule": r, "weight": float(w)} for r, w in self.top_opposing_features],
            "all_weights": [{"rule": r, "weight": float(w)} for r, w in self.all_weights],
        }


class FinGuardLIMEExplainer:
    """Wrapper around LimeTabularExplainer ensuring correct feature order, typing, and fixed seed."""

    def __init__(
        self,
        training_data: Union[pd.DataFrame, np.ndarray],
        feature_names: Optional[List[str]] = None,
        class_names: Optional[List[str]] = None,
        random_state: int = 42,
    ):
        if isinstance(training_data, pd.DataFrame):
            self.feature_names = list(training_data.columns)
            train_arr = training_data.values
        else:
            self.feature_names = feature_names or [f"feat_{i}" for i in range(training_data.shape[1])]
            train_arr = np.asarray(training_data)

        self.class_names = class_names or ["Legitimate", "Fraud"]
        self.random_state = random_state

        self.explainer = lime.lime_tabular.LimeTabularExplainer(
            training_data=train_arr,
            feature_names=self.feature_names,
            class_names=self.class_names,
            mode="classification",
            random_state=random_state,
        )

    def explain_instance(
        self,
        row: Union[pd.Series, pd.DataFrame, np.ndarray],
        model: Any,
        transaction_id: str = "tx_0",
        model_name: str = "Model",
        threshold: float = 0.5,
        num_features: int = 10,
        num_samples: int = 1000,
    ) -> LocalLimeExplanation:
        """Explains an individual transaction instance using LIME."""
        if isinstance(row, pd.Series):
            row_arr = row.values
            row_df = row.to_frame().T
        elif isinstance(row, pd.DataFrame):
            row_arr = row.iloc[0].values
            row_df = row.iloc[0:1]
        else:
            row_arr = np.asarray(row).flatten()
            row_df = pd.DataFrame([row_arr], columns=self.feature_names)

        # Robust predict_proba wrapper ensuring DataFrame column names are maintained
        def predict_fn(x: np.ndarray) -> np.ndarray:
            df = pd.DataFrame(x, columns=self.feature_names)
            return model.predict_proba(df)

        # Baseline prediction
        prob = float(model.predict_proba(row_df)[0, 1])
        pred_class = int(prob >= threshold)

        # Generate LIME explanation for Class 1 (Fraud)
        exp = self.explainer.explain_instance(
            data_row=row_arr,
            predict_fn=predict_fn,
            labels=(1,),
            num_features=num_features,
            num_samples=num_samples,
        )

        weights = exp.as_list(label=1)
        supporting = [(rule, w) for rule, w in weights if w > 0]
        opposing = [(rule, w) for rule, w in weights if w < 0]

        intercept = float(exp.intercept.get(1, 0.0) if hasattr(exp, "intercept") and isinstance(exp.intercept, dict) else 0.0)
        score = float(exp.score if hasattr(exp, "score") else 0.0)

        return LocalLimeExplanation(
            transaction_id=transaction_id,
            model_name=model_name,
            predicted_probability=prob,
            threshold=float(threshold),
            predicted_class=pred_class,
            intercept=intercept,
            score=score,
            top_supporting_features=supporting,
            top_opposing_features=opposing,
            all_weights=weights,
        )


def plot_local_lime(
    lime_exp: LocalLimeExplanation,
    output_path: Union[str, Path],
    title: Optional[str] = None,
    top_n: int = 8,
) -> None:
    """Generates a clean horizontal bar chart of LIME surrogate rule weights."""
    items = lime_exp.all_weights[:top_n][::-1]
    rules = [item[0] for item in items]
    values = [item[1] for item in items]
    colors = ["#d62728" if v > 0 else "#2ca02c" for v in values]

    plt.figure(figsize=(9, 5))
    bars = plt.barh(rules, values, color=colors, alpha=0.85, edgecolor="#333333")
    plt.axvline(0, color="black", linestyle="-", linewidth=1.0)
    plt.xlabel("LIME Feature Weight (Surrogate Probability Contribution)", fontsize=10, fontweight="bold")
    plt.ylabel("Feature Decision Rule", fontsize=10, fontweight="bold")
    plt.title(
        title or f"Local LIME Explanation for {lime_exp.transaction_id} (P(Fraud) = {lime_exp.predicted_probability:.4f})",
        fontsize=11,
        fontweight="bold",
    )
    plt.grid(axis="x", linestyle="--", alpha=0.5)

    for bar in bars:
        w = bar.get_width()
        ha = "left" if w >= 0 else "right"
        plt.text(w + (0.001 if w >= 0 else -0.001), bar.get_y() + bar.get_height() / 2, f"{w:+.4f}", va="center", ha=ha, fontsize=8)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
