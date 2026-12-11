"""Unit tests for Phase 5: Explainability (SHAP, LIME, Stability, Latency).

Verifies:
1. TreeSHAP global importance extraction and feature ordering.
2. Local TreeSHAP explanation generation and additive margin consistency.
3. Feature names and column ordering preservation across explainer pipelines.
4. LIME explainer initialization and local surrogate feature weights extraction.
5. Perturbation engine isolation (no label leakage, matching dimensions).
6. Stability metrics computation (Spearman correlation, Top-k overlap).
7. Latency benchmarker distribution statistics computation.
8. Model-agnostic KernelSHAP explainer execution.
9. Error handling for dimension mismatch and invalid inputs.
"""

from pathlib import Path
import shutil
import sys
import tempfile
from typing import Tuple
import unittest
import numpy as np
import pandas as pd
import xgboost as xgb

# Add ml-service/src to sys.path
test_dir = Path(__file__).resolve().parent
src_dir = test_dir.parent / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from explainability import (
    GlobalImportanceResult,
    LocalShapExplanation,
    TreeSHAPExplainer,
    KernelSHAPExplainer,
    LocalLimeExplanation,
    FinGuardLIMEExplainer,
    ExplanationStabilityAnalyzer,
    InstanceStabilityResult,
    LatencyMetric,
    compute_metric_stats,
)


def create_synthetic_fixture(
    n_samples: int = 80,
    n_features: int = 6,
    fraud_count: int = 10,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.Series, xgb.XGBClassifier]:
    """Creates a small synthetic dataset and fitted XGBoost fixture for fast unit testing."""
    rng = np.random.default_rng(seed)
    feature_names = [f"feat_{i}" for i in range(n_features)]
    X = pd.DataFrame(
        rng.standard_normal((n_samples, n_features)),
        columns=feature_names,
    )
    y = np.zeros(n_samples, dtype=int)
    fraud_idx = rng.choice(n_samples, size=fraud_count, replace=False)
    y[fraud_idx] = 1

    # Signal injection
    X.iloc[fraud_idx, 0] += 3.0
    X.iloc[fraud_idx, 1] -= 2.5

    model = xgb.XGBClassifier(n_estimators=10, max_depth=3, random_state=seed, eval_metric="logloss")
    model.fit(X, y)
    return X, pd.Series(y, name="Class"), model


class TestPhase5Explainability(unittest.TestCase):
    """Test suite for Phase 5 explainability, stability, and latency modules."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.X, self.y, self.model = create_synthetic_fixture(seed=42)

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    def test_1_treeshap_global_importance(self):
        """1. Verifies TreeSHAP calculates global mean absolute importances."""
        explainer = TreeSHAPExplainer(self.model, model_name="TestXGB", feature_names=list(self.X.columns))
        result, raw_exp = explainer.compute_global_importance(self.X)

        self.assertIsInstance(result, GlobalImportanceResult)
        self.assertEqual(len(result.ranked_features), self.X.shape[1])
        self.assertEqual(result.feature_names, list(self.X.columns))

        # Most predictive feature should be feat_0
        top_feature = result.ranked_features[0][0]
        self.assertIn(top_feature, ["feat_0", "feat_1"])
        self.assertTrue(all(val >= 0 for _, val in result.ranked_features))

        df_rank = result.to_dataframe()
        self.assertEqual(len(df_rank), self.X.shape[1])
        self.assertEqual(list(df_rank.columns), ["Rank", "Feature", "MeanAbsoluteSHAP"])

    def test_2_treeshap_local_explanation_and_additive_consistency(self):
        """2. Verifies local explanation generation and margin additive consistency."""
        explainer = TreeSHAPExplainer(self.model, model_name="TestXGB", feature_names=list(self.X.columns))
        row = self.X.iloc[0]
        local_exp = explainer.explain_instance(row, transaction_id="tx_test_0", threshold=0.5)

        self.assertIsInstance(local_exp, LocalShapExplanation)
        self.assertEqual(local_exp.transaction_id, "tx_test_0")
        self.assertTrue(0.0 <= local_exp.predicted_probability <= 1.0)
        self.assertIn(local_exp.predicted_class, [0, 1])

        # Mathematical Additive Consistency Check: base_value + sum(shap_values) == margin
        self.assertTrue(local_exp.is_additively_consistent)
        self.assertLess(local_exp.additive_difference, 1e-4)

        # Check top features structure
        self.assertTrue(len(local_exp.top_positive_features) <= 5)
        self.assertTrue(len(local_exp.top_negative_features) <= 5)

    def test_3_feature_names_and_order_preservation(self):
        """3. Verifies feature names and ordering are preserved in attributions."""
        explainer = TreeSHAPExplainer(self.model, model_name="TestXGB", feature_names=list(self.X.columns))
        local_exp = explainer.explain_instance(self.X.iloc[2], transaction_id="tx_test_2")

        self.assertEqual(list(local_exp.feature_contributions.keys()), list(self.X.columns))
        self.assertEqual(list(local_exp.feature_values.keys()), list(self.X.columns))

    def test_4_lime_explainer_local_explanation(self):
        """4. Verifies LIME explainer generates local surrogate feature weights."""
        lime_explainer = FinGuardLIMEExplainer(
            training_data=self.X,
            feature_names=list(self.X.columns),
            class_names=["Legitimate", "Fraud"],
            random_state=42,
        )
        row = self.X.iloc[1]
        local_lime = lime_explainer.explain_instance(
            row=row,
            model=self.model,
            transaction_id="tx_lime_1",
            model_name="TestXGB",
            threshold=0.5,
            num_features=4,
            num_samples=200,
        )

        self.assertIsInstance(local_lime, LocalLimeExplanation)
        self.assertEqual(local_lime.transaction_id, "tx_lime_1")
        self.assertTrue(0.0 <= local_lime.predicted_probability <= 1.0)
        self.assertEqual(len(local_lime.all_weights), 4)

    def test_5_stability_analyzer_perturbation_and_metrics(self):
        """5. Verifies perturbation respects feature dimensions and computes stability scores."""
        stds = self.X.std()
        analyzer = ExplanationStabilityAnalyzer(
            feature_stds=stds,
            feature_names=list(self.X.columns),
            random_seed=42,
        )
        row = self.X.iloc[3]
        pert_row = analyzer.perturb_instance(row, noise_scale=0.02)

        self.assertEqual(len(pert_row), len(row))
        self.assertEqual(list(pert_row.index), list(row.index))
        # Ensure perturbations are strictly non-zero
        self.assertFalse(np.allclose(pert_row.values, row.values))

        # Evaluate SHAP stability
        shap_explainer = TreeSHAPExplainer(self.model, model_name="TestXGB", feature_names=list(self.X.columns))
        stab_res = analyzer.evaluate_shap_stability(row, shap_explainer, transaction_id="tx_stab_3", noise_scale=0.02)

        self.assertIsInstance(stab_res, InstanceStabilityResult)
        self.assertGreaterEqual(stab_res.spearman_rank_correlation, -1.0)
        self.assertLessEqual(stab_res.spearman_rank_correlation, 1.0)
        self.assertGreaterEqual(stab_res.top_5_feature_overlap, 0.0)
        self.assertLessEqual(stab_res.top_5_feature_overlap, 1.0)
        self.assertGreaterEqual(stab_res.mean_abs_attribution_change, 0.0)

    def test_6_latency_metrics_statistics_computation(self):
        """6. Verifies LatencyMetric distribution statistics calculations."""
        raw_timings = [2.0, 3.0, 4.0, 5.0, 6.0]
        metric = compute_metric_stats("TestOperation", raw_timings)

        self.assertIsInstance(metric, LatencyMetric)
        self.assertEqual(metric.operation_name, "TestOperation")
        self.assertEqual(metric.iterations, 5)
        self.assertAlmostEqual(metric.mean_ms, 4.0)
        self.assertAlmostEqual(metric.median_ms, 4.0)
        self.assertAlmostEqual(metric.min_ms, 2.0)
        self.assertAlmostEqual(metric.max_ms, 6.0)
        self.assertTrue(metric.meets_sub_5ms_target)

        # Above 5ms case
        high_timings = [10.0, 12.0, 14.0]
        high_metric = compute_metric_stats("HeavyOperation", high_timings)
        self.assertFalse(high_metric.meets_sub_5ms_target)

    def test_7_kernel_shap_explainer(self):
        """7. Verifies KernelSHAP explainer runs on small background sample."""
        bg = self.X.iloc[:15]
        kernel_explainer = KernelSHAPExplainer(self.model, background_sample=bg, model_name="TestXGB")
        row = self.X.iloc[0]
        exp = kernel_explainer.explain_instance(row, transaction_id="tx_kernel_0", nsamples=30)

        self.assertIsInstance(exp, LocalShapExplanation)
        self.assertEqual(exp.output_space, "probability space")
        self.assertTrue(0.0 <= exp.predicted_probability <= 1.0)
        self.assertEqual(len(exp.feature_contributions), self.X.shape[1])

    def test_8_error_handling_for_invalid_input(self):
        """8. Verifies helpful error when passing mismatched input dimensions."""
        explainer = TreeSHAPExplainer(self.model, model_name="TestXGB", feature_names=list(self.X.columns))
        # Input with 2 features instead of 6
        bad_input = np.array([1.0, 2.0])
        with self.assertRaises(Exception):
            _ = explainer.explain_instance(bad_input)


if __name__ == "__main__":
    unittest.main()
