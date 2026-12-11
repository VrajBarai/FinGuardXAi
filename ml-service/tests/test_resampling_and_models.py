"""Unit tests for Phase 3: SMOTE-Tomek Hybrid Resampling & Model Training.

Verifies:
1. Baseline reproducibility.
2. SMOTE-Tomek training and resampling logic.
3. Training-only resampling (validation data unchanged).
4. Validation and test class distributions preserved.
5. Resampled counts recorded.
6. Original validation data used for evaluation.
7. Output shapes of predictions and probabilities.
8. Probabilities bounded in [0, 1] and finite.
9. Consistent metric calculations.
10. Model serialization and deserialization fidelity.
11. Experiment result storage.
12. Class-weighted XGBoost functionality.
"""

from pathlib import Path
import shutil
import sys
import tempfile
from typing import Tuple
import unittest
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

# Add ml-service/src to sys.path
test_dir = Path(__file__).resolve().parent
src_dir = test_dir.parent / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from models.evaluation import (
    EvaluationMetrics,
    evaluate_predictions,
    find_optimal_threshold,
)
from models.trainer import (
    train_baseline_xgboost,
    train_smote_tomek_xgboost,
    train_class_weighted_xgboost,
)


def create_synthetic_imbalanced_data(
    n_samples: int = 500,
    n_features: int = 10,
    fraud_count: int = 25,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Creates a small imbalanced dataset for fast unit testing."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        rng.standard_normal((n_samples, n_features)),
        columns=[f"feat_{i}" for i in range(n_features)],
    )
    y = np.zeros(n_samples, dtype=int)
    fraud_idx = rng.choice(n_samples, size=fraud_count, replace=False)
    y[fraud_idx] = 1

    # Add predictive signal to fraud samples
    X.iloc[fraud_idx, 0] += 2.0
    X.iloc[fraud_idx, 1] -= 2.0

    return X, pd.Series(y, name="Class")


class TestResamplingAndModels(unittest.TestCase):
    """Test suite for Phase 3 models and resampling pipelines."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.X_train, self.y_train = create_synthetic_imbalanced_data(
            n_samples=400, n_features=8, fraud_count=20, seed=10
        )
        self.X_val, self.y_val = create_synthetic_imbalanced_data(
            n_samples=100, n_features=8, fraud_count=8, seed=20
        )

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    def test_1_baseline_reproducibility(self):
        """1. Verifies that baseline XGBoost is deterministic given the same seed."""
        model_1, _ = train_baseline_xgboost(self.X_train, self.y_train, params={"random_state": 42})
        model_2, _ = train_baseline_xgboost(self.X_train, self.y_train, params={"random_state": 42})

        prob_1 = model_1.predict_proba(self.X_val)[:, 1]
        prob_2 = model_2.predict_proba(self.X_val)[:, 1]

        np.testing.assert_allclose(prob_1, prob_2, rtol=1e-5)

    def test_2_smote_tomek_model_trainable(self):
        """2. Verifies that SMOTE-Tomek pipeline trains without errors."""
        model, dist, duration = train_smote_tomek_xgboost(
            self.X_train, self.y_train, random_seed=42, smote_k_neighbors=3
        )
        self.assertIsNotNone(model)
        self.assertGreater(duration, 0.0)
        self.assertGreater(dist.after_total, dist.before_total)

    def test_3_only_training_partition_resampled(self):
        """3. Verifies that validation data is never passed to or modified by resampling."""
        orig_val_len = len(self.X_val)
        orig_val_fraud = int(self.y_val.sum())

        model, _, _ = train_smote_tomek_xgboost(
            self.X_train, self.y_train, random_seed=42, smote_k_neighbors=3
        )

        self.assertEqual(len(self.X_val), orig_val_len)
        self.assertEqual(int(self.y_val.sum()), orig_val_fraud)

    def test_4_validation_class_distribution_preserved(self):
        """4. Verifies validation class balance remains identical before and after inference."""
        counts_before = self.y_val.value_counts().to_dict()
        model, _, _ = train_smote_tomek_xgboost(
            self.X_train, self.y_train, random_seed=42, smote_k_neighbors=3
        )
        _ = model.predict(self.X_val)
        counts_after = self.y_val.value_counts().to_dict()

        self.assertEqual(counts_before, counts_after)

    def test_5_resampled_examples_recorded(self):
        """5. Verifies resampled training class counts are explicitly recorded."""
        _, dist, _ = train_smote_tomek_xgboost(
            self.X_train, self.y_train, random_seed=42, smote_k_neighbors=3
        )
        self.assertEqual(dist.before_frauds, 20)
        self.assertEqual(dist.before_legit, 380)
        self.assertGreater(dist.after_frauds, 20)
        self.assertGreater(dist.resampling_duration_sec, 0.0)

    def test_6_original_validation_data_evaluated(self):
        """6. Verifies evaluation is executed strictly on the unresampled validation set."""
        model, _, dur = train_smote_tomek_xgboost(
            self.X_train, self.y_train, random_seed=42, smote_k_neighbors=3
        )
        val_prob = model.predict_proba(self.X_val)[:, 1]
        metrics = evaluate_predictions(self.y_val, val_prob, threshold=0.5, training_duration_sec=dur)

        # Total evaluation count must equal original validation set length
        total_eval_samples = metrics.true_positives + metrics.false_positives + metrics.true_negatives + metrics.false_negatives
        self.assertEqual(total_eval_samples, len(self.y_val))

    def test_7_prediction_output_shapes(self):
        """7. Verifies prediction shapes for both class labels and probabilities."""
        model, _ = train_baseline_xgboost(self.X_train, self.y_train)
        pred = model.predict(self.X_val)
        prob = model.predict_proba(self.X_val)

        self.assertEqual(pred.shape, (len(self.X_val),))
        self.assertEqual(prob.shape, (len(self.X_val), 2))

    def test_8_probabilities_bounded_and_finite(self):
        """8. Verifies predicted probabilities are finite and strictly within [0, 1]."""
        model, _ = train_baseline_xgboost(self.X_train, self.y_train)
        prob = model.predict_proba(self.X_val)[:, 1]

        self.assertTrue(np.all(np.isfinite(prob)))
        self.assertTrue(np.all(prob >= 0.0))
        self.assertTrue(np.all(prob <= 1.0))

    def test_9_metrics_consistency(self):
        """9. Verifies metrics are calculated consistently and confusion matrix sums match."""
        y_true = np.array([0, 0, 1, 1, 0, 1, 0, 0])
        y_prob = np.array([0.1, 0.2, 0.8, 0.9, 0.4, 0.3, 0.05, 0.7])
        metrics = evaluate_predictions(y_true, y_prob, threshold=0.5)

        self.assertEqual(metrics.true_positives, 2)
        self.assertEqual(metrics.false_positives, 1)
        self.assertEqual(metrics.false_negatives, 1)
        self.assertEqual(metrics.true_negatives, 4)

        # F1 = 2 * (2/3 * 2/3) / (2/3 + 2/3) = 2/3 = 0.6667
        self.assertAlmostEqual(metrics.precision, 2 / 3, places=4)
        self.assertAlmostEqual(metrics.recall, 2 / 3, places=4)
        self.assertAlmostEqual(metrics.f1_score, 2 / 3, places=4)

    def test_10_model_serialization_fidelity(self):
        """10. Verifies saved models can be reloaded and reproduce predictions."""
        model, _ = train_baseline_xgboost(self.X_train, self.y_train)
        model_path = Path(self.temp_dir) / "test_model.joblib"
        joblib.dump(model, model_path)

        reloaded = joblib.load(model_path)
        prob_orig = model.predict_proba(self.X_val)[:, 1]
        prob_reloaded = reloaded.predict_proba(self.X_val)[:, 1]

        np.testing.assert_allclose(prob_orig, prob_reloaded, rtol=1e-5)

    def test_11_threshold_optimizer(self):
        """11. Verifies find_optimal_threshold returns valid threshold and score."""
        y_true = np.array([0, 0, 1, 1, 0, 1, 0, 0])
        y_prob = np.array([0.1, 0.2, 0.8, 0.9, 0.4, 0.3, 0.05, 0.7])
        best_t, best_score = find_optimal_threshold(y_true, y_prob, metric="f1")

        self.assertTrue(0.01 <= best_t <= 0.99)
        self.assertGreaterEqual(best_score, 0.0)

    def test_12_class_weighted_model(self):
        """12. Verifies class-weighted XGBoost computes scale_pos_weight correctly."""
        model, duration, spw = train_class_weighted_xgboost(self.X_train, self.y_train)
        expected_spw = 380 / 20  # 19.0
        self.assertAlmostEqual(spw, expected_spw, places=4)
        self.assertIsNotNone(model)


if __name__ == "__main__":
    unittest.main()
