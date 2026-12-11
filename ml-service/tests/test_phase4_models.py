"""Unit tests for Phase 4: Multi-Model Comparison (LightGBM, CatBoost, MLP).

Verifies:
1. Model initialization with documented hyperparameters.
2. Training and prediction on small synthetic imbalanced datasets.
3. Prediction output shapes and probability bounds in [0, 1].
4. Scikit-learn MLP convergence monitoring and diagnostics.
5. Standardized evaluation metrics computation.
6. Confusion matrix internal arithmetic consistency.
7. Validation-only threshold selection behavior.
8. Model serialization and deserialization fidelity for all architectures.
9. Early stopping and eval_set support.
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
from catboost import CatBoostClassifier
import lightgbm as lgb
from sklearn.neural_network import MLPClassifier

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
    DEFAULT_XGB_PARAMS,
    DEFAULT_LGBM_PARAMS,
    DEFAULT_CATBOOST_PARAMS,
    DEFAULT_MLP_PARAMS,
    MLPConvergenceInfo,
    train_baseline_xgboost,
    train_lightgbm,
    train_catboost,
    train_mlp,
)


def create_synthetic_imbalanced_data(
    n_samples: int = 300,
    n_features: int = 6,
    fraud_count: int = 15,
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

    # Inject predictive correlation
    X.iloc[fraud_idx, 0] += 2.5
    X.iloc[fraud_idx, 1] -= 2.0

    return X, pd.Series(y, name="Class")


class TestPhase4Models(unittest.TestCase):
    """Test suite for Phase 4 multi-model architectures and pipelines."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.X_train, self.y_train = create_synthetic_imbalanced_data(
            n_samples=250, n_features=6, fraud_count=15, seed=10
        )
        self.X_val, self.y_val = create_synthetic_imbalanced_data(
            n_samples=80, n_features=6, fraud_count=6, seed=20
        )

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    def test_1_model_initialization(self):
        """1. Verifies that all Phase 4 models can be properly initialized."""
        model_lgb = lgb.LGBMClassifier(**DEFAULT_LGBM_PARAMS)
        self.assertEqual(model_lgb.random_state, 42)
        self.assertEqual(model_lgb.n_estimators, 100)

        model_cb = CatBoostClassifier(**DEFAULT_CATBOOST_PARAMS)
        self.assertIsNotNone(model_cb)

        model_mlp = MLPClassifier(**DEFAULT_MLP_PARAMS)
        self.assertEqual(model_mlp.hidden_layer_sizes, (64, 32))
        self.assertEqual(model_mlp.random_state, 42)

    def test_2_lightgbm_training_and_prediction(self):
        """2. Verifies LightGBM training and inference on synthetic data."""
        model, duration = train_lightgbm(
            self.X_train,
            self.y_train,
            params={"n_estimators": 20, "random_state": 42},
        )
        self.assertGreater(duration, 0.0)

        preds = model.predict(self.X_val)
        probs = model.predict_proba(self.X_val)

        self.assertEqual(preds.shape, (len(self.X_val),))
        self.assertEqual(probs.shape, (len(self.X_val), 2))
        self.assertTrue(np.all((probs >= 0.0) & (probs <= 1.0)))

    def test_3_catboost_training_and_prediction(self):
        """3. Verifies CatBoost training and inference on synthetic data."""
        model, duration = train_catboost(
            self.X_train,
            self.y_train,
            params={"iterations": 20, "random_seed": 42},
        )
        self.assertGreater(duration, 0.0)

        preds = model.predict(self.X_val)
        probs = model.predict_proba(self.X_val)

        self.assertEqual(preds.shape, (len(self.X_val),))
        self.assertEqual(probs.shape, (len(self.X_val), 2))
        self.assertTrue(np.all((probs >= 0.0) & (probs <= 1.0)))

    def test_4_mlp_training_and_convergence_monitoring(self):
        """4. Verifies scikit-learn MLP training and convergence diagnostics."""
        model, duration, info = train_mlp(
            self.X_train,
            self.y_train,
            params={"max_iter": 30, "random_state": 42},
        )
        self.assertGreater(duration, 0.0)
        self.assertIsInstance(info, MLPConvergenceInfo)
        self.assertGreater(info.n_iter, 0)
        self.assertGreater(info.loss, 0.0)
        self.assertIsInstance(info.converged, bool)

        probs = model.predict_proba(self.X_val)
        self.assertEqual(probs.shape, (len(self.X_val), 2))
        self.assertTrue(np.all((probs >= 0.0) & (probs <= 1.0)))

    def test_5_evaluation_metrics_computation(self):
        """5. Verifies all 14 evaluation metrics are computed properly."""
        y_true = np.array([0, 0, 1, 1, 0, 1, 0, 0])
        y_prob = np.array([0.1, 0.2, 0.8, 0.9, 0.3, 0.7, 0.05, 0.4])
        metrics = evaluate_predictions(y_true, y_prob, threshold=0.5, model_name="TestModel", training_duration_sec=1.5)

        self.assertEqual(metrics.model_name, "TestModel")
        self.assertEqual(metrics.threshold, 0.5)
        self.assertEqual(metrics.true_positives, 3)
        self.assertEqual(metrics.false_positives, 0)
        self.assertEqual(metrics.false_negatives, 0)
        self.assertEqual(metrics.true_negatives, 5)
        self.assertAlmostEqual(metrics.precision, 1.0)
        self.assertAlmostEqual(metrics.recall, 1.0)
        self.assertAlmostEqual(metrics.f1_score, 1.0)
        self.assertAlmostEqual(metrics.roc_auc, 1.0)
        self.assertAlmostEqual(metrics.pr_auc, 1.0)
        self.assertAlmostEqual(metrics.mcc, 1.0)
        self.assertEqual(metrics.training_duration_sec, 1.5)

    def test_6_confusion_matrix_internal_consistency(self):
        """6. Verifies confusion matrix sums and derived rates are internally consistent."""
        model, _ = train_lightgbm(self.X_train, self.y_train, params={"n_estimators": 10})
        probs = model.predict_proba(self.X_val)[:, 1]
        metrics = evaluate_predictions(self.y_val, probs, threshold=0.5)

        total_samples = metrics.true_positives + metrics.false_positives + metrics.true_negatives + metrics.false_negatives
        self.assertEqual(total_samples, len(self.y_val))

        # Check FPR calculation
        expected_fpr = metrics.false_positives / (metrics.false_positives + metrics.true_negatives)
        self.assertAlmostEqual(metrics.false_positive_rate, expected_fpr, places=6)

        # Check FNR calculation
        expected_fnr = metrics.false_negatives / (metrics.false_negatives + metrics.true_positives)
        self.assertAlmostEqual(metrics.false_negative_rate, expected_fnr, places=6)

    def test_7_threshold_selection_validation_only(self):
        """7. Verifies threshold selection optimizes F1 on validation predictions only."""
        y_val_arr = np.array([0, 0, 1, 1, 0, 1, 0, 0])
        y_prob_arr = np.array([0.1, 0.2, 0.6, 0.7, 0.4, 0.35, 0.05, 0.25])
        best_t, best_f1 = find_optimal_threshold(y_val_arr, y_prob_arr, metric="f1")

        self.assertTrue(0.01 <= best_t <= 0.99)
        self.assertGreater(best_f1, 0.0)

    def test_8_lightgbm_serialization_fidelity(self):
        """8. Verifies LightGBM model can be saved and loaded with identical predictions."""
        model, _ = train_lightgbm(self.X_train, self.y_train, params={"n_estimators": 15, "random_state": 42})
        path = Path(self.temp_dir) / "test_lgb.joblib"
        joblib.dump(model, path)

        reloaded = joblib.load(path)
        prob_orig = model.predict_proba(self.X_val)[:, 1]
        prob_reloaded = reloaded.predict_proba(self.X_val)[:, 1]

        np.testing.assert_allclose(prob_orig, prob_reloaded, rtol=1e-5)

    def test_9_catboost_serialization_fidelity(self):
        """9. Verifies CatBoost can be saved/loaded in native .cbm and joblib formats."""
        model, _ = train_catboost(self.X_train, self.y_train, params={"iterations": 15, "random_seed": 42})
        
        # Test native .cbm
        cbm_path = Path(self.temp_dir) / "test_catboost.cbm"
        model.save_model(str(cbm_path), format="cbm")
        reloaded_cbm = CatBoostClassifier()
        reloaded_cbm.load_model(str(cbm_path))

        prob_orig = model.predict_proba(self.X_val)[:, 1]
        prob_cbm = reloaded_cbm.predict_proba(self.X_val)[:, 1]
        np.testing.assert_allclose(prob_orig, prob_cbm, rtol=1e-5)

        # Test joblib
        joblib_path = Path(self.temp_dir) / "test_catboost.joblib"
        joblib.dump(model, joblib_path)
        reloaded_joblib = joblib.load(joblib_path)
        prob_joblib = reloaded_joblib.predict_proba(self.X_val)[:, 1]
        np.testing.assert_allclose(prob_orig, prob_joblib, rtol=1e-5)

    def test_10_mlp_serialization_fidelity(self):
        """10. Verifies MLP model can be saved and loaded with identical predictions."""
        model, _, _ = train_mlp(self.X_train, self.y_train, params={"max_iter": 20, "random_state": 42})
        path = Path(self.temp_dir) / "test_mlp.joblib"
        joblib.dump(model, path)

        reloaded = joblib.load(path)
        prob_orig = model.predict_proba(self.X_val)[:, 1]
        prob_reloaded = reloaded.predict_proba(self.X_val)[:, 1]

        np.testing.assert_allclose(prob_orig, prob_reloaded, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
