"""Unit and Integration Tests for FinGuard-XAI FastAPI Microservice (Phase 6).

Verifies:
1. Health and readiness endpoints (200 on healthy, 503 on degraded/unready).
2. Model catalog listing and capabilities.
3. Prediction endpoint correctness, response schema, and latency reporting.
4. Input validation: rejection of missing features, extra features ('Class'), NaNs, Infs.
5. TreeSHAP explanation endpoint: response schema, margin additive consistency, separate latencies, caveats.
6. LIME explanation endpoint: response schema, surrogate R^2, rule weights, latency warning, caveats.
7. Model selection and error handling: unknown model names (400), explainer incompatibility.
8. Model loading failure and readiness failure handling.
9. Frozen preprocessing invariance (never refits).
"""

import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
from fastapi.testclient import TestClient

# Ensure ml-service/src is in sys.path
test_dir = Path(__file__).resolve().parent
src_dir = test_dir.parent / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from api.app import create_app
from api.model_registry import ModelNotReadyError, ModelRegistry
from api.schemas import FEATURE_COLUMNS, TransactionFeatures


def create_valid_transaction_dict() -> dict:
    """Creates a dictionary of 30 valid numeric features matching the benchmark schema."""
    tx = {"Time": 500.0, "Amount": 150.0}
    for i in range(1, 29):
        tx[f"V{i}"] = 0.05 * (-1.0 if i % 2 == 0 else 1.0)
    return tx


class TestFinGuardApi(unittest.TestCase):
    """Test suite for FastAPI endpoints and model inference serving."""

    @classmethod
    def setUpClass(cls):
        """Initializes FastAPI test client once with full application lifespan."""
        cls.app = create_app()
        cls.client = TestClient(cls.app)
        cls.client.__enter__()

    @classmethod
    def tearDownClass(cls):
        """Tears down the test client and releases resources."""
        cls.client.__exit__(None, None, None)

    def test_01_root_service_info(self):
        """GET / returns service metadata and endpoint links."""
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["service_name"], "FinGuard-XAI ML Inference Service")
        self.assertEqual(data["version"], "0.1.0")
        self.assertEqual(data["status"], "running")
        self.assertIn("endpoints", data)
        self.assertIn("predict", data["endpoints"])

    def test_02_health_endpoint_healthy(self):
        """GET /health reports healthy status and loaded model inventory."""
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["status"], "healthy")
        self.assertTrue(data["ready"])
        self.assertTrue(data["models_loaded"])
        self.assertTrue(data["preprocessor_loaded"])
        self.assertIn("baseline_xgboost", data["loaded_models"])
        self.assertGreaterEqual(data["uptime_seconds"], 0.0)

    def test_03_models_listing(self):
        """GET /models returns list of registered models and their capabilities."""
        resp = self.client.get("/models")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertGreaterEqual(data["total_models"], 3)
        self.assertEqual(data["default_model"], "baseline_xgboost")

        model_ids = [m["id"] for m in data["models"]]
        self.assertIn("baseline_xgboost", model_ids)
        self.assertIn("catboost", model_ids)
        self.assertIn("lightgbm", model_ids)

        for m in data["models"]:
            self.assertEqual(m["feature_count"], 30)
            self.assertIn("optimal_threshold", m)
            self.assertIn("architecture", m)
            self.assertIn("metrics_summary", m)
            if m["id"] == "baseline_xgboost":
                self.assertTrue(m["is_default"])
                self.assertIn("shap", m["supported_explainers"])
                self.assertIn("lime", m["supported_explainers"])

    def test_04_predict_valid_default_model(self):
        """POST /predict generates probability and class for valid transaction."""
        payload = {
            "transaction": create_valid_transaction_dict(),
            "transaction_id": "test_tx_001",
        }
        resp = self.client.post("/predict", json=payload)
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["transaction_id"], "test_tx_001")
        self.assertEqual(data["model_name"], "baseline_xgboost")
        self.assertGreaterEqual(data["fraud_probability"], 0.0)
        self.assertLessEqual(data["fraud_probability"], 1.0)
        self.assertIn(data["predicted_class"], [0, 1])
        self.assertEqual(data["is_fraud"], bool(data["predicted_class"] == 1))
        self.assertGreater(data["latency_ms"], 0.0)

    def test_05_predict_explicit_model_and_threshold(self):
        """POST /predict honors explicit alternative model and custom threshold."""
        payload = {
            "transaction": create_valid_transaction_dict(),
            "model_name": "catboost",
            "threshold": 0.75,
            "transaction_id": "test_catboost_002",
        }
        resp = self.client.post("/predict", json=payload)
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["model_name"], "catboost")
        self.assertEqual(data["threshold"], 0.75)
        self.assertEqual(data["transaction_id"], "test_catboost_002")

    def test_06_predict_rejects_extra_feature_class(self):
        """POST /predict strictly rejects 'Class' in input transaction."""
        tx = create_valid_transaction_dict()
        tx["Class"] = 0  # Forbidden extra field
        payload = {"transaction": tx}
        resp = self.client.post("/predict", json=payload)
        self.assertEqual(resp.status_code, 422)
        data = resp.json()
        self.assertEqual(data["error"], "Validation Error")
        field_names = [d["field"] for d in data["detail"]]
        self.assertTrue(any("Class" in f for f in field_names))

    def test_07_predict_rejects_missing_feature(self):
        """POST /predict rejects inputs with missing required feature columns."""
        tx = create_valid_transaction_dict()
        del tx["Amount"]  # Missing required column
        payload = {"transaction": tx}
        resp = self.client.post("/predict", json=payload)
        self.assertEqual(resp.status_code, 422)
        data = resp.json()
        self.assertEqual(data["error"], "Validation Error")
        field_names = [d["field"] for d in data["detail"]]
        self.assertTrue(any("Amount" in f for f in field_names))

    def test_08_predict_rejects_nan_and_infinite_values(self):
        """POST /predict rejects NaN and Infinite values in numeric features."""
        tx = create_valid_transaction_dict()
        raw_json_str = json.dumps({"transaction": tx})

        # Test NaN
        nan_body = raw_json_str.replace("500.0", "NaN")
        resp_nan = self.client.post(
            "/predict",
            content=nan_body,
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(resp_nan.status_code, 422)

        # Test +Infinity
        inf_body = raw_json_str.replace("500.0", "Infinity")
        resp_inf = self.client.post(
            "/predict",
            content=inf_body,
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(resp_inf.status_code, 422)

    def test_09_predict_rejects_unknown_model_name(self):
        """POST /predict returns 400 when an unknown model name is supplied."""
        payload = {
            "transaction": create_valid_transaction_dict(),
            "model_name": "unsupported_deep_forest",
        }
        resp = self.client.post("/predict", json=payload)
        self.assertEqual(resp.status_code, 400)
        data = resp.json()
        self.assertEqual(data["error"], "Model Not Found")
        self.assertIn("unsupported_deep_forest", data["detail"]["requested_model"])
        self.assertIn("baseline_xgboost", data["detail"]["available_models"])

    def test_10_shap_explanation_structure_and_additivity(self):
        """POST /explain/shap returns structured TreeSHAP attributions and verifies additivity."""
        payload = {
            "transaction": create_valid_transaction_dict(),
            "model_name": "baseline_xgboost",
            "top_k": 5,
            "transaction_id": "test_shap_001",
        }
        resp = self.client.post("/explain/shap", json=payload)
        self.assertEqual(resp.status_code, 200)
        data = resp.json()

        self.assertEqual(data["transaction_id"], "test_shap_001")
        self.assertEqual(data["model_name"], "baseline_xgboost")
        self.assertEqual(data["explanation_method"], "TreeSHAP")
        self.assertEqual(data["output_space"], "raw margin / log-odds")

        # Mathematical additive verification
        self.assertTrue(data["is_additively_consistent"])
        self.assertLess(data["additive_difference"], 1e-4)

        # Feature contributions verification
        self.assertEqual(len(data["all_contributions"]), 30)
        self.assertLessEqual(len(data["top_positive_contributions"]), 5)
        self.assertLessEqual(len(data["top_negative_contributions"]), 5)

        # Latencies measured separately
        self.assertGreater(data["prediction_latency_ms"], 0.0)
        self.assertGreater(data["explanation_latency_ms"], 0.0)
        self.assertGreater(data["total_latency_ms"], 0.0)

        # Caveats presence
        self.assertGreaterEqual(len(data["caveats"]), 3)
        self.assertTrue(any("causality" in c.lower() for c in data["caveats"]))

    def test_11_shap_unsupported_model_returns_400(self):
        """POST /explain/shap returns 400 when an incompatible model is requested."""
        payload = {
            "transaction": create_valid_transaction_dict(),
            "model_name": "mlp",
        }
        resp = self.client.post("/explain/shap", json=payload)
        self.assertEqual(resp.status_code, 400)
        data = resp.json()
        self.assertEqual(data["error"], "Explainer Incompatible")

    def test_12_lime_explanation_structure(self):
        """POST /explain/lime returns structured surrogate explanation and warnings."""
        # Use num_samples=50 for fast unit test execution
        payload = {
            "transaction": create_valid_transaction_dict(),
            "model_name": "baseline_xgboost",
            "num_features": 6,
            "num_samples": 50,
            "transaction_id": "test_lime_001",
        }
        resp = self.client.post("/explain/lime", json=payload)
        self.assertEqual(resp.status_code, 200)
        data = resp.json()

        self.assertEqual(data["transaction_id"], "test_lime_001")
        self.assertEqual(data["model_name"], "baseline_xgboost")
        self.assertIn("LIME", data["explanation_method"])
        self.assertIn("local linear surrogate", data["output_space"])
        self.assertIn("surrogate_score_r2", data)
        self.assertIn("intercept", data)
        self.assertGreater(len(data["all_weights"]), 0)

        # Separate latency measurements
        self.assertGreater(data["prediction_latency_ms"], 0.0)
        self.assertGreater(data["explanation_latency_ms"], 0.0)

        # Latency warning and caveats
        self.assertIn("latency_warning", data)
        self.assertGreaterEqual(len(data["caveats"]), 2)
        self.assertTrue(any("causality" in c.lower() for c in data["caveats"]))

    def test_13_model_registry_unready_state(self):
        """Tests that unready model registry raises 503 and reports health correctly."""
        # Create an unready registry pointing to an empty directory
        with tempfile.TemporaryDirectory() as tmpdir:
            empty_reg = ModelRegistry(project_root=Path(tmpdir))
            empty_reg.load_artifacts()
            self.assertFalse(empty_reg.is_ready)

            # Direct method call raises ModelNotReadyError
            feat = TransactionFeatures(**create_valid_transaction_dict())
            with self.assertRaises(ModelNotReadyError):
                empty_reg.predict(feat)

            health = empty_reg.get_health()
            self.assertEqual(health.status, "unhealthy")
            self.assertFalse(health.ready)

    def test_14_frozen_preprocessing_invariance(self):
        """Verifies that preprocessing applies frozen scale parameters and preserves V1-V28."""
        reg: ModelRegistry = self.app.state.registry
        feat_dict = create_valid_transaction_dict()
        feat_dict["Time"] = 100000.0
        feat_dict["Amount"] = 93.83
        feat = TransactionFeatures(**feat_dict)

        arr_2d, df_1row = reg.preprocess_features(feat)

        # Verify exact shapes
        self.assertEqual(arr_2d.shape, (1, 30))
        self.assertEqual(df_1row.shape, (1, 30))
        self.assertEqual(list(df_1row.columns), FEATURE_COLUMNS)

        # Verify Time standardization: (100000.0 - mean) / scale
        expected_time = (100000.0 - reg.time_mean) / reg.time_scale
        self.assertAlmostEqual(arr_2d[0, 0], expected_time, places=5)

        # Verify Amount robust scaling: (93.83 - 22.0) / 71.83 = 71.83 / 71.83 = 1.0
        expected_amount = (93.83 - reg.amount_center) / reg.amount_scale
        self.assertAlmostEqual(arr_2d[0, 29], expected_amount, places=5)
        self.assertAlmostEqual(arr_2d[0, 29], 1.0, places=4)

        # Verify V1-V28 are preserved untransformed
        for i in range(1, 29):
            col = f"V{i}"
            col_idx = FEATURE_COLUMNS.index(col)
            self.assertAlmostEqual(arr_2d[0, col_idx], feat_dict[col], places=5)


if __name__ == "__main__":
    unittest.main()
