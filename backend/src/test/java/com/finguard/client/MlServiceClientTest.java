package com.finguard.client;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.finguard.config.AppConfig;
import com.finguard.config.MlServiceProperties;
import com.finguard.dto.request.PredictionRequestDto;
import com.finguard.dto.request.TransactionFeaturesDto;
import com.finguard.dto.response.MlServiceHealthDto;
import com.finguard.dto.response.ModelListResponseDto;
import com.finguard.dto.response.PredictionResponseDto;
import com.finguard.exception.MlServiceException;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.springframework.http.HttpMethod;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.test.web.client.MockRestServiceServer;
import org.springframework.web.client.RestClient;

import java.util.List;

import static org.junit.jupiter.api.Assertions.*;
import static org.springframework.test.web.client.match.MockRestRequestMatchers.*;
import static org.springframework.test.web.client.response.MockRestResponseCreators.*;

class MlServiceClientTest {

    private MockRestServiceServer mockServer;
    private MockRestServiceServer mockLimeServer;
    private MlServiceClient client;
    private ObjectMapper objectMapper;

    @BeforeEach
    void setUp() {
        objectMapper = new AppConfig().objectMapper();
        MlServiceProperties properties = new MlServiceProperties();
        properties.setBaseUrl("http://localhost:8000");

        RestClient.Builder builder = RestClient.builder();
        mockServer = MockRestServiceServer.bindTo(builder).build();
        RestClient restClient = builder.baseUrl(properties.getBaseUrl()).build();

        RestClient.Builder limeBuilder = RestClient.builder();
        mockLimeServer = MockRestServiceServer.bindTo(limeBuilder).build();
        RestClient limeRestClient = limeBuilder.baseUrl(properties.getBaseUrl()).build();

        client = new MlServiceClientImpl(restClient, limeRestClient, properties, objectMapper);
    }

    @Test
    @DisplayName("checkHealth() executes GET /health and parses response")
    void testCheckHealth_Success() {
        String json = """
            {
              "status": "healthy",
              "ready": true,
              "service": "FinGuard-XAI ML Inference Service",
              "version": "0.1.0",
              "uptime_seconds": 12.3,
              "models_loaded": true,
              "loaded_models": ["baseline_xgboost"],
              "default_model": "baseline_xgboost",
              "preprocessor_loaded": true,
              "timestamp": "2026-10-11T00:00:00Z"
            }
            """;

        mockServer.expect(requestTo("http://localhost:8000/health"))
                .andExpect(method(HttpMethod.GET))
                .andRespond(withSuccess(json, MediaType.APPLICATION_JSON));

        MlServiceHealthDto health = client.checkHealth();
        assertNotNull(health);
        assertEquals("healthy", health.getStatus());
        assertTrue(health.getReady());
        mockServer.verify();
    }

    @Test
    @DisplayName("getModels() executes GET /models and parses catalog")
    void testGetModels_Success() {
        String json = """
            {
              "models": [
                {
                  "id": "baseline_xgboost",
                  "name": "Baseline XGBoost",
                  "is_default": true,
                  "architecture": "Gradient Boosted Trees",
                  "default_threshold": 0.5,
                  "optimal_threshold": 0.1725,
                  "supported_explainers": ["shap", "lime"],
                  "feature_count": 30,
                  "metrics_summary": {"pr_auc": 0.82}
                }
              ],
              "default_model": "baseline_xgboost",
              "total_models": 1
            }
            """;

        mockServer.expect(requestTo("http://localhost:8000/models"))
                .andExpect(method(HttpMethod.GET))
                .andRespond(withSuccess(json, MediaType.APPLICATION_JSON));

        ModelListResponseDto result = client.getModels();
        assertNotNull(result);
        assertEquals(1, result.getTotalModels());
        assertEquals("baseline_xgboost", result.getDefaultModel());
        mockServer.verify();
    }

    @Test
    @DisplayName("predict() executes POST /predict and returns response")
    void testPredict_Success() {
        String json = """
            {
              "transaction_id": "tx_123",
              "model_name": "baseline_xgboost",
              "fraud_probability": 0.05,
              "predicted_class": 0,
              "threshold": 0.1725,
              "is_fraud": false,
              "latency_ms": 1.7
            }
            """;

        mockServer.expect(requestTo("http://localhost:8000/predict"))
                .andExpect(method(HttpMethod.POST))
                .andRespond(withSuccess(json, MediaType.APPLICATION_JSON));

        PredictionRequestDto req = new PredictionRequestDto();
        req.setTransactionId("tx_123");
        req.setModelName("baseline_xgboost");
        req.setTransaction(new TransactionFeaturesDto());

        PredictionResponseDto resp = client.predict(req);
        assertNotNull(resp);
        assertEquals("tx_123", resp.getTransactionId());
        assertEquals(0.05, resp.getFraudProbability());
        assertFalse(resp.getIsFraud());
        mockServer.verify();
    }

    @Test
    @DisplayName("predict() throws MlServiceException when FastAPI returns 400 Bad Request")
    void testPredict_Http400_ThrowsMlServiceException() {
        String errorJson = """
            {
              "error": "Model Not Found",
              "detail": {"requested_model": "invalid_model"}
            }
            """;

        mockServer.expect(requestTo("http://localhost:8000/predict"))
                .andExpect(method(HttpMethod.POST))
                .andRespond(withBadRequest().body(errorJson).contentType(MediaType.APPLICATION_JSON));

        PredictionRequestDto req = new PredictionRequestDto();
        req.setModelName("invalid_model");

        MlServiceException ex = assertThrows(MlServiceException.class, () -> client.predict(req));
        assertEquals(HttpStatus.BAD_REQUEST, ex.getStatusCode());
        mockServer.verify();
    }
}
