package com.finguard.controller;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.finguard.client.MlServiceClient;
import com.finguard.dto.request.LimeExplanationRequestDto;
import com.finguard.dto.request.PredictionRequestDto;
import com.finguard.dto.request.ShapExplanationRequestDto;
import com.finguard.dto.request.TransactionFeaturesDto;
import com.finguard.dto.response.FeatureContributionDto;
import com.finguard.dto.response.LimeExplanationResponseDto;
import com.finguard.dto.response.LimeRuleWeightDto;
import com.finguard.dto.response.ModelInfoDto;
import com.finguard.dto.response.ModelListResponseDto;
import com.finguard.dto.response.PredictionResponseDto;
import com.finguard.dto.response.ShapExplanationResponseDto;
import com.finguard.exception.GlobalExceptionHandler;
import com.finguard.exception.HistoryPersistenceException;
import com.finguard.exception.MlServiceException;
import com.finguard.exception.MlServiceUnavailableException;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.autoconfigure.web.servlet.WebMvcTest;
import org.springframework.boot.test.mock.mockito.MockBean;
import org.springframework.context.annotation.Import;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.test.web.servlet.MockMvc;

import java.util.HashMap;
import java.util.List;
import java.util.Map;

import static org.hamcrest.Matchers.*;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.doThrow;
import static org.mockito.Mockito.when;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.*;

import org.springframework.security.test.context.support.WithMockUser;
import com.finguard.security.SecurityConfig;

@WebMvcTest(FraudDetectionController.class)
@Import({SecurityConfig.class, GlobalExceptionHandler.class})
@WithMockUser(roles = "ANALYST")
class FraudDetectionControllerTest {

    @Autowired
    private MockMvc mockMvc;

    @Autowired
    private ObjectMapper objectMapper;

    @MockBean
    private MlServiceClient mlServiceClient;

    @MockBean
    private com.finguard.service.TransactionAnalysisService transactionAnalysisService;

    private Map<String, Object> createValidTransactionMap() {
        Map<String, Object> tx = new HashMap<>();
        tx.put("Time", 500.0);
        tx.put("Amount", 125.50);
        for (int i = 1; i <= 28; i++) {
            tx.put("V" + i, 0.05 * (i % 2 == 0 ? -1.0 : 1.0));
        }
        return tx;
    }

    @Test
    @DisplayName("POST /api/predict with valid transaction returns 200 OK and records history")
    void testPredict_ValidTransaction_Returns200() throws Exception {
        PredictionResponseDto mockResponse = new PredictionResponseDto();
        mockResponse.setTransactionId("tx_test_001");
        mockResponse.setModelName("baseline_xgboost");
        mockResponse.setFraudProbability(0.00012);
        mockResponse.setPredictedClass(0);
        mockResponse.setThreshold(0.1725);
        mockResponse.setIsFraud(false);
        mockResponse.setLatencyMs(1.85);

        when(mlServiceClient.predict(any(PredictionRequestDto.class))).thenReturn(mockResponse);

        Map<String, Object> payload = Map.of(
                "transaction", createValidTransactionMap(),
                "transaction_id", "tx_test_001",
                "model_name", "baseline_xgboost"
        );

        mockMvc.perform(post("/api/predict")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(objectMapper.writeValueAsString(payload)))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.transaction_id", is("tx_test_001")))
                .andExpect(jsonPath("$.model_name", is("baseline_xgboost")))
                .andExpect(jsonPath("$.fraud_probability", closeTo(0.00012, 0.00001)))
                .andExpect(jsonPath("$.predicted_class", is(0)))
                .andExpect(jsonPath("$.is_fraud", is(false)))
                .andExpect(jsonPath("$.latency_ms", is(1.85)));

        org.mockito.Mockito.verify(transactionAnalysisService)
                .recordPrediction(any(PredictionRequestDto.class), any(PredictionResponseDto.class));
    }

    @Test
    @DisplayName("POST /api/predict when history persistence fails returns 500 Internal Server Error (Persistence Failure Policy)")
    void testPredict_PersistenceFailure_Returns500() throws Exception {
        PredictionResponseDto mockResponse = new PredictionResponseDto();
        mockResponse.setTransactionId("tx_persist_fail");
        mockResponse.setModelName("baseline_xgboost");
        mockResponse.setIsFraud(false);

        when(mlServiceClient.predict(any(PredictionRequestDto.class))).thenReturn(mockResponse);
        when(transactionAnalysisService.recordPrediction(any(), any()))
                .thenThrow(new com.finguard.exception.HistoryPersistenceException("Database unreachable"));

        Map<String, Object> payload = Map.of(
                "transaction", createValidTransactionMap(),
                "transaction_id", "tx_persist_fail"
        );

        mockMvc.perform(post("/api/predict")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(objectMapper.writeValueAsString(payload)))
                .andExpect(status().isInternalServerError())
                .andExpect(jsonPath("$.error", is("Persistence Failure")))
                .andExpect(jsonPath("$.detail", containsString("Database unreachable")));
    }

    @Test
    @DisplayName("POST /api/predict with extra field 'Class' returns 400 Bad Request")
    void testPredict_ExtraFieldClass_Returns400() throws Exception {
        Map<String, Object> tx = createValidTransactionMap();
        tx.put("Class", 1); // Strictly forbidden ground-truth label

        Map<String, Object> payload = Map.of("transaction", tx);

        mockMvc.perform(post("/api/predict")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(objectMapper.writeValueAsString(payload)))
                .andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.error", is("Validation Error")))
                .andExpect(jsonPath("$.detail[0].field", is("Class")))
                .andExpect(jsonPath("$.detail[0].message", containsString("Extra inputs are not permitted")));
    }

    @Test
    @DisplayName("POST /api/predict with missing feature 'Amount' returns 400 Bad Request")
    void testPredict_MissingAmount_Returns400() throws Exception {
        Map<String, Object> tx = createValidTransactionMap();
        tx.remove("Amount");

        Map<String, Object> payload = Map.of("transaction", tx);

        mockMvc.perform(post("/api/predict")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(objectMapper.writeValueAsString(payload)))
                .andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.error", is("Validation Error")))
                .andExpect(jsonPath("$.detail", hasItem(allOf(
                        hasEntry("field", "transaction.amount"),
                        hasEntry("message", "Field 'Amount' is required")
                ))));
    }

    @Test
    @DisplayName("POST /api/predict with NaN value returns 400 Bad Request")
    void testPredict_NanValue_Returns400() throws Exception {
        Map<String, Object> tx = createValidTransactionMap();
        String jsonStr = objectMapper.writeValueAsString(Map.of("transaction", tx));
        // Replace numerical value with NaN literal
        String invalidJson = jsonStr.replace("500.0", "NaN");

        mockMvc.perform(post("/api/predict")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(invalidJson))
                .andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.error", is("Validation Error")))
                .andExpect(jsonPath("$.detail", containsString("NaN and Infinity are not permitted")));
    }

    @Test
    @DisplayName("POST /api/predict when ML service returns 400 Bad Request propagates 400")
    void testPredict_UnknownModel_Propagates400() throws Exception {
        Map<String, Object> errorBody = Map.of(
                "error", "Model Not Found",
                "detail", Map.of("requested_model", "unknown_model")
        );
        when(mlServiceClient.predict(any(PredictionRequestDto.class)))
                .thenThrow(new MlServiceException(HttpStatus.BAD_REQUEST, errorBody));

        Map<String, Object> payload = Map.of(
                "transaction", createValidTransactionMap(),
                "model_name", "unknown_model"
        );

        mockMvc.perform(post("/api/predict")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(objectMapper.writeValueAsString(payload)))
                .andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.error", is("ML Service Error")))
                .andExpect(jsonPath("$.detail.error", is("Model Not Found")));
    }

    @Test
    @DisplayName("POST /api/predict when ML service unreachable returns 503 Service Unavailable")
    void testPredict_MlServiceUnavailable_Returns503() throws Exception {
        when(mlServiceClient.predict(any(PredictionRequestDto.class)))
                .thenThrow(new MlServiceUnavailableException("Connection refused"));

        Map<String, Object> payload = Map.of("transaction", createValidTransactionMap());

        mockMvc.perform(post("/api/predict")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(objectMapper.writeValueAsString(payload)))
                .andExpect(status().isServiceUnavailable())
                .andExpect(jsonPath("$.error", is("Service Unavailable")))
                .andExpect(jsonPath("$.detail", containsString("unreachable or timed out")));
    }

    @Test
    @DisplayName("GET /api/models returns 200 OK with model list")
    void testGetModels_Returns200() throws Exception {
        ModelInfoDto modelInfo = new ModelInfoDto();
        modelInfo.setId("baseline_xgboost");
        modelInfo.setName("Baseline XGBoost");
        modelInfo.setIsDefault(true);
        modelInfo.setArchitecture("Histogram Gradient Boosted Trees");
        modelInfo.setDefaultThreshold(0.5);
        modelInfo.setOptimalThreshold(0.1725);
        modelInfo.setSupportedExplainers(List.of("shap", "lime"));
        modelInfo.setFeatureCount(30);

        ModelListResponseDto catalog = new ModelListResponseDto();
        catalog.setModels(List.of(modelInfo));
        catalog.setDefaultModel("baseline_xgboost");
        catalog.setTotalModels(1);

        when(mlServiceClient.getModels()).thenReturn(catalog);

        mockMvc.perform(get("/api/models"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.default_model", is("baseline_xgboost")))
                .andExpect(jsonPath("$.total_models", is(1)))
                .andExpect(jsonPath("$.models[0].id", is("baseline_xgboost")))
                .andExpect(jsonPath("$.models[0].optimal_threshold", is(0.1725)))
                .andExpect(jsonPath("$.models[0].supported_explainers", hasItems("shap", "lime")));
    }

    @Test
    @DisplayName("POST /api/explain/shap returns 200 OK with additive consistency check")
    void testExplainShap_Returns200() throws Exception {
        ShapExplanationResponseDto shapResponse = new ShapExplanationResponseDto();
        shapResponse.setTransactionId("tx_shap_001");
        shapResponse.setModelName("baseline_xgboost");
        shapResponse.setFraudProbability(0.985);
        shapResponse.setPredictedClass(1);
        shapResponse.setThreshold(0.1725);
        shapResponse.setExplanationMethod("TreeSHAP");
        shapResponse.setOutputSpace("raw margin / log-odds");
        shapResponse.setBaseValue(-8.4447);
        shapResponse.setRawModelOutput(4.2346);
        shapResponse.setAdditiveSum(4.2346);
        shapResponse.setAdditiveDifference(0.00000047);
        shapResponse.setIsAdditivelyConsistent(true);
        shapResponse.setTopPositiveContributions(List.of(
                new FeatureContributionDto("V14", 4.81, -4.28),
                new FeatureContributionDto("V4", 3.65, 3.99)
        ));
        shapResponse.setTopNegativeContributions(List.of(
                new FeatureContributionDto("V8", -0.45, 1.39)
        ));
        shapResponse.setPredictionLatencyMs(1.53);
        shapResponse.setExplanationLatencyMs(2.45);
        shapResponse.setTotalLatencyMs(3.98);
        shapResponse.setCaveats(List.of("Attribution does not imply causality"));

        when(mlServiceClient.explainShap(any(ShapExplanationRequestDto.class))).thenReturn(shapResponse);

        Map<String, Object> payload = Map.of(
                "transaction", createValidTransactionMap(),
                "transaction_id", "tx_shap_001",
                "top_k", 2
        );

        mockMvc.perform(post("/api/explain/shap")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(objectMapper.writeValueAsString(payload)))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.transaction_id", is("tx_shap_001")))
                .andExpect(jsonPath("$.is_additively_consistent", is(true)))
                .andExpect(jsonPath("$.output_space", is("raw margin / log-odds")))
                .andExpect(jsonPath("$.top_positive_contributions", hasSize(2)))
                .andExpect(jsonPath("$.top_negative_contributions", hasSize(1)))
                .andExpect(jsonPath("$.prediction_latency_ms", is(1.53)))
                .andExpect(jsonPath("$.explanation_latency_ms", is(2.45)))
                .andExpect(jsonPath("$.caveats", hasItem(containsString("causality"))));
    }

    @Test
    @DisplayName("POST /api/explain/lime returns 200 OK with rule weights and warning")
    void testExplainLime_Returns200() throws Exception {
        LimeExplanationResponseDto limeResponse = new LimeExplanationResponseDto();
        limeResponse.setTransactionId("tx_lime_001");
        limeResponse.setModelName("baseline_xgboost");
        limeResponse.setFraudProbability(0.985);
        limeResponse.setPredictedClass(1);
        limeResponse.setThreshold(0.1725);
        limeResponse.setExplanationMethod("LIME");
        limeResponse.setOutputSpace("local linear surrogate fraud probability space");
        limeResponse.setIntercept(0.12);
        limeResponse.setSurrogateScoreR2(0.85);
        limeResponse.setTopSupportingFeatures(List.of(
                new LimeRuleWeightDto("V14 <= -1.82", 0.42)
        ));
        limeResponse.setTopOpposingFeatures(List.of(
                new LimeRuleWeightDto("V8 > 0.5", -0.15)
        ));
        limeResponse.setPredictionLatencyMs(1.53);
        limeResponse.setExplanationLatencyMs(245.0);
        limeResponse.setTotalLatencyMs(246.53);
        limeResponse.setLatencyWarning("LIME involves Monte Carlo perturbation overhead");
        limeResponse.setCaveats(List.of("Surrogate weights do not establish causality"));

        when(mlServiceClient.explainLime(any(LimeExplanationRequestDto.class))).thenReturn(limeResponse);

        Map<String, Object> payload = Map.of(
                "transaction", createValidTransactionMap(),
                "transaction_id", "tx_lime_001",
                "num_samples", 500
        );

        mockMvc.perform(post("/api/explain/lime")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(objectMapper.writeValueAsString(payload)))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.transaction_id", is("tx_lime_001")))
                .andExpect(jsonPath("$.surrogate_score_r2", is(0.85)))
                .andExpect(jsonPath("$.top_supporting_features[0].rule", is("V14 <= -1.82")))
                .andExpect(jsonPath("$.latency_warning", containsString("Monte Carlo")))
                .andExpect(jsonPath("$.caveats", hasItem(containsString("causality"))));
    }

    @Test
    @DisplayName("Regression Test: GET /api/predict returns 405 Method Not Allowed instead of 500 Internal Server Error")
    void testPredict_GetMethodNotSupported_Returns405() throws Exception {
        mockMvc.perform(get("/api/predict"))
                .andExpect(status().isMethodNotAllowed())
                .andExpect(jsonPath("$.error", is("Method Not Allowed")))
                .andExpect(jsonPath("$.detail", containsString("Request method 'GET' is not supported")));
    }

    @Test
    @DisplayName("Regression Test: TransactionFeaturesDto serialization excludes 'finiteNumeric'")
    void testTransactionFeaturesDto_Serialization_DoesNotContainFiniteNumeric() throws Exception {
        Map<String, Object> map = createValidTransactionMap();
        TransactionFeaturesDto dto = objectMapper.convertValue(map, TransactionFeaturesDto.class);
        String serialized = objectMapper.writeValueAsString(dto);

        org.junit.jupiter.api.Assertions.assertFalse(
                serialized.contains("finiteNumeric"),
                "Serialized JSON must not contain 'finiteNumeric' property, as FastAPI strictly rejects extra inputs"
        );
    }

    @Test
    @DisplayName("POST /api/predict with Infinity value returns 400 Bad Request")
    void testPredict_InfinityValue_Returns400() throws Exception {
        Map<String, Object> tx = createValidTransactionMap();
        String jsonStr = objectMapper.writeValueAsString(Map.of("transaction", tx));
        String invalidJson = jsonStr.replace("500.0", "Infinity");

        mockMvc.perform(post("/api/predict")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(invalidJson))
                .andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.error", is("Validation Error")))
                .andExpect(jsonPath("$.detail", containsString("NaN and Infinity are not permitted")));
    }

    @Test
    @DisplayName("POST /api/predict with negative Amount returns 400 Bad Request")
    void testPredict_NegativeAmount_Returns400() throws Exception {
        Map<String, Object> tx = createValidTransactionMap();
        tx.put("Amount", -50.0);

        Map<String, Object> payload = Map.of("transaction", tx);

        mockMvc.perform(post("/api/predict")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(objectMapper.writeValueAsString(payload)))
                .andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.error", is("Validation Error")))
                .andExpect(jsonPath("$.detail", hasItem(allOf(
                        hasEntry("field", "transaction.amount"),
                        hasEntry("message", "Field 'Amount' must be greater than or equal to 0.0")
                ))));
    }

    @Test
    @DisplayName("POST /api/predict with negative Time returns 400 Bad Request")
    void testPredict_NegativeTime_Returns400() throws Exception {
        Map<String, Object> tx = createValidTransactionMap();
        tx.put("Time", -10.0);

        Map<String, Object> payload = Map.of("transaction", tx);

        mockMvc.perform(post("/api/predict")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(objectMapper.writeValueAsString(payload)))
                .andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.error", is("Validation Error")))
                .andExpect(jsonPath("$.detail", hasItem(allOf(
                        hasEntry("field", "transaction.time"),
                        hasEntry("message", "Field 'Time' must be greater than or equal to 0.0")
                ))));
    }

    @Test
    @DisplayName("POST /api/predict with invalid threshold returns 400 Bad Request")
    void testPredict_InvalidThreshold_Returns400() throws Exception {
        Map<String, Object> payload = Map.of(
                "transaction", createValidTransactionMap(),
                "threshold", 1.5
        );

        mockMvc.perform(post("/api/predict")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(objectMapper.writeValueAsString(payload)))
                .andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.error", is("Validation Error")));
    }

    @Test
    @DisplayName("POST /api/predict when database persistence fails returns 500 without leaking SQL or stack traces")
    void testPredict_PersistenceFailure_Returns500WithoutLeakingDetails() throws Exception {
        PredictionResponseDto responseDto = new PredictionResponseDto();
        responseDto.setTransactionId("tx_persist_err_01");
        responseDto.setModelName("baseline_xgboost");
        responseDto.setFraudProbability(0.85);
        responseDto.setPredictedClass(1);
        responseDto.setThreshold(0.1725);
        responseDto.setIsFraud(true);
        responseDto.setLatencyMs(3.2);

        when(mlServiceClient.predict(any(PredictionRequestDto.class))).thenReturn(responseDto);
        doThrow(new HistoryPersistenceException("Internal SQL constraint: INSERT INTO transaction_analyses failed for table"))
                .when(transactionAnalysisService).recordPrediction(any(), any());

        Map<String, Object> payload = Map.of("transaction", createValidTransactionMap());

        mockMvc.perform(post("/api/predict")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(objectMapper.writeValueAsString(payload)))
                .andExpect(status().isInternalServerError())
                .andExpect(jsonPath("$.error", is("Persistence Failure")))
                .andExpect(jsonPath("$.detail", not(containsString("SQL"))))
                .andExpect(jsonPath("$.detail", not(containsString("INSERT INTO"))))
                .andExpect(jsonPath("$.detail", not(containsString("transaction_analyses"))))
                .andExpect(jsonPath("$.detail", containsString("could not be persisted")));
    }

    @Test
    @DisplayName("POST /api/explain/shap with unsupported MLP model returns 400 Bad Request")
    void testExplainShap_MlpModelNotSupported_Returns400() throws Exception {
        Map<String, Object> payload = Map.of(
                "transaction", createValidTransactionMap(),
                "model_name", "mlp"
        );

        mockMvc.perform(post("/api/explain/shap")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(objectMapper.writeValueAsString(payload)))
                .andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.error", is("Validation Error")))
                .andExpect(jsonPath("$.detail", hasItem(allOf(
                        hasEntry("field", "modelName"),
                        hasEntry("message", "TreeSHAP explanation only supports tree models: baseline_xgboost, catboost, lightgbm")
                ))));
    }
}
