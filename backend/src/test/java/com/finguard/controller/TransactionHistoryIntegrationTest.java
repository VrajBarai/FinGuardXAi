package com.finguard.controller;

import com.finguard.client.MlServiceClient;
import com.finguard.entity.TransactionAnalysis;
import com.finguard.repository.TransactionAnalysisRepository;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.autoconfigure.web.servlet.AutoConfigureMockMvc;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.boot.test.mock.mockito.MockBean;
import org.springframework.http.MediaType;
import org.springframework.test.context.ActiveProfiles;
import org.springframework.test.web.servlet.MockMvc;

import java.time.Instant;

import static org.hamcrest.Matchers.*;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.*;

/**
 * End-to-end integration test verifying that GET /api/transactions correctly serializes
 * saved analyses from the database, specifically ensuring java.time.Instant fields
 * (analysis_timestamp, created_at) serialize as valid ISO-8601 JSON timestamps without
 * throwing InvalidDefinitionException.
 */
@SpringBootTest
@AutoConfigureMockMvc
@ActiveProfiles("test")
@org.springframework.security.test.context.support.WithMockUser(roles = "AUDITOR")
class TransactionHistoryIntegrationTest {

    @Autowired
    private MockMvc mockMvc;

    @Autowired
    private TransactionAnalysisRepository repository;

    @MockBean
    private MlServiceClient mlServiceClient;

    @BeforeEach
    void cleanUp() {
        repository.deleteAll();
    }

    @Test
    @DisplayName("GET /api/transactions with saved analysis returns 200 OK and valid ISO-8601 analysis_timestamp")
    void testGetTransactions_WithSavedAnalysis_ReturnsIso8601Timestamp() throws Exception {
        // Given: a transaction analysis saved in database
        TransactionAnalysis savedEntity = new TransactionAnalysis();
        savedEntity.setTransactionId("tx_fraud_202");
        savedEntity.setModelName("baseline_xgboost");
        savedEntity.setDecisionThreshold(0.1725);
        savedEntity.setFraudProbability(0.9421);
        savedEntity.setPredictedClass(1);
        savedEntity.setVerdict("FRAUD");
        savedEntity.setInferenceLatencyMs(3.5);
        savedEntity.setAnalysisStatus("SUCCESS");
        savedEntity.setFeatureSnapshot("{\"Time\": 500.0, \"Amount\": 125.5}");
        savedEntity.setAnalysisTimestamp(Instant.parse("2026-10-11T12:00:00Z"));
        savedEntity.setCreatedAt(Instant.parse("2026-10-11T12:00:00Z"));

        repository.saveAndFlush(savedEntity);

        // When & Then: GET /api/transactions returns 200 with valid ISO-8601 timestamp string
        mockMvc.perform(get("/api/transactions")
                        .accept(MediaType.APPLICATION_JSON))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.page", is(0)))
                .andExpect(jsonPath("$.total_elements", is(1)))
                .andExpect(jsonPath("$.items", hasSize(1)))
                .andExpect(jsonPath("$.items[0].transaction_id", is("tx_fraud_202")))
                .andExpect(jsonPath("$.items[0].verdict", is("FRAUD")))
                .andExpect(jsonPath("$.items[0].is_fraud", is(true)))
                .andExpect(jsonPath("$.items[0].fraud_probability", closeTo(0.9421, 0.0001)))
                .andExpect(jsonPath("$.items[0].analysis_timestamp", is("2026-10-11T12:00:00Z")))
                .andExpect(jsonPath("$.items[0].created_at", is("2026-10-11T12:00:00Z")))
                .andExpect(jsonPath("$.items[0].feature_snapshot.Amount", is(125.5)));
    }

    @Test
    @DisplayName("GET /api/transactions/{id} with saved analysis returns 200 OK and valid ISO-8601 timestamp")
    void testGetTransactionById_WithSavedAnalysis_ReturnsIso8601Timestamp() throws Exception {
        TransactionAnalysis savedEntity = new TransactionAnalysis();
        savedEntity.setTransactionId("tx_legit_101");
        savedEntity.setModelName("baseline_xgboost");
        savedEntity.setDecisionThreshold(0.1725);
        savedEntity.setFraudProbability(0.0001);
        savedEntity.setPredictedClass(0);
        savedEntity.setVerdict("LEGITIMATE");
        savedEntity.setInferenceLatencyMs(2.1);
        savedEntity.setAnalysisStatus("SUCCESS");
        savedEntity.setFeatureSnapshot("{\"Time\": 100.0, \"Amount\": 45.0}");
        savedEntity.setAnalysisTimestamp(Instant.parse("2026-10-11T14:30:00Z"));
        savedEntity.setCreatedAt(Instant.parse("2026-10-11T14:30:00Z"));

        TransactionAnalysis persisted = repository.saveAndFlush(savedEntity);

        mockMvc.perform(get("/api/transactions/" + persisted.getId())
                        .accept(MediaType.APPLICATION_JSON))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.id", is(persisted.getId().toString())))
                .andExpect(jsonPath("$.transaction_id", is("tx_legit_101")))
                .andExpect(jsonPath("$.verdict", is("LEGITIMATE")))
                .andExpect(jsonPath("$.analysis_timestamp", is("2026-10-11T14:30:00Z")))
                .andExpect(jsonPath("$.created_at", is("2026-10-11T14:30:00Z")));
    }
}
