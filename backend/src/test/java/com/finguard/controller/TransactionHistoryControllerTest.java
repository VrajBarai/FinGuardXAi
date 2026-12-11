package com.finguard.controller;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.finguard.dto.response.PaginatedResponseDto;
import com.finguard.dto.response.TransactionAnalysisResponseDto;
import com.finguard.exception.GlobalExceptionHandler;
import com.finguard.exception.ResourceNotFoundException;
import com.finguard.service.TransactionAnalysisService;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.autoconfigure.web.servlet.WebMvcTest;
import org.springframework.boot.test.mock.mockito.MockBean;
import org.springframework.context.annotation.Import;
import org.springframework.data.domain.Pageable;
import org.springframework.http.MediaType;
import org.springframework.test.web.servlet.MockMvc;

import java.time.Instant;
import java.util.List;
import java.util.Map;
import java.util.UUID;

import static org.hamcrest.Matchers.*;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.eq;
import static org.mockito.Mockito.when;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.*;

import org.springframework.security.test.context.support.WithMockUser;
import com.finguard.security.SecurityConfig;

@WebMvcTest(TransactionHistoryController.class)
@Import({SecurityConfig.class, GlobalExceptionHandler.class})
@org.springframework.test.context.ActiveProfiles("test")
@WithMockUser(roles = "AUDITOR")
class TransactionHistoryControllerTest {

    @Autowired
    private MockMvc mockMvc;

    @Autowired
    private ObjectMapper objectMapper;

    @MockBean
    private TransactionAnalysisService transactionAnalysisService;

    private TransactionAnalysisResponseDto createSampleDto(UUID id, String txId, String verdict, double prob) {
        TransactionAnalysisResponseDto dto = new TransactionAnalysisResponseDto();
        dto.setId(id);
        dto.setTransactionId(txId);
        dto.setModelName("baseline_xgboost");
        dto.setVerdict(verdict);
        dto.setIsFraud("FRAUD".equalsIgnoreCase(verdict));
        dto.setFraudProbability(prob);
        dto.setPredictedClass("FRAUD".equalsIgnoreCase(verdict) ? 1 : 0);
        dto.setDecisionThreshold(0.1725);
        dto.setInferenceLatencyMs(2.8);
        dto.setAnalysisStatus("SUCCESS");
        dto.setAnalysisTimestamp(Instant.parse("2026-10-11T10:15:30.120Z"));
        dto.setCreatedAt(Instant.parse("2026-10-11T10:15:30.120Z"));
        dto.setFeatureSnapshot(Map.of("Time", 100.0, "Amount", 75.0));
        return dto;
    }

    @Test
    @DisplayName("GET /api/transactions returns 200 OK with paginated list and valid ISO-8601 analysis_timestamp")
    void testGetTransactions_ReturnsPaginatedList() throws Exception {
        UUID id = UUID.randomUUID();
        TransactionAnalysisResponseDto dto = createSampleDto(id, "tx_hist_001", "FRAUD", 0.98);

        PaginatedResponseDto<TransactionAnalysisResponseDto> pageDto = new PaginatedResponseDto<>(
                List.of(dto),
                0,
                10,
                1L,
                1,
                false,
                false
        );

        when(transactionAnalysisService.getTransactions(any(), any(), any(), any(), any(Pageable.class)))
                .thenReturn(pageDto);

        mockMvc.perform(get("/api/transactions")
                        .param("page", "0")
                        .param("size", "10")
                        .accept(MediaType.APPLICATION_JSON))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.page", is(0)))
                .andExpect(jsonPath("$.size", is(10)))
                .andExpect(jsonPath("$.total_elements", is(1)))
                .andExpect(jsonPath("$.items", hasSize(1)))
                .andExpect(jsonPath("$.items[0].transaction_id", is("tx_hist_001")))
                .andExpect(jsonPath("$.items[0].verdict", is("FRAUD")))
                .andExpect(jsonPath("$.items[0].is_fraud", is(true)))
                .andExpect(jsonPath("$.items[0].analysis_timestamp", is("2026-10-11T10:15:30.120Z")))
                .andExpect(jsonPath("$.items[0].created_at", is("2026-10-11T10:15:30.120Z")))
                .andExpect(jsonPath("$.items[0].feature_snapshot.Amount", is(75.0)));
    }

    @Test
    @DisplayName("GET /api/transactions with invalid sort field returns 400 Bad Request")
    void testGetTransactions_InvalidSortField_Returns400() throws Exception {
        mockMvc.perform(get("/api/transactions")
                        .param("sortBy", "malicious_column"))
                .andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.error", is("Bad Request")))
                .andExpect(jsonPath("$.detail", containsString("Invalid sort field")));
    }

    @Test
    @DisplayName("GET /api/transactions/{id} with valid UUID returns 200 OK")
    void testGetTransactionById_ValidUuid_Returns200() throws Exception {
        UUID id = UUID.randomUUID();
        TransactionAnalysisResponseDto dto = createSampleDto(id, "tx_detail_001", "LEGITIMATE", 0.003);

        when(transactionAnalysisService.getTransactionById(id)).thenReturn(dto);

        mockMvc.perform(get("/api/transactions/" + id))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.id", is(id.toString())))
                .andExpect(jsonPath("$.transaction_id", is("tx_detail_001")))
                .andExpect(jsonPath("$.verdict", is("LEGITIMATE")))
                .andExpect(jsonPath("$.analysis_timestamp", is("2026-10-11T10:15:30.120Z")))
                .andExpect(jsonPath("$.created_at", is("2026-10-11T10:15:30.120Z")));
    }

    @Test
    @DisplayName("GET /api/transactions/{id} with transaction string identifier delegates and returns 200 OK")
    void testGetTransactionById_TransactionStringId_Returns200() throws Exception {
        UUID id = UUID.randomUUID();
        TransactionAnalysisResponseDto dto = createSampleDto(id, "tx_custom_999", "FRAUD", 0.94);

        when(transactionAnalysisService.getTransactionByTransactionId("tx_custom_999")).thenReturn(dto);

        mockMvc.perform(get("/api/transactions/tx_custom_999"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.transaction_id", is("tx_custom_999")))
                .andExpect(jsonPath("$.verdict", is("FRAUD")));
    }

    @Test
    @DisplayName("GET /api/transactions/{id} not found returns 404 Not Found")
    void testGetTransactionById_NotFound_Returns404() throws Exception {
        UUID missingId = UUID.randomUUID();
        when(transactionAnalysisService.getTransactionById(missingId))
                .thenThrow(new ResourceNotFoundException("Transaction analysis record not found with ID: " + missingId));

        mockMvc.perform(get("/api/transactions/" + missingId))
                .andExpect(status().isNotFound())
                .andExpect(jsonPath("$.error", is("Not Found")))
                .andExpect(jsonPath("$.detail", containsString("not found with ID")));
    }

    @Test
    @DisplayName("GET /api/transactions with inverted date range returns 400 Bad Request")
    void testGetTransactions_InvertedDateRange_Returns400() throws Exception {
        mockMvc.perform(get("/api/transactions")
                        .param("from", "2026-10-12T00:00:00Z")
                        .param("to", "2026-10-10T00:00:00Z"))
                .andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.error", is("Bad Request")))
                .andExpect(jsonPath("$.detail", containsString("must be before or equal to")));
    }

    @Test
    @DisplayName("GET /api/transactions with invalid verdict filter returns 400 Bad Request")
    void testGetTransactions_InvalidVerdict_Returns400() throws Exception {
        mockMvc.perform(get("/api/transactions")
                        .param("verdict", "UNRECOGNIZED_STATUS"))
                .andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.error", is("Bad Request")))
                .andExpect(jsonPath("$.detail", containsString("Invalid verdict filter")));
    }

    @Test
    @DisplayName("GET /api/transactions with invalid model filter returns 400 Bad Request")
    void testGetTransactions_InvalidModel_Returns400() throws Exception {
        mockMvc.perform(get("/api/transactions")
                        .param("model", "unsupported_model"))
                .andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.error", is("Bad Request")))
                .andExpect(jsonPath("$.detail", containsString("Invalid model filter")));
    }

    @Test
    @DisplayName("GET /api/transactions with invalid sortDir returns 400 Bad Request")
    void testGetTransactions_InvalidSortDir_Returns400() throws Exception {
        mockMvc.perform(get("/api/transactions")
                        .param("sortDir", "sideways"))
                .andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.error", is("Bad Request")))
                .andExpect(jsonPath("$.detail", containsString("Invalid sort direction")));
    }

    @Test
    @DisplayName("GET /api/transactions/{id} with malicious identifier returns 400 Bad Request")
    void testGetTransactionById_InvalidIdentifier_Returns400() throws Exception {
        mockMvc.perform(get("/api/transactions/tx_invalid_chars!@#"))
                .andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.error", is("Bad Request")))
                .andExpect(jsonPath("$.detail", containsString("Invalid transaction identifier format")));
    }
}
