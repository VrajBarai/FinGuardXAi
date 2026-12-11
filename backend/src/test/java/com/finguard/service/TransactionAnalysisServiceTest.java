package com.finguard.service;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.finguard.dto.request.PredictionRequestDto;
import com.finguard.dto.request.TransactionFeaturesDto;
import com.finguard.dto.response.PaginatedResponseDto;
import com.finguard.dto.response.PredictionResponseDto;
import com.finguard.dto.response.TransactionAnalysisResponseDto;
import com.finguard.entity.TransactionAnalysis;
import com.finguard.exception.HistoryPersistenceException;
import com.finguard.exception.ResourceNotFoundException;
import com.finguard.repository.TransactionAnalysisRepository;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;
import org.mockito.ArgumentCaptor;
import org.mockito.Mock;
import org.mockito.junit.jupiter.MockitoExtension;
import org.springframework.dao.DataRetrievalFailureException;
import org.springframework.data.domain.Page;
import org.springframework.data.domain.PageImpl;
import org.springframework.data.domain.PageRequest;
import org.springframework.data.domain.Pageable;
import org.springframework.data.jpa.domain.Specification;

import java.time.Instant;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.UUID;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.*;

@ExtendWith(MockitoExtension.class)
class TransactionAnalysisServiceTest {

    @Mock
    private TransactionAnalysisRepository repository;

    private ObjectMapper objectMapper;
    private TransactionAnalysisServiceImpl service;

    @BeforeEach
    void setUp() {
        objectMapper = new ObjectMapper();
        service = new TransactionAnalysisServiceImpl(repository, objectMapper);
    }

    private PredictionRequestDto createSampleRequest(String txId, String model) {
        TransactionFeaturesDto features = new TransactionFeaturesDto();
        features.setTime(100.0);
        features.setAmount(50.0);
        PredictionRequestDto request = new PredictionRequestDto();
        request.setTransactionId(txId);
        request.setModelName(model);
        request.setThreshold(0.1725);
        request.setTransaction(features);
        return request;
    }

    private PredictionResponseDto createSampleResponse(String txId, String model, boolean isFraud, double prob) {
        PredictionResponseDto response = new PredictionResponseDto();
        response.setTransactionId(txId);
        response.setModelName(model);
        response.setIsFraud(isFraud);
        response.setFraudProbability(prob);
        response.setPredictedClass(isFraud ? 1 : 0);
        response.setThreshold(0.1725);
        response.setLatencyMs(3.2);
        return response;
    }

    @Test
    @DisplayName("recordPrediction saves new record when not existing")
    void testRecordPrediction_NewRecord_SavesSuccessfully() {
        PredictionRequestDto request = createSampleRequest("tx_new_001", "baseline_xgboost");
        PredictionResponseDto response = createSampleResponse("tx_new_001", "baseline_xgboost", false, 0.002);

        when(repository.findByTransactionIdAndModelName("tx_new_001", "baseline_xgboost"))
                .thenReturn(Optional.empty());

        UUID generatedId = UUID.randomUUID();
        when(repository.save(any(TransactionAnalysis.class))).thenAnswer(invocation -> {
            TransactionAnalysis entity = invocation.getArgument(0);
            entity.setId(generatedId);
            entity.setCreatedAt(Instant.now());
            return entity;
        });

        TransactionAnalysisResponseDto result = service.recordPrediction(request, response);

        assertThat(result.getId()).isEqualTo(generatedId);
        assertThat(result.getTransactionId()).isEqualTo("tx_new_001");
        assertThat(result.getVerdict()).isEqualTo("LEGITIMATE");
        assertThat(result.getIsFraud()).isFalse();
        assertThat(result.getInferenceLatencyMs()).isEqualTo(3.2);
    }

    @Test
    @DisplayName("recordPrediction handles duplicate retries idempotently by updating existing record")
    void testRecordPrediction_DuplicateRetry_UpdatesIdempotently() {
        PredictionRequestDto request = createSampleRequest("tx_retry_001", "baseline_xgboost");
        PredictionResponseDto response = createSampleResponse("tx_retry_001", "baseline_xgboost", true, 0.96);

        UUID existingId = UUID.randomUUID();
        TransactionAnalysis existing = new TransactionAnalysis();
        existing.setId(existingId);
        existing.setTransactionId("tx_retry_001");
        existing.setModelName("baseline_xgboost");
        existing.setVerdict("LEGITIMATE");
        existing.setFraudProbability(0.10);
        existing.setCreatedAt(Instant.now().minusSeconds(60));

        when(repository.findByTransactionIdAndModelName("tx_retry_001", "baseline_xgboost"))
                .thenReturn(Optional.of(existing));
        when(repository.save(any(TransactionAnalysis.class))).thenAnswer(i -> i.getArgument(0));

        TransactionAnalysisResponseDto result = service.recordPrediction(request, response);

        assertThat(result.getId()).isEqualTo(existingId);
        assertThat(result.getVerdict()).isEqualTo("FRAUD");
        assertThat(result.getFraudProbability()).isEqualTo(0.96);

        ArgumentCaptor<TransactionAnalysis> captor = ArgumentCaptor.forClass(TransactionAnalysis.class);
        verify(repository).save(captor.capture());
        assertThat(captor.getValue().getId()).isEqualTo(existingId);
        assertThat(captor.getValue().getVerdict()).isEqualTo("FRAUD");
    }

    @Test
    @DisplayName("recordPrediction throws HistoryPersistenceException on repository failure")
    void testRecordPrediction_DatabaseFailure_ThrowsHistoryPersistenceException() {
        PredictionRequestDto request = createSampleRequest("tx_fail_001", "baseline_xgboost");
        PredictionResponseDto response = createSampleResponse("tx_fail_001", "baseline_xgboost", false, 0.05);

        when(repository.findByTransactionIdAndModelName(any(), any()))
                .thenThrow(new DataRetrievalFailureException("PostgreSQL connection timeout"));

        assertThatThrownBy(() -> service.recordPrediction(request, response))
                .isInstanceOf(HistoryPersistenceException.class)
                .hasMessageContaining("Database error persisting transaction analysis");
    }

    @Test
    @DisplayName("getTransactions returns paginated DTO list")
    void testGetTransactions_ReturnsPaginatedDto() {
        TransactionAnalysis entity = new TransactionAnalysis();
        entity.setId(UUID.randomUUID());
        entity.setTransactionId("tx_list_1");
        entity.setModelName("baseline_xgboost");
        entity.setVerdict("FRAUD");
        entity.setFraudProbability(0.91);
        entity.setCreatedAt(Instant.now());
        entity.setFeatureSnapshot("{\"Amount\": 500.0}");

        Page<TransactionAnalysis> mockPage = new PageImpl<>(List.of(entity), PageRequest.of(0, 10), 1);
        when(repository.findAll(any(Specification.class), any(Pageable.class))).thenReturn(mockPage);

        PaginatedResponseDto<TransactionAnalysisResponseDto> result =
                service.getTransactions("FRAUD", "baseline_xgboost", null, null, PageRequest.of(0, 10));

        assertThat(result.getItems()).hasSize(1);
        assertThat(result.getItems().get(0).getTransactionId()).isEqualTo("tx_list_1");
        assertThat(result.getTotalElements()).isEqualTo(1);
        assertThat(result.getTotalPages()).isEqualTo(1);
        assertThat(result.getItems().get(0).getFeatureSnapshot()).containsEntry("Amount", 500.0);
    }

    @Test
    @DisplayName("getTransactionById returns record or throws ResourceNotFoundException")
    void testGetTransactionById() {
        UUID id = UUID.randomUUID();
        when(repository.findById(id)).thenReturn(Optional.empty());

        assertThatThrownBy(() -> service.getTransactionById(id))
                .isInstanceOf(ResourceNotFoundException.class)
                .hasMessageContaining("not found with ID");
    }

    @Test
    @DisplayName("getTransactionByTransactionId returns record or throws ResourceNotFoundException")
    void testGetTransactionByTransactionId() {
        when(repository.findFirstByTransactionIdOrderByCreatedAtDesc("missing_tx"))
                .thenReturn(Optional.empty());

        assertThatThrownBy(() -> service.getTransactionByTransactionId("missing_tx"))
                .isInstanceOf(ResourceNotFoundException.class)
                .hasMessageContaining("not found for transaction: missing_tx");
    }
}
