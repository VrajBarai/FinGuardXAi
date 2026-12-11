package com.finguard.service;

import com.finguard.dto.request.PredictionRequestDto;
import com.finguard.dto.response.PaginatedResponseDto;
import com.finguard.dto.response.PredictionResponseDto;
import com.finguard.dto.response.TransactionAnalysisResponseDto;
import org.springframework.data.domain.Pageable;

import java.time.Instant;
import java.util.UUID;

/**
 * Service managing transactional persistence, idempotency, and retrieval of fraud analyses.
 */
public interface TransactionAnalysisService {

    /**
     * Persist completed ML prediction outcome with idempotency across retries.
     *
     * @param request  Original prediction request containing transaction ID, model, threshold, features
     * @param response Completed prediction response from ML inference service
     * @return Saved transaction analysis audit DTO
     */
    TransactionAnalysisResponseDto recordPrediction(PredictionRequestDto request, PredictionResponseDto response);

    /**
     * Retrieve paginated history of transaction analyses with optional filters.
     *
     * @param verdict  Filter by verdict ("FRAUD" or "LEGITIMATE")
     * @param model    Filter by model name (e.g. "baseline_xgboost")
     * @param from     Filter records starting from timestamp (inclusive)
     * @param to       Filter records up to timestamp (inclusive)
     * @param pageable Pagination and sorting specifications
     * @return Paginated analysis container
     */
    PaginatedResponseDto<TransactionAnalysisResponseDto> getTransactions(
            String verdict,
            String model,
            Instant from,
            Instant to,
            Pageable pageable);

    /**
     * Retrieve a specific analysis record by its primary UUID.
     *
     * @param id Primary database UUID
     * @return Found transaction analysis DTO
     */
    TransactionAnalysisResponseDto getTransactionById(UUID id);

    /**
     * Retrieve the most recent analysis for a specific transaction identifier.
     *
     * @param transactionId Client or source transaction ID
     * @return Found transaction analysis DTO
     */
    TransactionAnalysisResponseDto getTransactionByTransactionId(String transactionId);
}
