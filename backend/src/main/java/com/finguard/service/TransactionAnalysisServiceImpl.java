package com.finguard.service;

import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.core.type.TypeReference;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.finguard.dto.request.PredictionRequestDto;
import com.finguard.dto.response.PaginatedResponseDto;
import com.finguard.dto.response.PredictionResponseDto;
import com.finguard.dto.response.TransactionAnalysisResponseDto;
import com.finguard.entity.TransactionAnalysis;
import com.finguard.exception.HistoryPersistenceException;
import com.finguard.exception.ResourceNotFoundException;
import com.finguard.repository.TransactionAnalysisRepository;
import com.finguard.repository.TransactionAnalysisSpecifications;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.dao.DataAccessException;
import org.springframework.data.domain.Page;
import org.springframework.data.domain.Pageable;
import org.springframework.data.jpa.domain.Specification;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

import java.time.Instant;
import java.util.Collections;
import java.util.Map;
import java.util.Optional;
import java.util.UUID;

/**
 * Service implementation for managing fraud analysis persistence and audit query operations.
 *
 * <p><strong>Auditing Policy:</strong></p>
 * <ul>
 *   <li>The persisted verdict reflects algorithmic model inference, not an authoritative dispute label.</li>
 *   <li>Features stored are exclusively Kaggle PCA components (Time, V1-V28, Amount) for re-inference.</li>
 *   <li>Duplicate submissions for the same (transactionId, modelName) are safely updated (idempotent upsert).</li>
 * </ul>
 */
@Service
@Transactional(readOnly = true)
public class TransactionAnalysisServiceImpl implements TransactionAnalysisService {

    private static final Logger logger = LoggerFactory.getLogger(TransactionAnalysisServiceImpl.class);

    private final TransactionAnalysisRepository repository;
    private final ObjectMapper objectMapper;

    public TransactionAnalysisServiceImpl(
            TransactionAnalysisRepository repository,
            ObjectMapper objectMapper) {
        this.repository = repository;
        this.objectMapper = objectMapper;
    }

    @Override
    @Transactional
    public TransactionAnalysisResponseDto recordPrediction(
            PredictionRequestDto request,
            PredictionResponseDto response) {
        logger.debug("Persisting prediction outcome for transaction: {}, model: {}",
                request.getTransactionId(), request.getModelName());

        String serializedFeatures;
        try {
            serializedFeatures = objectMapper.writeValueAsString(request.getTransaction());
        } catch (JsonProcessingException e) {
            logger.error("Failed to serialize transaction features for audit snapshot: {}", e.getMessage(), e);
            throw new HistoryPersistenceException("Feature snapshot serialization error", e);
        }

        String txId = response.getTransactionId() != null ? response.getTransactionId() : request.getTransactionId();
        String model = response.getModelName() != null ? response.getModelName() : request.getModelName();
        String verdict = Boolean.TRUE.equals(response.getIsFraud()) ? "FRAUD" : "LEGITIMATE";
        Double threshold = response.getThreshold() != null ? response.getThreshold() : request.getThreshold();

        try {
            // Idempotent upsert strategy: Check if (transaction_id, model_name) exists
            Optional<TransactionAnalysis> existingOpt = repository.findByTransactionIdAndModelName(txId, model);

            TransactionAnalysis entity;
            if (existingOpt.isPresent()) {
                entity = existingOpt.get();
                logger.info("Found existing analysis record for transaction: {}, model: {}. Updating idempotently.", txId, model);
                entity.setFraudProbability(response.getFraudProbability());
                entity.setPredictedClass(response.getPredictedClass());
                entity.setVerdict(verdict);
                entity.setDecisionThreshold(threshold != null ? threshold : 0.5);
                entity.setInferenceLatencyMs(response.getLatencyMs());
                entity.setAnalysisStatus("SUCCESS");
                entity.setFeatureSnapshot(serializedFeatures);
                entity.setAnalysisTimestamp(Instant.now());
            } else {
                entity = new TransactionAnalysis();
                entity.setTransactionId(txId);
                entity.setModelName(model);
                entity.setFraudProbability(response.getFraudProbability());
                entity.setPredictedClass(response.getPredictedClass());
                entity.setVerdict(verdict);
                entity.setDecisionThreshold(threshold != null ? threshold : 0.5);
                entity.setInferenceLatencyMs(response.getLatencyMs());
                entity.setAnalysisStatus("SUCCESS");
                entity.setFeatureSnapshot(serializedFeatures);
                entity.setAnalysisTimestamp(Instant.now());
            }

            TransactionAnalysis saved = repository.save(entity);
            logger.info("Successfully recorded analysis record id: {} for transaction: {}", saved.getId(), txId);
            return mapToDto(saved);
        } catch (DataAccessException e) {
            logger.error("Database persistence failure while recording transaction: {}", txId, e);
            throw new HistoryPersistenceException("Database error persisting transaction analysis: " + e.getMessage(), e);
        } catch (Exception e) {
            logger.error("Unexpected error persisting transaction analysis: {}", txId, e);
            throw new HistoryPersistenceException("Unexpected persistence error: " + e.getMessage(), e);
        }
    }

    @Override
    public PaginatedResponseDto<TransactionAnalysisResponseDto> getTransactions(
            String verdict,
            String model,
            Instant from,
            Instant to,
            Pageable pageable) {
        logger.debug("Querying transactions history with verdict={}, model={}, from={}, to={}",
                verdict, model, from, to);

        Specification<TransactionAnalysis> spec = Specification
                .where(TransactionAnalysisSpecifications.withVerdict(verdict))
                .and(TransactionAnalysisSpecifications.withModelName(model))
                .and(TransactionAnalysisSpecifications.createdBetween(from, to));

        Page<TransactionAnalysis> page = repository.findAll(spec, pageable);

        var dtoList = page.getContent().stream()
                .map(this::mapToDto)
                .toList();

        return new PaginatedResponseDto<>(
                dtoList,
                page.getNumber(),
                page.getSize(),
                page.getTotalElements(),
                page.getTotalPages(),
                page.hasNext(),
                page.hasPrevious()
        );
    }

    @Override
    public TransactionAnalysisResponseDto getTransactionById(UUID id) {
        logger.debug("Retrieving transaction analysis by UUID: {}", id);
        return repository.findById(id)
                .map(this::mapToDto)
                .orElseThrow(() -> new ResourceNotFoundException("Transaction analysis record not found with ID: " + id));
    }

    @Override
    public TransactionAnalysisResponseDto getTransactionByTransactionId(String transactionId) {
        logger.debug("Retrieving transaction analysis by transaction ID: {}", transactionId);
        return repository.findFirstByTransactionIdOrderByCreatedAtDesc(transactionId)
                .map(this::mapToDto)
                .orElseThrow(() -> new ResourceNotFoundException("Transaction analysis record not found for transaction: " + transactionId));
    }

    private TransactionAnalysisResponseDto mapToDto(TransactionAnalysis entity) {
        TransactionAnalysisResponseDto dto = new TransactionAnalysisResponseDto();
        dto.setId(entity.getId());
        dto.setTransactionId(entity.getTransactionId());
        dto.setAnalysisTimestamp(entity.getAnalysisTimestamp());
        dto.setModelName(entity.getModelName());
        dto.setDecisionThreshold(entity.getDecisionThreshold());
        dto.setFraudProbability(entity.getFraudProbability());
        dto.setPredictedClass(entity.getPredictedClass());
        dto.setVerdict(entity.getVerdict());
        dto.setIsFraud("FRAUD".equalsIgnoreCase(entity.getVerdict()));
        dto.setInferenceLatencyMs(entity.getInferenceLatencyMs());
        dto.setAnalysisStatus(entity.getAnalysisStatus());
        dto.setCreatedAt(entity.getCreatedAt());

        if (entity.getFeatureSnapshot() != null && !entity.getFeatureSnapshot().isBlank()) {
            try {
                Map<String, Object> featureMap = objectMapper.readValue(
                        entity.getFeatureSnapshot(),
                        new TypeReference<>() {}
                );
                dto.setFeatureSnapshot(featureMap);
            } catch (JsonProcessingException e) {
                logger.warn("Could not deserialize feature snapshot for record id: {}", entity.getId(), e);
                dto.setFeatureSnapshot(Collections.emptyMap());
            }
        } else {
            dto.setFeatureSnapshot(Collections.emptyMap());
        }

        return dto;
    }
}
