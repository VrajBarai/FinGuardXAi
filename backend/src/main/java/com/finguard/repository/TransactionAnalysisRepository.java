package com.finguard.repository;

import com.finguard.entity.TransactionAnalysis;
import org.springframework.data.jpa.repository.JpaRepository;
import org.springframework.data.jpa.repository.JpaSpecificationExecutor;
import org.springframework.stereotype.Repository;

import java.util.Optional;
import java.util.UUID;

/**
 * Spring Data JPA repository for persisting and querying transaction fraud analyses.
 */
@Repository
public interface TransactionAnalysisRepository
        extends JpaRepository<TransactionAnalysis, UUID>, JpaSpecificationExecutor<TransactionAnalysis> {

    /**
     * Find by transaction ID and model name for idempotency and duplicate prevention.
     */
    Optional<TransactionAnalysis> findByTransactionIdAndModelName(String transactionId, String modelName);

    /**
     * Find the most recent analysis for a given transaction ID.
     */
    Optional<TransactionAnalysis> findFirstByTransactionIdOrderByCreatedAtDesc(String transactionId);
}
