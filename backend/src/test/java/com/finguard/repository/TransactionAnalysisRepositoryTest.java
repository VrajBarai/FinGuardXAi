package com.finguard.repository;

import com.finguard.entity.TransactionAnalysis;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.autoconfigure.orm.jpa.DataJpaTest;
import org.springframework.dao.DataIntegrityViolationException;
import org.springframework.data.domain.Page;
import org.springframework.data.domain.PageRequest;
import org.springframework.data.jpa.domain.Specification;
import org.springframework.test.context.ActiveProfiles;

import java.time.Instant;
import java.time.temporal.ChronoUnit;
import java.util.Optional;
import java.util.UUID;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

@DataJpaTest
@ActiveProfiles("test")
class TransactionAnalysisRepositoryTest {

    @Autowired
    private TransactionAnalysisRepository repository;

    private TransactionAnalysis createSampleAnalysis(String txId, String model, String verdict, double prob) {
        TransactionAnalysis analysis = new TransactionAnalysis();
        analysis.setTransactionId(txId);
        analysis.setModelName(model);
        analysis.setVerdict(verdict);
        analysis.setFraudProbability(prob);
        analysis.setPredictedClass("FRAUD".equalsIgnoreCase(verdict) ? 1 : 0);
        analysis.setDecisionThreshold(0.1725);
        analysis.setInferenceLatencyMs(2.5);
        analysis.setAnalysisStatus("SUCCESS");
        analysis.setFeatureSnapshot("{\"Amount\": 100.0, \"V1\": 0.5}");
        analysis.setAnalysisTimestamp(Instant.now());
        return analysis;
    }

    @Test
    @DisplayName("Persist and retrieve transaction analysis by ID")
    void testSaveAndFindById() {
        TransactionAnalysis entity = createSampleAnalysis("tx_001", "baseline_xgboost", "LEGITIMATE", 0.001);
        TransactionAnalysis saved = repository.save(entity);

        assertThat(saved.getId()).isNotNull();
        assertThat(saved.getCreatedAt()).isNotNull();

        Optional<TransactionAnalysis> found = repository.findById(saved.getId());
        assertThat(found).isPresent();
        assertThat(found.get().getTransactionId()).isEqualTo("tx_001");
        assertThat(found.get().getModelName()).isEqualTo("baseline_xgboost");
        assertThat(found.get().getVerdict()).isEqualTo("LEGITIMATE");
        assertThat(found.get().getFraudProbability()).isEqualTo(0.001);
    }

    @Test
    @DisplayName("Find by transactionId and modelName succeeds")
    void testFindByTransactionIdAndModelName() {
        TransactionAnalysis entity = createSampleAnalysis("tx_unique_001", "baseline_xgboost", "FRAUD", 0.95);
        repository.save(entity);

        Optional<TransactionAnalysis> found = repository.findByTransactionIdAndModelName("tx_unique_001", "baseline_xgboost");
        assertThat(found).isPresent();
        assertThat(found.get().getVerdict()).isEqualTo("FRAUD");

        Optional<TransactionAnalysis> missing = repository.findByTransactionIdAndModelName("tx_unique_001", "other_model");
        assertThat(missing).isEmpty();
    }

    @Test
    @DisplayName("Enforce unique constraint on (transaction_id, model_name)")
    void testUniqueConstraintViolation() {
        TransactionAnalysis entity1 = createSampleAnalysis("tx_dup_001", "baseline_xgboost", "LEGITIMATE", 0.05);
        repository.saveAndFlush(entity1);

        TransactionAnalysis entity2 = createSampleAnalysis("tx_dup_001", "baseline_xgboost", "FRAUD", 0.99);

        assertThatThrownBy(() -> repository.saveAndFlush(entity2))
                .isInstanceOf(DataIntegrityViolationException.class);
    }

    @Test
    @DisplayName("Filter specifications by verdict and modelName with pagination")
    void testSpecificationsFiltering() {
        repository.save(createSampleAnalysis("tx_filter_1", "baseline_xgboost", "FRAUD", 0.88));
        repository.save(createSampleAnalysis("tx_filter_2", "baseline_xgboost", "LEGITIMATE", 0.01));
        repository.save(createSampleAnalysis("tx_filter_3", "lightgbm", "FRAUD", 0.92));
        repository.save(createSampleAnalysis("tx_filter_4", "catboost", "LEGITIMATE", 0.02));

        // Filter: verdict=FRAUD
        Specification<TransactionAnalysis> fraudSpec = TransactionAnalysisSpecifications.withVerdict("FRAUD");
        Page<TransactionAnalysis> fraudPage = repository.findAll(fraudSpec, PageRequest.of(0, 10));
        assertThat(fraudPage.getTotalElements()).isGreaterThanOrEqualTo(2);
        assertThat(fraudPage.getContent()).allMatch(tx -> "FRAUD".equalsIgnoreCase(tx.getVerdict()));

        // Filter: verdict=FRAUD and model=baseline_xgboost
        Specification<TransactionAnalysis> combinedSpec = Specification
                .where(TransactionAnalysisSpecifications.withVerdict("FRAUD"))
                .and(TransactionAnalysisSpecifications.withModelName("baseline_xgboost"));

        Page<TransactionAnalysis> combinedPage = repository.findAll(combinedSpec, PageRequest.of(0, 10));
        assertThat(combinedPage.getTotalElements()).isEqualTo(1);
        assertThat(combinedPage.getContent().get(0).getTransactionId()).isEqualTo("tx_filter_1");
    }

    @Test
    @DisplayName("Filter specifications by date range")
    void testSpecificationsDateRange() {
        Instant now = Instant.now();
        Instant past = now.minus(2, ChronoUnit.HOURS);
        Instant future = now.plus(2, ChronoUnit.HOURS);

        TransactionAnalysis entity = createSampleAnalysis("tx_date_1", "baseline_xgboost", "LEGITIMATE", 0.01);
        entity.setCreatedAt(now);
        repository.save(entity);

        Specification<TransactionAnalysis> inRange = TransactionAnalysisSpecifications.createdBetween(past, future);
        Page<TransactionAnalysis> result = repository.findAll(inRange, PageRequest.of(0, 10));
        assertThat(result.getContent()).anyMatch(tx -> tx.getTransactionId().equals("tx_date_1"));

        Specification<TransactionAnalysis> outOfRange = TransactionAnalysisSpecifications.createdBetween(
                now.minus(10, ChronoUnit.DAYS),
                now.minus(5, ChronoUnit.DAYS)
        );
        Page<TransactionAnalysis> emptyResult = repository.findAll(outOfRange, PageRequest.of(0, 10));
        assertThat(emptyResult.getContent()).noneMatch(tx -> tx.getTransactionId().equals("tx_date_1"));
    }
}
