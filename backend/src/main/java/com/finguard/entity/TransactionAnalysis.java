package com.finguard.entity;

import jakarta.persistence.Column;
import jakarta.persistence.Entity;
import jakarta.persistence.GeneratedValue;
import jakarta.persistence.GenerationType;
import jakarta.persistence.Id;
import jakarta.persistence.PrePersist;
import jakarta.persistence.Table;
import jakarta.persistence.UniqueConstraint;
import java.time.Instant;
import java.util.Objects;
import java.util.UUID;

/**
 * Entity representing a persisted fraud analysis outcome for audit and history tracking.
 *
 * <p><strong>Auditing and Ground-Truth Policy:</strong></p>
 * <ul>
 *   <li>The {@code verdict} represents algorithmic model inference, <em>never</em> confirmed ground truth.</li>
 *   <li>No sensitive cardholder payment credentials (PAN, CVV, PIN, expiration) are stored.</li>
 *   <li>{@code featureSnapshot} preserves the Kaggle PCA features (Time, V1-V28, Amount) for reproducible audit.</li>
 *   <li>Idempotency is enforced across retries via the unique constraint on (transaction_id, model_name).</li>
 * </ul>
 */
@Entity
@Table(
    name = "transaction_analyses",
    uniqueConstraints = {
        @UniqueConstraint(name = "uq_tx_analysis_tx_model", columnNames = {"transaction_id", "model_name"})
    }
)
public class TransactionAnalysis {

    @Id
    @GeneratedValue(strategy = GenerationType.UUID)
    @Column(name = "id", updatable = false, nullable = false)
    private UUID id;

    @Column(name = "transaction_id", nullable = false, length = 64)
    private String transactionId;

    @Column(name = "analysis_timestamp", nullable = false)
    private Instant analysisTimestamp;

    @Column(name = "model_name", nullable = false, length = 64)
    private String modelName;

    @Column(name = "decision_threshold", nullable = false)
    private Double decisionThreshold;

    @Column(name = "fraud_probability", nullable = false)
    private Double fraudProbability;

    @Column(name = "predicted_class", nullable = false)
    private Integer predictedClass;

    @Column(name = "verdict", nullable = false, length = 20)
    private String verdict;

    @Column(name = "inference_latency_ms")
    private Double inferenceLatencyMs;

    @Column(name = "analysis_status", nullable = false, length = 20)
    private String analysisStatus;

    @Column(name = "feature_snapshot", nullable = false, columnDefinition = "TEXT")
    private String featureSnapshot;

    @Column(name = "created_at", nullable = false, updatable = false)
    private Instant createdAt;

    public TransactionAnalysis() {
    }

    public TransactionAnalysis(
            UUID id,
            String transactionId,
            Instant analysisTimestamp,
            String modelName,
            Double decisionThreshold,
            Double fraudProbability,
            Integer predictedClass,
            String verdict,
            Double inferenceLatencyMs,
            String analysisStatus,
            String featureSnapshot,
            Instant createdAt) {
        this.id = id;
        this.transactionId = transactionId;
        this.analysisTimestamp = analysisTimestamp;
        this.modelName = modelName;
        this.decisionThreshold = decisionThreshold;
        this.fraudProbability = fraudProbability;
        this.predictedClass = predictedClass;
        this.verdict = verdict;
        this.inferenceLatencyMs = inferenceLatencyMs;
        this.analysisStatus = analysisStatus;
        this.featureSnapshot = featureSnapshot;
        this.createdAt = createdAt;
    }

    @PrePersist
    protected void onCreate() {
        if (this.createdAt == null) {
            this.createdAt = Instant.now();
        }
        if (this.analysisTimestamp == null) {
            this.analysisTimestamp = this.createdAt;
        }
        if (this.analysisStatus == null) {
            this.analysisStatus = "SUCCESS";
        }
    }

    public UUID getId() {
        return id;
    }

    public void setId(UUID id) {
        this.id = id;
    }

    public String getTransactionId() {
        return transactionId;
    }

    public void setTransactionId(String transactionId) {
        this.transactionId = transactionId;
    }

    public Instant getAnalysisTimestamp() {
        return analysisTimestamp;
    }

    public void setAnalysisTimestamp(Instant analysisTimestamp) {
        this.analysisTimestamp = analysisTimestamp;
    }

    public String getModelName() {
        return modelName;
    }

    public void setModelName(String modelName) {
        this.modelName = modelName;
    }

    public Double getDecisionThreshold() {
        return decisionThreshold;
    }

    public void setDecisionThreshold(Double decisionThreshold) {
        this.decisionThreshold = decisionThreshold;
    }

    public Double getFraudProbability() {
        return fraudProbability;
    }

    public void setFraudProbability(Double fraudProbability) {
        this.fraudProbability = fraudProbability;
    }

    public Integer getPredictedClass() {
        return predictedClass;
    }

    public void setPredictedClass(Integer predictedClass) {
        this.predictedClass = predictedClass;
    }

    public String getVerdict() {
        return verdict;
    }

    public void setVerdict(String verdict) {
        this.verdict = verdict;
    }

    public Double getInferenceLatencyMs() {
        return inferenceLatencyMs;
    }

    public void setInferenceLatencyMs(Double inferenceLatencyMs) {
        this.inferenceLatencyMs = inferenceLatencyMs;
    }

    public String getAnalysisStatus() {
        return analysisStatus;
    }

    public void setAnalysisStatus(String analysisStatus) {
        this.analysisStatus = analysisStatus;
    }

    public String getFeatureSnapshot() {
        return featureSnapshot;
    }

    public void setFeatureSnapshot(String featureSnapshot) {
        this.featureSnapshot = featureSnapshot;
    }

    public Instant getCreatedAt() {
        return createdAt;
    }

    public void setCreatedAt(Instant createdAt) {
        this.createdAt = createdAt;
    }

    @Override
    public boolean equals(Object o) {
        if (this == o) return true;
        if (o == null || getClass() != o.getClass()) return false;
        TransactionAnalysis that = (TransactionAnalysis) o;
        return Objects.equals(id, that.id) ||
                (Objects.equals(transactionId, that.transactionId) && Objects.equals(modelName, that.modelName));
    }

    @Override
    public int hashCode() {
        return Objects.hash(transactionId, modelName);
    }
}
