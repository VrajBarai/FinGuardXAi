package com.finguard.dto.response;

import com.fasterxml.jackson.annotation.JsonFormat;
import com.fasterxml.jackson.annotation.JsonProperty;
import java.time.Instant;
import java.util.Map;
import java.util.UUID;

/**
 * Detailed DTO representing a historical transaction fraud analysis.
 *
 * <p><strong>Auditing Clarification:</strong></p>
 * The {@code verdict} reflects algorithmic model inference at the specified {@code decision_threshold},
 * NOT an authoritative ground-truth payment dispute label.
 */
public class TransactionAnalysisResponseDto {

    @JsonProperty("id")
    private UUID id;

    @JsonProperty("transaction_id")
    private String transactionId;

    @JsonFormat(shape = JsonFormat.Shape.STRING)
    @JsonProperty("analysis_timestamp")
    private Instant analysisTimestamp;

    @JsonProperty("model_name")
    private String modelName;

    @JsonProperty("decision_threshold")
    private Double decisionThreshold;

    @JsonProperty("fraud_probability")
    private Double fraudProbability;

    @JsonProperty("predicted_class")
    private Integer predictedClass;

    @JsonProperty("verdict")
    private String verdict;

    @JsonProperty("is_fraud")
    private Boolean isFraud;

    @JsonProperty("inference_latency_ms")
    private Double inferenceLatencyMs;

    @JsonProperty("analysis_status")
    private String analysisStatus;

    @JsonProperty("feature_snapshot")
    private Map<String, Object> featureSnapshot;

    @JsonFormat(shape = JsonFormat.Shape.STRING)
    @JsonProperty("created_at")
    private Instant createdAt;

    public TransactionAnalysisResponseDto() {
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

    public Boolean getIsFraud() {
        return isFraud;
    }

    public void setIsFraud(Boolean isFraud) {
        this.isFraud = isFraud;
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

    public Map<String, Object> getFeatureSnapshot() {
        return featureSnapshot;
    }

    public void setFeatureSnapshot(Map<String, Object> featureSnapshot) {
        this.featureSnapshot = featureSnapshot;
    }

    public Instant getCreatedAt() {
        return createdAt;
    }

    public void setCreatedAt(Instant createdAt) {
        this.createdAt = createdAt;
    }
}
