package com.finguard.dto.response;

import com.fasterxml.jackson.annotation.JsonProperty;

/**
 * Response DTO returning fraud prediction outcome and latency.
 */
public class PredictionResponseDto {

    @JsonProperty("transaction_id")
    private String transactionId;

    @JsonProperty("model_name")
    private String modelName;

    @JsonProperty("fraud_probability")
    private Double fraudProbability;

    @JsonProperty("predicted_class")
    private Integer predictedClass;

    @JsonProperty("threshold")
    private Double threshold;

    @JsonProperty("is_fraud")
    private Boolean isFraud;

    @JsonProperty("latency_ms")
    private Double latencyMs;

    public PredictionResponseDto() {
    }

    public String getTransactionId() { return transactionId; }
    public void setTransactionId(String transactionId) { this.transactionId = transactionId; }

    public String getModelName() { return modelName; }
    public void setModelName(String modelName) { this.modelName = modelName; }

    public Double getFraudProbability() { return fraudProbability; }
    public void setFraudProbability(Double fraudProbability) { this.fraudProbability = fraudProbability; }

    public Integer getPredictedClass() { return predictedClass; }
    public void setPredictedClass(Integer predictedClass) { this.predictedClass = predictedClass; }

    public Double getThreshold() { return threshold; }
    public void setThreshold(Double threshold) { this.threshold = threshold; }

    public Boolean getIsFraud() { return isFraud; }
    public void setIsFraud(Boolean isFraud) { this.isFraud = isFraud; }

    public Double getLatencyMs() { return latencyMs; }
    public void setLatencyMs(Double latencyMs) { this.latencyMs = latencyMs; }
}
