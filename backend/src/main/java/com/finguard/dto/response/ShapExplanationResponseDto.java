package com.finguard.dto.response;

import com.fasterxml.jackson.annotation.JsonProperty;
import java.util.List;
import java.util.Map;

/**
 * Response DTO holding TreeSHAP local explanations and additive margin consistency verification.
 */
public class ShapExplanationResponseDto {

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

    @JsonProperty("explanation_method")
    private String explanationMethod;

    @JsonProperty("output_space")
    private String outputSpace;

    @JsonProperty("base_value")
    private Double baseValue;

    @JsonProperty("raw_model_output")
    private Double rawModelOutput;

    @JsonProperty("additive_sum")
    private Double additiveSum;

    @JsonProperty("additive_difference")
    private Double additiveDifference;

    @JsonProperty("is_additively_consistent")
    private Boolean isAdditivelyConsistent;

    @JsonProperty("top_positive_contributions")
    private List<FeatureContributionDto> topPositiveContributions;

    @JsonProperty("top_negative_contributions")
    private List<FeatureContributionDto> topNegativeContributions;

    @JsonProperty("all_contributions")
    private Map<String, Double> allContributions;

    @JsonProperty("feature_values")
    private Map<String, Double> featureValues;

    @JsonProperty("prediction_latency_ms")
    private Double predictionLatencyMs;

    @JsonProperty("explanation_latency_ms")
    private Double explanationLatencyMs;

    @JsonProperty("total_latency_ms")
    private Double totalLatencyMs;

    @JsonProperty("caveats")
    private List<String> caveats;

    public ShapExplanationResponseDto() {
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

    public String getExplanationMethod() { return explanationMethod; }
    public void setExplanationMethod(String explanationMethod) { this.explanationMethod = explanationMethod; }

    public String getOutputSpace() { return outputSpace; }
    public void setOutputSpace(String outputSpace) { this.outputSpace = outputSpace; }

    public Double getBaseValue() { return baseValue; }
    public void setBaseValue(Double baseValue) { this.baseValue = baseValue; }

    public Double getRawModelOutput() { return rawModelOutput; }
    public void setRawModelOutput(Double rawModelOutput) { this.rawModelOutput = rawModelOutput; }

    public Double getAdditiveSum() { return additiveSum; }
    public void setAdditiveSum(Double additiveSum) { this.additiveSum = additiveSum; }

    public Double getAdditiveDifference() { return additiveDifference; }
    public void setAdditiveDifference(Double additiveDifference) { this.additiveDifference = additiveDifference; }

    public Boolean getIsAdditivelyConsistent() { return isAdditivelyConsistent; }
    public void setIsAdditivelyConsistent(Boolean isAdditivelyConsistent) { this.isAdditivelyConsistent = isAdditivelyConsistent; }

    public List<FeatureContributionDto> getTopPositiveContributions() { return topPositiveContributions; }
    public void setTopPositiveContributions(List<FeatureContributionDto> topPositiveContributions) { this.topPositiveContributions = topPositiveContributions; }

    public List<FeatureContributionDto> getTopNegativeContributions() { return topNegativeContributions; }
    public void setTopNegativeContributions(List<FeatureContributionDto> topNegativeContributions) { this.topNegativeContributions = topNegativeContributions; }

    public Map<String, Double> getAllContributions() { return allContributions; }
    public void setAllContributions(Map<String, Double> allContributions) { this.allContributions = allContributions; }

    public Map<String, Double> getFeatureValues() { return featureValues; }
    public void setFeatureValues(Map<String, Double> featureValues) { this.featureValues = featureValues; }

    public Double getPredictionLatencyMs() { return predictionLatencyMs; }
    public void setPredictionLatencyMs(Double predictionLatencyMs) { this.predictionLatencyMs = predictionLatencyMs; }

    public Double getExplanationLatencyMs() { return explanationLatencyMs; }
    public void setExplanationLatencyMs(Double explanationLatencyMs) { this.explanationLatencyMs = explanationLatencyMs; }

    public Double getTotalLatencyMs() { return totalLatencyMs; }
    public void setTotalLatencyMs(Double totalLatencyMs) { this.totalLatencyMs = totalLatencyMs; }

    public List<String> getCaveats() { return caveats; }
    public void setCaveats(List<String> caveats) { this.caveats = caveats; }
}
