package com.finguard.dto.response;

import com.fasterxml.jackson.annotation.JsonProperty;
import java.util.List;

/**
 * Response DTO holding LIME local surrogate rules and fit diagnostics.
 */
public class LimeExplanationResponseDto {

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

    @JsonProperty("intercept")
    private Double intercept;

    @JsonProperty("surrogate_score_r2")
    private Double surrogateScoreR2;

    @JsonProperty("top_supporting_features")
    private List<LimeRuleWeightDto> topSupportingFeatures;

    @JsonProperty("top_opposing_features")
    private List<LimeRuleWeightDto> topOpposingFeatures;

    @JsonProperty("all_weights")
    private List<LimeRuleWeightDto> allWeights;

    @JsonProperty("prediction_latency_ms")
    private Double predictionLatencyMs;

    @JsonProperty("explanation_latency_ms")
    private Double explanationLatencyMs;

    @JsonProperty("total_latency_ms")
    private Double totalLatencyMs;

    @JsonProperty("latency_warning")
    private String latencyWarning;

    @JsonProperty("caveats")
    private List<String> caveats;

    public LimeExplanationResponseDto() {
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

    public Double getIntercept() { return intercept; }
    public void setIntercept(Double intercept) { this.intercept = intercept; }

    public Double getSurrogateScoreR2() { return surrogateScoreR2; }
    public void setSurrogateScoreR2(Double surrogateScoreR2) { this.surrogateScoreR2 = surrogateScoreR2; }

    public List<LimeRuleWeightDto> getTopSupportingFeatures() { return topSupportingFeatures; }
    public void setTopSupportingFeatures(List<LimeRuleWeightDto> topSupportingFeatures) { this.topSupportingFeatures = topSupportingFeatures; }

    public List<LimeRuleWeightDto> getTopOpposingFeatures() { return topOpposingFeatures; }
    public void setTopOpposingFeatures(List<LimeRuleWeightDto> topOpposingFeatures) { this.topOpposingFeatures = topOpposingFeatures; }

    public List<LimeRuleWeightDto> getAllWeights() { return allWeights; }
    public void setAllWeights(List<LimeRuleWeightDto> allWeights) { this.allWeights = allWeights; }

    public Double getPredictionLatencyMs() { return predictionLatencyMs; }
    public void setPredictionLatencyMs(Double predictionLatencyMs) { this.predictionLatencyMs = predictionLatencyMs; }

    public Double getExplanationLatencyMs() { return explanationLatencyMs; }
    public void setExplanationLatencyMs(Double explanationLatencyMs) { this.explanationLatencyMs = explanationLatencyMs; }

    public Double getTotalLatencyMs() { return totalLatencyMs; }
    public void setTotalLatencyMs(Double totalLatencyMs) { this.totalLatencyMs = totalLatencyMs; }

    public String getLatencyWarning() { return latencyWarning; }
    public void setLatencyWarning(String latencyWarning) { this.latencyWarning = latencyWarning; }

    public List<String> getCaveats() { return caveats; }
    public void setCaveats(List<String> caveats) { this.caveats = caveats; }
}
