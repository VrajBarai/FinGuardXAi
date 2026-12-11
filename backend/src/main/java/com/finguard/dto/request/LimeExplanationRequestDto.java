package com.finguard.dto.request;

import com.fasterxml.jackson.annotation.JsonIgnore;
import com.fasterxml.jackson.annotation.JsonIgnoreProperties;
import com.fasterxml.jackson.annotation.JsonProperty;
import jakarta.validation.Valid;
import jakarta.validation.constraints.AssertTrue;
import jakarta.validation.constraints.DecimalMax;
import jakarta.validation.constraints.DecimalMin;
import jakarta.validation.constraints.Max;
import jakarta.validation.constraints.Min;
import jakarta.validation.constraints.NotNull;
import jakarta.validation.constraints.Pattern;
import jakarta.validation.constraints.Size;

/**
 * Request DTO for local LIME surrogate explanation.
 */
@JsonIgnoreProperties(ignoreUnknown = false)
public class LimeExplanationRequestDto {

    @NotNull(message = "Field 'transaction' is required")
    @Valid
    @JsonProperty("transaction")
    private TransactionFeaturesDto transaction;

    @Size(max = 128, message = "Transaction ID cannot exceed 128 characters")
    @Pattern(regexp = "^[a-zA-Z0-9_\\-\\.:]*$", message = "Transaction ID contains invalid characters")
    @JsonProperty("transaction_id")
    private String transactionId;

    @Pattern(regexp = "^(baseline_xgboost|catboost|lightgbm|mlp)$", message = "Model name must be one of: baseline_xgboost, catboost, lightgbm, mlp")
    @JsonProperty("model_name")
    private String modelName = "baseline_xgboost";

    @DecimalMin(value = "0.0", message = "Threshold must be between 0.0 and 1.0")
    @DecimalMax(value = "1.0", message = "Threshold must be between 0.0 and 1.0")
    @JsonProperty("threshold")
    private Double threshold;

    @JsonIgnore
    @AssertTrue(message = "Threshold must be a finite numeric value between 0.0 and 1.0")
    public boolean isThresholdFinite() {
        return threshold == null || (Double.isFinite(threshold) && threshold >= 0.0 && threshold <= 1.0);
    }

    @Min(value = 1, message = "num_features must be at least 1")
    @Max(value = 28, message = "num_features cannot exceed 28")
    @JsonProperty("num_features")
    private Integer numFeatures = 8;

    @Min(value = 50, message = "num_samples must be at least 50")
    @Max(value = 2000, message = "num_samples cannot exceed 2000")
    @JsonProperty("num_samples")
    private Integer numSamples = 500;

    public LimeExplanationRequestDto() {
    }

    public LimeExplanationRequestDto(TransactionFeaturesDto transaction, String transactionId, String modelName, Double threshold, Integer numFeatures, Integer numSamples) {
        this.transaction = transaction;
        this.transactionId = transactionId;
        this.modelName = modelName;
        this.threshold = threshold;
        this.numFeatures = numFeatures != null ? numFeatures : 8;
        this.numSamples = numSamples != null ? numSamples : 500;
    }

    public TransactionFeaturesDto getTransaction() {
        return transaction;
    }

    public void setTransaction(TransactionFeaturesDto transaction) {
        this.transaction = transaction;
    }

    public String getTransactionId() {
        return transactionId;
    }

    public void setTransactionId(String transactionId) {
        this.transactionId = transactionId;
    }

    public String getModelName() {
        return modelName;
    }

    public void setModelName(String modelName) {
        this.modelName = modelName;
    }

    public Double getThreshold() {
        return threshold;
    }

    public void setThreshold(Double threshold) {
        this.threshold = threshold;
    }

    public Integer getNumFeatures() {
        return numFeatures;
    }

    public void setNumFeatures(Integer numFeatures) {
        this.numFeatures = numFeatures;
    }

    public Integer getNumSamples() {
        return numSamples;
    }

    public void setNumSamples(Integer numSamples) {
        this.numSamples = numSamples;
    }
}
