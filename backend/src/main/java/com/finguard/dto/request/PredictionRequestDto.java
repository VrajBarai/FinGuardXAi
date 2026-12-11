package com.finguard.dto.request;

import com.fasterxml.jackson.annotation.JsonIgnore;
import com.fasterxml.jackson.annotation.JsonIgnoreProperties;
import com.fasterxml.jackson.annotation.JsonProperty;
import jakarta.validation.Valid;
import jakarta.validation.constraints.AssertTrue;
import jakarta.validation.constraints.DecimalMax;
import jakarta.validation.constraints.DecimalMin;
import jakarta.validation.constraints.NotNull;
import jakarta.validation.constraints.Pattern;
import jakarta.validation.constraints.Size;

/**
 * Request DTO for fraud prediction.
 */
@JsonIgnoreProperties(ignoreUnknown = false)
public class PredictionRequestDto {

    @NotNull(message = "Field 'transaction' is required")
    @Valid
    @JsonProperty("transaction")
    private TransactionFeaturesDto transaction;

    @Size(max = 128, message = "Transaction ID cannot exceed 128 characters")
    @Pattern(regexp = "^[a-zA-Z0-9_\\-\\.:]*$", message = "Transaction ID contains invalid characters")
    @JsonProperty("transaction_id")
    private String transactionId;

    @Size(max = 64, message = "Model name cannot exceed 64 characters")
    @Pattern(regexp = "^[a-zA-Z0-9_-]+$", message = "Model name contains invalid characters")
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

    public PredictionRequestDto() {
    }

    public PredictionRequestDto(TransactionFeaturesDto transaction, String transactionId, String modelName, Double threshold) {
        this.transaction = transaction;
        this.transactionId = transactionId;
        this.modelName = modelName;
        this.threshold = threshold;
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
}
