package com.finguard.dto.response;

import com.fasterxml.jackson.annotation.JsonProperty;

/**
 * Feature attribution contribution entry.
 */
public class FeatureContributionDto {

    @JsonProperty("feature")
    private String feature;

    @JsonProperty("contribution")
    private Double contribution;

    @JsonProperty("value")
    private Double value;

    public FeatureContributionDto() {
    }

    public FeatureContributionDto(String feature, Double contribution, Double value) {
        this.feature = feature;
        this.contribution = contribution;
        this.value = value;
    }

    public String getFeature() { return feature; }
    public void setFeature(String feature) { this.feature = feature; }

    public Double getContribution() { return contribution; }
    public void setContribution(Double contribution) { this.contribution = contribution; }

    public Double getValue() { return value; }
    public void setValue(Double value) { this.value = value; }
}
