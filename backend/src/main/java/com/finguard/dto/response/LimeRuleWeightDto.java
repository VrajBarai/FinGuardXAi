package com.finguard.dto.response;

import com.fasterxml.jackson.annotation.JsonProperty;

/**
 * LIME surrogate rule weight entry.
 */
public class LimeRuleWeightDto {

    @JsonProperty("rule")
    private String rule;

    @JsonProperty("weight")
    private Double weight;

    public LimeRuleWeightDto() {
    }

    public LimeRuleWeightDto(String rule, Double weight) {
        this.rule = rule;
        this.weight = weight;
    }

    public String getRule() { return rule; }
    public void setRule(String rule) { this.rule = rule; }

    public Double getWeight() { return weight; }
    public void setWeight(Double weight) { this.weight = weight; }
}
