package com.finguard.dto.response;

import com.fasterxml.jackson.annotation.JsonProperty;
import java.util.List;
import java.util.Map;

/**
 * Model metadata and capability specification.
 */
public class ModelInfoDto {

    private String id;
    private String name;

    @JsonProperty("is_default")
    private Boolean isDefault;

    private String architecture;

    @JsonProperty("default_threshold")
    private Double defaultThreshold;

    @JsonProperty("optimal_threshold")
    private Double optimalThreshold;

    @JsonProperty("supported_explainers")
    private List<String> supportedExplainers;

    @JsonProperty("feature_count")
    private Integer featureCount;

    @JsonProperty("metrics_summary")
    private Map<String, Object> metricsSummary;

    public ModelInfoDto() {
    }

    public String getId() { return id; }
    public void setId(String id) { this.id = id; }

    public String getName() { return name; }
    public void setName(String name) { this.name = name; }

    public Boolean getIsDefault() { return isDefault; }
    public void setIsDefault(Boolean isDefault) { this.isDefault = isDefault; }

    public String getArchitecture() { return architecture; }
    public void setArchitecture(String architecture) { this.architecture = architecture; }

    public Double getDefaultThreshold() { return defaultThreshold; }
    public void setDefaultThreshold(Double defaultThreshold) { this.defaultThreshold = defaultThreshold; }

    public Double getOptimalThreshold() { return optimalThreshold; }
    public void setOptimalThreshold(Double optimalThreshold) { this.optimalThreshold = optimalThreshold; }

    public List<String> getSupportedExplainers() { return supportedExplainers; }
    public void setSupportedExplainers(List<String> supportedExplainers) { this.supportedExplainers = supportedExplainers; }

    public Integer getFeatureCount() { return featureCount; }
    public void setFeatureCount(Integer featureCount) { this.featureCount = featureCount; }

    public Map<String, Object> getMetricsSummary() { return metricsSummary; }
    public void setMetricsSummary(Map<String, Object> metricsSummary) { this.metricsSummary = metricsSummary; }
}
