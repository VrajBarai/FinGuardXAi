package com.finguard.dto.response;

import com.fasterxml.jackson.annotation.JsonProperty;
import java.util.List;

/**
 * Model inventory response returned from GET /api/models.
 */
public class ModelListResponseDto {

    private List<ModelInfoDto> models;

    @JsonProperty("default_model")
    private String defaultModel;

    @JsonProperty("total_models")
    private Integer totalModels;

    public ModelListResponseDto() {
    }

    public List<ModelInfoDto> getModels() { return models; }
    public void setModels(List<ModelInfoDto> models) { this.models = models; }

    public String getDefaultModel() { return defaultModel; }
    public void setDefaultModel(String defaultModel) { this.defaultModel = defaultModel; }

    public Integer getTotalModels() { return totalModels; }
    public void setTotalModels(Integer totalModels) { this.totalModels = totalModels; }
}
