package com.finguard.dto.response;

import com.fasterxml.jackson.annotation.JsonProperty;
import java.util.List;

/**
 * Health and readiness status received from FastAPI ML Service GET /health.
 */
public class MlServiceHealthDto {

    private String status;
    private Boolean ready;
    private String service;
    private String version;

    @JsonProperty("uptime_seconds")
    private Double uptimeSeconds;

    @JsonProperty("models_loaded")
    private Boolean modelsLoaded;

    @JsonProperty("loaded_models")
    private List<String> loadedModels;

    @JsonProperty("default_model")
    private String defaultModel;

    @JsonProperty("preprocessor_loaded")
    private Boolean preprocessorLoaded;

    private String timestamp;

    public MlServiceHealthDto() {
    }

    public String getStatus() { return status; }
    public void setStatus(String status) { this.status = status; }

    public Boolean getReady() { return ready; }
    public void setReady(Boolean ready) { this.ready = ready; }

    public String getService() { return service; }
    public void setService(String service) { this.service = service; }

    public String getVersion() { return version; }
    public void setVersion(String version) { this.version = version; }

    public Double getUptimeSeconds() { return uptimeSeconds; }
    public void setUptimeSeconds(Double uptimeSeconds) { this.uptimeSeconds = uptimeSeconds; }

    public Boolean getModelsLoaded() { return modelsLoaded; }
    public void setModelsLoaded(Boolean modelsLoaded) { this.modelsLoaded = modelsLoaded; }

    public List<String> getLoadedModels() { return loadedModels; }
    public void setLoadedModels(List<String> loadedModels) { this.loadedModels = loadedModels; }

    public String getDefaultModel() { return defaultModel; }
    public void setDefaultModel(String defaultModel) { this.defaultModel = defaultModel; }

    public Boolean getPreprocessorLoaded() { return preprocessorLoaded; }
    public void setPreprocessorLoaded(Boolean preprocessorLoaded) { this.preprocessorLoaded = preprocessorLoaded; }

    public String getTimestamp() { return timestamp; }
    public void setTimestamp(String timestamp) { this.timestamp = timestamp; }
}
