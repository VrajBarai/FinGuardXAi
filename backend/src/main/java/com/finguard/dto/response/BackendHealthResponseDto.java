package com.finguard.dto.response;

import com.fasterxml.jackson.annotation.JsonProperty;
import java.time.Instant;

/**
 * Health response returned from GET /api/health combining backend and upstream ML status.
 */
public class BackendHealthResponseDto {

    private String status; // "UP" or "DEGRADED"

    @JsonProperty("backend_version")
    private String backendVersion = "0.1.0";

    private String timestamp = Instant.now().toString();

    @JsonProperty("ml_service")
    private MlServiceStatus mlService;

    public BackendHealthResponseDto() {
    }

    public BackendHealthResponseDto(String status, MlServiceStatus mlService) {
        this.status = status;
        this.mlService = mlService;
    }

    public String getStatus() { return status; }
    public void setStatus(String status) { this.status = status; }

    public String getBackendVersion() { return backendVersion; }
    public void setBackendVersion(String backendVersion) { this.backendVersion = backendVersion; }

    public String getTimestamp() { return timestamp; }
    public void setTimestamp(String timestamp) { this.timestamp = timestamp; }

    public MlServiceStatus getMlService() { return mlService; }
    public void setMlService(MlServiceStatus mlService) { this.mlService = mlService; }

    public static class MlServiceStatus {
        private String status; // "UP", "DOWN", "DEGRADED"
        private String url;
        private Object details;

        public MlServiceStatus() {
        }

        public MlServiceStatus(String status, String url, Object details) {
            this.status = status;
            this.url = url;
            this.details = details;
        }

        public String getStatus() { return status; }
        public void setStatus(String status) { this.status = status; }

        public String getUrl() { return url; }
        public void setUrl(String url) { this.url = url; }

        public Object getDetails() { return details; }
        public void setDetails(Object details) { this.details = details; }
    }
}
