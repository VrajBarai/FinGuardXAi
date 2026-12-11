package com.finguard.controller;

import com.finguard.client.MlServiceClient;
import com.finguard.config.MlServiceProperties;
import com.finguard.dto.response.BackendHealthResponseDto;
import com.finguard.dto.response.MlServiceHealthDto;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

/**
 * Health controller providing backend health and ML microservice connectivity diagnostics.
 */
@RestController
@RequestMapping("/api")
public class HealthController {

    private static final Logger logger = LoggerFactory.getLogger(HealthController.class);

    private final MlServiceClient mlServiceClient;
    private final MlServiceProperties properties;

    public HealthController(MlServiceClient mlServiceClient, MlServiceProperties properties) {
        this.mlServiceClient = mlServiceClient;
        this.properties = properties;
    }

    @GetMapping("/health")
    public ResponseEntity<BackendHealthResponseDto> getHealth() {
        BackendHealthResponseDto.MlServiceStatus mlStatus;
        String backendStatus = "UP";

        try {
            MlServiceHealthDto mlHealth = mlServiceClient.checkHealth();
            boolean isReady = Boolean.TRUE.equals(mlHealth.getReady());
            mlStatus = new BackendHealthResponseDto.MlServiceStatus(
                    isReady ? "UP" : "DEGRADED",
                    properties.getBaseUrl(),
                    mlHealth
            );
            if (!isReady) {
                backendStatus = "DEGRADED";
            }
        } catch (Exception ex) {
            logger.warn("ML Service health probe failed: {}", ex.getMessage());
            mlStatus = new BackendHealthResponseDto.MlServiceStatus(
                    "DOWN",
                    properties.getBaseUrl(),
                    ex.getMessage()
            );
            backendStatus = "DEGRADED";
        }

        BackendHealthResponseDto response = new BackendHealthResponseDto(backendStatus, mlStatus);
        return ResponseEntity.ok(response);
    }
}
