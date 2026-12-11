package com.finguard.config;

import org.springframework.boot.context.properties.ConfigurationProperties;
import java.time.Duration;

/**
 * Type-safe externalized configuration properties for FastAPI ML Service integration.
 */
@ConfigurationProperties(prefix = "finguard.ml-service")
public class MlServiceProperties {

    private String baseUrl = "http://127.0.0.1:8000";
    private Duration connectTimeout = Duration.ofSeconds(3);
    private Duration readTimeout = Duration.ofSeconds(10);
    private Duration limeReadTimeout = Duration.ofSeconds(30);

    public String getBaseUrl() {
        return baseUrl;
    }

    public void setBaseUrl(String baseUrl) {
        this.baseUrl = baseUrl;
    }

    public Duration getConnectTimeout() {
        return connectTimeout;
    }

    public void setConnectTimeout(Duration connectTimeout) {
        this.connectTimeout = connectTimeout;
    }

    public Duration getReadTimeout() {
        return readTimeout;
    }

    public void setReadTimeout(Duration readTimeout) {
        this.readTimeout = readTimeout;
    }

    public Duration getLimeReadTimeout() {
        return limeReadTimeout;
    }

    public void setLimeReadTimeout(Duration limeReadTimeout) {
        this.limeReadTimeout = limeReadTimeout;
    }
}
