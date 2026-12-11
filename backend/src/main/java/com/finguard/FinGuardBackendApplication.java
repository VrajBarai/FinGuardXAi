package com.finguard;

import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;
import org.springframework.boot.context.properties.ConfigurationPropertiesScan;

/**
 * FinGuard-XAI Spring Boot Backend Service.
 *
 * Provides enterprise REST endpoints for transaction fraud evaluation,
 * SHAP and LIME explainability dispatching, and health diagnostics.
 */
@SpringBootApplication
@ConfigurationPropertiesScan
public class FinGuardBackendApplication {

    public static void main(String[] args) {
        SpringApplication.run(FinGuardBackendApplication.class, args);
    }
}
