package com.finguard.controller;

import com.finguard.client.MlServiceClient;
import com.finguard.config.MlServiceProperties;
import com.finguard.dto.response.MlServiceHealthDto;
import com.finguard.exception.GlobalExceptionHandler;
import com.finguard.exception.MlServiceUnavailableException;
import com.finguard.security.SecurityConfig;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.autoconfigure.web.servlet.WebMvcTest;
import org.springframework.boot.test.mock.mockito.MockBean;
import org.springframework.context.annotation.Import;
import org.springframework.test.web.servlet.MockMvc;

import java.util.List;

import static org.hamcrest.Matchers.*;
import static org.mockito.Mockito.when;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.*;

@WebMvcTest(HealthController.class)
@Import({SecurityConfig.class, GlobalExceptionHandler.class, MlServiceProperties.class})
class HealthControllerTest {

    @Autowired
    private MockMvc mockMvc;

    @MockBean
    private MlServiceClient mlServiceClient;

    @Test
    @DisplayName("GET /api/health when ML service is ready returns 200 UP")
    void testHealth_WhenMlServiceHealthy_ReturnsUp() throws Exception {
        MlServiceHealthDto mlHealth = new MlServiceHealthDto();
        mlHealth.setStatus("healthy");
        mlHealth.setReady(true);
        mlHealth.setLoadedModels(List.of("baseline_xgboost", "catboost", "lightgbm"));
        mlHealth.setDefaultModel("baseline_xgboost");
        mlHealth.setPreprocessorLoaded(true);

        when(mlServiceClient.checkHealth()).thenReturn(mlHealth);

        mockMvc.perform(get("/api/health"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.status", is("UP")))
                .andExpect(jsonPath("$.backend_version", is("0.1.0")))
                .andExpect(jsonPath("$.ml_service.status", is("UP")))
                .andExpect(jsonPath("$.ml_service.details.loaded_models", hasItem("baseline_xgboost")));
    }

    @Test
    @DisplayName("GET /api/health when ML service is degraded returns 200 DEGRADED")
    void testHealth_WhenMlServiceDegraded_ReturnsDegraded() throws Exception {
        MlServiceHealthDto mlHealth = new MlServiceHealthDto();
        mlHealth.setStatus("degraded");
        mlHealth.setReady(false);

        when(mlServiceClient.checkHealth()).thenReturn(mlHealth);

        mockMvc.perform(get("/api/health"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.status", is("DEGRADED")))
                .andExpect(jsonPath("$.ml_service.status", is("DEGRADED")));
    }

    @Test
    @DisplayName("GET /api/health when ML service is unreachable returns 200 DEGRADED with DOWN status")
    void testHealth_WhenMlServiceUnreachable_ReturnsDegraded() throws Exception {
        when(mlServiceClient.checkHealth())
                .thenThrow(new MlServiceUnavailableException("Connection refused"));

        mockMvc.perform(get("/api/health"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.status", is("DEGRADED")))
                .andExpect(jsonPath("$.ml_service.status", is("DOWN")))
                .andExpect(jsonPath("$.ml_service.details", containsString("Connection refused")));
    }
}
