package com.finguard.config;

import com.finguard.client.MlServiceClient;
import com.finguard.dto.response.BackendHealthResponseDto;
import com.finguard.dto.response.MlServiceHealthDto;
import com.finguard.dto.response.ModelListResponseDto;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.autoconfigure.web.servlet.AutoConfigureMockMvc;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.boot.test.mock.mockito.MockBean;
import org.springframework.test.web.servlet.MockMvc;

import java.util.List;

import static org.mockito.Mockito.when;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.options;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.header;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

@SpringBootTest
@AutoConfigureMockMvc
@org.springframework.test.context.ActiveProfiles("test")
class WebCorsConfigTest {

    @Autowired
    private MockMvc mockMvc;

    @MockBean
    private MlServiceClient mlServiceClient;

    @Test
    @DisplayName("OPTIONS /api/health preflight from http://localhost:5174 returns 200 OK with CORS headers")
    void testPreflight_FromPort5174_ReturnsOk() throws Exception {
        mockMvc.perform(options("/api/health")
                        .header("Origin", "http://localhost:5174")
                        .header("Access-Control-Request-Method", "GET")
                        .header("Access-Control-Request-Headers", "Content-Type"))
                .andExpect(status().isOk())
                .andExpect(header().string("Access-Control-Allow-Origin", "http://localhost:5174"))
                .andExpect(header().exists("Access-Control-Allow-Methods"));
    }

    @Test
    @DisplayName("OPTIONS /api/predict preflight from http://127.0.0.1:5174 returns 200 OK with CORS headers")
    void testPreflight_From127001Port5174_ReturnsOk() throws Exception {
        mockMvc.perform(options("/api/predict")
                        .header("Origin", "http://127.0.0.1:5174")
                        .header("Access-Control-Request-Method", "POST")
                        .header("Access-Control-Request-Headers", "Content-Type"))
                .andExpect(status().isOk())
                .andExpect(header().string("Access-Control-Allow-Origin", "http://127.0.0.1:5174"))
                .andExpect(header().exists("Access-Control-Allow-Methods"));
    }

    @Test
    @DisplayName("OPTIONS /api/models preflight from http://localhost:5173 returns 200 OK with CORS headers")
    void testPreflight_FromPort5173_ReturnsOk() throws Exception {
        mockMvc.perform(options("/api/models")
                        .header("Origin", "http://localhost:5173")
                        .header("Access-Control-Request-Method", "GET"))
                .andExpect(status().isOk())
                .andExpect(header().string("Access-Control-Allow-Origin", "http://localhost:5173"));
    }

    @Test
    @DisplayName("GET /api/health from http://localhost:5174 returns 200 OK with Access-Control-Allow-Origin")
    void testGetHealth_FromPort5174_ReturnsCorsHeader() throws Exception {
        MlServiceHealthDto mlHealth = new MlServiceHealthDto();
        mlHealth.setStatus("healthy");
        mlHealth.setReady(true);
        when(mlServiceClient.checkHealth()).thenReturn(mlHealth);

        mockMvc.perform(get("/api/health")
                        .header("Origin", "http://localhost:5174"))
                .andExpect(status().isOk())
                .andExpect(header().string("Access-Control-Allow-Origin", "http://localhost:5174"));
    }

    @Test
    @org.springframework.security.test.context.support.WithMockUser(roles = "ANALYST")
    @DisplayName("GET /api/models from http://localhost:5174 returns 200 OK with Access-Control-Allow-Origin")
    void testGetModels_FromPort5174_ReturnsCorsHeader() throws Exception {
        ModelListResponseDto catalog = new ModelListResponseDto();
        catalog.setModels(List.of());
        when(mlServiceClient.getModels()).thenReturn(catalog);

        mockMvc.perform(get("/api/models")
                        .header("Origin", "http://localhost:5174"))
                .andExpect(status().isOk())
                .andExpect(header().string("Access-Control-Allow-Origin", "http://localhost:5174"));
    }

    @Test
    @DisplayName("Request from unauthorized external origin returns 403 Forbidden")
    void testUnauthorizedOrigin_Returns403() throws Exception {
        mockMvc.perform(options("/api/health")
                        .header("Origin", "http://unauthorized-domain.com")
                        .header("Access-Control-Request-Method", "GET"))
                .andExpect(status().isForbidden());
    }
}
