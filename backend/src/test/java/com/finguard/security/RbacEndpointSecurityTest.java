package com.finguard.security;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.finguard.client.MlServiceClient;
import com.finguard.controller.AdminUserController;
import com.finguard.controller.FraudDetectionController;
import com.finguard.controller.TransactionHistoryController;
import com.finguard.dto.response.ModelListResponseDto;
import com.finguard.dto.response.PaginatedResponseDto;
import com.finguard.exception.GlobalExceptionHandler;
import com.finguard.service.AuthService;
import com.finguard.service.TransactionAnalysisService;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.autoconfigure.web.servlet.WebMvcTest;
import org.springframework.boot.test.mock.mockito.MockBean;
import org.springframework.context.annotation.Import;
import org.springframework.http.MediaType;
import org.springframework.security.test.context.support.WithMockUser;
import org.springframework.test.web.servlet.MockMvc;

import java.util.List;

import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.when;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.put;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;


@WebMvcTest({FraudDetectionController.class, TransactionHistoryController.class, AdminUserController.class})
@Import({SecurityConfig.class, GlobalExceptionHandler.class})
class RbacEndpointSecurityTest {

    @Autowired
    private MockMvc mockMvc;

    @Autowired
    private ObjectMapper objectMapper;

    @MockBean
    private MlServiceClient mlServiceClient;

    @MockBean
    private TransactionAnalysisService transactionAnalysisService;

    @MockBean
    private AuthService authService;

    @Test
    @DisplayName("Unauthenticated request to POST /api/predict returns 401 Unauthorized")
    void testPredict_Unauthenticated_Returns401() throws Exception {
        mockMvc.perform(post("/api/predict")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("{}"))
                .andExpect(status().isUnauthorized())
                .andExpect(jsonPath("$.error").value("Unauthorized"));
    }

    @Test
    @DisplayName("Unauthenticated request to GET /api/transactions returns 401 Unauthorized")
    void testHistory_Unauthenticated_Returns401() throws Exception {
        mockMvc.perform(get("/api/transactions"))
                .andExpect(status().isUnauthorized())
                .andExpect(jsonPath("$.error").value("Unauthorized"));
    }

    @Test
    @WithMockUser(roles = "AUDITOR")
    @DisplayName("AUDITOR role calling POST /api/predict returns 403 Forbidden")
    void testPredict_AuditorRole_Returns403() throws Exception {
        mockMvc.perform(post("/api/predict")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("{}"))
                .andExpect(status().isForbidden())
                .andExpect(jsonPath("$.error").value("Forbidden"));
    }

    @Test
    @WithMockUser(roles = "AUDITOR")
    @DisplayName("AUDITOR role calling POST /api/explain/shap returns 403 Forbidden")
    void testExplainShap_AuditorRole_Returns403() throws Exception {
        mockMvc.perform(post("/api/explain/shap")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("{}"))
                .andExpect(status().isForbidden())
                .andExpect(jsonPath("$.error").value("Forbidden"));
    }

    @Test
    @WithMockUser(roles = "AUDITOR")
    @DisplayName("AUDITOR role calling POST /api/explain/lime returns 403 Forbidden")
    void testExplainLime_AuditorRole_Returns403() throws Exception {
        mockMvc.perform(post("/api/explain/lime")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content("{}"))
                .andExpect(status().isForbidden())
                .andExpect(jsonPath("$.error").value("Forbidden"));
    }

    @Test
    @WithMockUser(roles = "AUDITOR")
    @DisplayName("AUDITOR role calling GET /api/transactions is permitted (200 OK)")
    void testHistory_AuditorRole_Returns200() throws Exception {
        when(transactionAnalysisService.getTransactions(any(), any(), any(), any(), any()))
                .thenReturn(new PaginatedResponseDto<>(List.of(), 0, 10, 0, 0, true, true));

        mockMvc.perform(get("/api/transactions"))
                .andExpect(status().isOk());
    }

    @Test
    @WithMockUser(roles = "ANALYST")
    @DisplayName("ANALYST role calling GET /api/admin/users returns 403 Forbidden")
    void testAdminUsers_AnalystRole_Returns403() throws Exception {
        mockMvc.perform(get("/api/admin/users"))
                .andExpect(status().isForbidden())
                .andExpect(jsonPath("$.error").value("Forbidden"));
    }

    @Test
    @WithMockUser(roles = "ADMIN")
    @DisplayName("ADMIN role calling GET /api/admin/users returns 200 OK")
    void testAdminUsers_AdminRole_Returns200() throws Exception {
        when(authService.getAllUsers()).thenReturn(List.of());

        mockMvc.perform(get("/api/admin/users"))
                .andExpect(status().isOk());
    }

    @Test
    @WithMockUser(roles = "ANALYST")
    @DisplayName("ANALYST role calling GET /api/models returns 200 OK")
    void testModels_AnalystRole_Returns200() throws Exception {
        ModelListResponseDto catalog = new ModelListResponseDto();
        catalog.setModels(List.of());
        when(mlServiceClient.getModels()).thenReturn(catalog);

        mockMvc.perform(get("/api/models"))
                .andExpect(status().isOk());
    }

    @Test
    @WithMockUser(roles = "ADMIN")
    @DisplayName("ADMIN role calling PUT /api/admin/users/{id}/password returns 200 OK")
    void testAdminResetPassword_AdminRole_Returns200() throws Exception {
        java.util.UUID id = java.util.UUID.randomUUID();
        org.mockito.Mockito.doNothing().when(authService).adminResetPassword(org.mockito.ArgumentMatchers.eq(id), any());

        com.finguard.dto.request.AdminResetPasswordRequestDto request =
                new com.finguard.dto.request.AdminResetPasswordRequestDto("AdminSetPassword99!");

        mockMvc.perform(put("/api/admin/users/" + id + "/password")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(objectMapper.writeValueAsString(request)))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.status").value("success"));
    }

    @Test
    @WithMockUser(roles = "ANALYST")
    @DisplayName("ANALYST role calling PUT /api/admin/users/{id}/password returns 403 Forbidden")
    void testAdminResetPassword_AnalystRole_Returns403() throws Exception {
        java.util.UUID id = java.util.UUID.randomUUID();
        com.finguard.dto.request.AdminResetPasswordRequestDto request =
                new com.finguard.dto.request.AdminResetPasswordRequestDto("AdminSetPassword99!");

        mockMvc.perform(put("/api/admin/users/" + id + "/password")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(objectMapper.writeValueAsString(request)))
                .andExpect(status().isForbidden())
                .andExpect(jsonPath("$.error").value("Forbidden"));
    }

    @Test
    @DisplayName("Unauthenticated request to PUT /api/admin/users/{id}/password returns 401 Unauthorized")
    void testAdminResetPassword_Unauthenticated_Returns401() throws Exception {
        java.util.UUID id = java.util.UUID.randomUUID();
        com.finguard.dto.request.AdminResetPasswordRequestDto request =
                new com.finguard.dto.request.AdminResetPasswordRequestDto("AdminSetPassword99!");

        mockMvc.perform(put("/api/admin/users/" + id + "/password")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(objectMapper.writeValueAsString(request)))
                .andExpect(status().isUnauthorized())
                .andExpect(jsonPath("$.error").value("Unauthorized"));
    }
}

