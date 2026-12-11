package com.finguard.security;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.finguard.controller.AuthController;
import com.finguard.dto.request.LoginRequestDto;
import com.finguard.dto.request.RegisterRequestDto;
import com.finguard.dto.response.AuthResponseDto;
import com.finguard.dto.response.UserSummaryDto;
import com.finguard.entity.Role;
import com.finguard.exception.GlobalExceptionHandler;
import com.finguard.service.AuthService;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.autoconfigure.web.servlet.WebMvcTest;
import org.springframework.boot.test.mock.mockito.MockBean;
import org.springframework.context.annotation.Import;
import org.springframework.http.MediaType;
import org.springframework.security.authentication.BadCredentialsException;
import org.springframework.security.authentication.DisabledException;
import org.springframework.security.test.context.support.WithMockUser;
import org.springframework.test.web.servlet.MockMvc;

import java.time.Instant;
import java.util.UUID;

import static org.hamcrest.Matchers.is;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.when;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

@WebMvcTest(AuthController.class)
@Import({SecurityConfig.class, GlobalExceptionHandler.class})
class AuthControllerTest {

    @Autowired
    private MockMvc mockMvc;

    @Autowired
    private ObjectMapper objectMapper;

    @MockBean
    private AuthService authService;

    @Test
    @DisplayName("POST /api/auth/register with valid input returns 201 Created and JWT")
    void testRegister_Success() throws Exception {
        UserSummaryDto userSummary = new UserSummaryDto(
                UUID.randomUUID(), "analyst_bob", "bob@example.com", Role.ANALYST, true, Instant.now()
        );
        AuthResponseDto responseDto = new AuthResponseDto("jwt.token.here", "Bearer", 3600000L, userSummary);

        when(authService.register(any(RegisterRequestDto.class))).thenReturn(responseDto);

        RegisterRequestDto request = new RegisterRequestDto("analyst_bob", "bob@example.com", "SecurePass123!");

        mockMvc.perform(post("/api/auth/register")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(objectMapper.writeValueAsString(request)))
                .andExpect(status().isCreated())
                .andExpect(jsonPath("$.token", is("jwt.token.here")))
                .andExpect(jsonPath("$.token_type", is("Bearer")))
                .andExpect(jsonPath("$.user.username", is("analyst_bob")))
                .andExpect(jsonPath("$.user.role", is("ANALYST")));
    }

    @Test
    @DisplayName("POST /api/auth/register with attempted ADMIN role returns 400 Bad Request")
    void testRegister_AdminRoleEscalation_Returns400() throws Exception {
        when(authService.register(any(RegisterRequestDto.class)))
                .thenThrow(new IllegalArgumentException("Administrative roles cannot be assigned through public registration"));

        RegisterRequestDto request = new RegisterRequestDto("bad_actor", "bad@example.com", "Password123!");
        request.setRequestedRole("ADMIN");

        mockMvc.perform(post("/api/auth/register")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(objectMapper.writeValueAsString(request)))
                .andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.error", is("Bad Request")))
                .andExpect(jsonPath("$.detail", is("Administrative roles cannot be assigned through public registration")));
    }

    @Test
    @DisplayName("POST /api/auth/login with valid credentials returns 200 OK and JWT")
    void testLogin_Success() throws Exception {
        UserSummaryDto userSummary = new UserSummaryDto(
                UUID.randomUUID(), "analyst_bob", "bob@example.com", Role.ANALYST, true, Instant.now()
        );
        AuthResponseDto responseDto = new AuthResponseDto("jwt.token.here", "Bearer", 3600000L, userSummary);

        when(authService.login(any(LoginRequestDto.class))).thenReturn(responseDto);

        LoginRequestDto request = new LoginRequestDto("analyst_bob", "SecurePass123!");

        mockMvc.perform(post("/api/auth/login")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(objectMapper.writeValueAsString(request)))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.token", is("jwt.token.here")))
                .andExpect(jsonPath("$.user.username", is("analyst_bob")));
    }

    @Test
    @DisplayName("POST /api/auth/login with invalid password returns 401 Unauthorized")
    void testLogin_InvalidCredentials_Returns401() throws Exception {
        when(authService.login(any(LoginRequestDto.class)))
                .thenThrow(new BadCredentialsException("Invalid username or password"));

        LoginRequestDto request = new LoginRequestDto("analyst_bob", "WrongPassword!");

        mockMvc.perform(post("/api/auth/login")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(objectMapper.writeValueAsString(request)))
                .andExpect(status().isUnauthorized())
                .andExpect(jsonPath("$.error", is("Unauthorized")))
                .andExpect(jsonPath("$.detail", is("Invalid username or password")));
    }

    @Test
    @DisplayName("POST /api/auth/login with disabled account returns 401 Unauthorized")
    void testLogin_DisabledAccount_Returns401() throws Exception {
        when(authService.login(any(LoginRequestDto.class)))
                .thenThrow(new DisabledException("Account has been disabled. Please contact an administrator."));

        LoginRequestDto request = new LoginRequestDto("disabled_user", "ValidPassword123!");

        mockMvc.perform(post("/api/auth/login")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(objectMapper.writeValueAsString(request)))
                .andExpect(status().isUnauthorized())
                .andExpect(jsonPath("$.error", is("Unauthorized")))
                .andExpect(jsonPath("$.detail", is("Account has been disabled. Please contact an administrator.")));
    }

    @Test
    @DisplayName("GET /api/auth/me without authentication returns 401 Unauthorized")
    void testGetMe_Unauthenticated_Returns401() throws Exception {
        mockMvc.perform(get("/api/auth/me"))
                .andExpect(status().isUnauthorized())
                .andExpect(jsonPath("$.error", is("Unauthorized")));
    }

    @Test
    @WithMockUser(username = "analyst_bob", roles = "ANALYST")
    @DisplayName("GET /api/auth/me with authenticated session returns user summary")
    void testGetMe_Authenticated_ReturnsUserSummary() throws Exception {
        UserSummaryDto userSummary = new UserSummaryDto(
                UUID.randomUUID(), "analyst_bob", "bob@example.com", Role.ANALYST, true, Instant.now()
        );
        when(authService.getCurrentUser("analyst_bob")).thenReturn(userSummary);

        mockMvc.perform(get("/api/auth/me"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.username", is("analyst_bob")))
                .andExpect(jsonPath("$.role", is("ANALYST")));
    }

    @Test
    @WithMockUser(username = "analyst_bob", roles = "ANALYST")
    @DisplayName("POST /api/auth/change-password with valid passwords returns 200 OK")
    void testChangePassword_Success() throws Exception {
        org.mockito.Mockito.doNothing().when(authService).changePassword(org.mockito.ArgumentMatchers.eq("analyst_bob"), any());

        com.finguard.dto.request.ChangePasswordRequestDto request =
                new com.finguard.dto.request.ChangePasswordRequestDto("OldPassword123!", "NewStrongPassword99!");

        mockMvc.perform(post("/api/auth/change-password")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(objectMapper.writeValueAsString(request)))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.status", is("success")))
                .andExpect(jsonPath("$.message", is("Password changed successfully")));
    }

    @Test
    @WithMockUser(username = "analyst_bob", roles = "ANALYST")
    @DisplayName("POST /api/auth/change-password with incorrect current password returns 400 Bad Request")
    void testChangePassword_IncorrectCurrentPassword_Returns400() throws Exception {
        org.mockito.Mockito.doThrow(new IllegalArgumentException("Current password is incorrect"))
                .when(authService).changePassword(org.mockito.ArgumentMatchers.eq("analyst_bob"), any());

        com.finguard.dto.request.ChangePasswordRequestDto request =
                new com.finguard.dto.request.ChangePasswordRequestDto("WrongCurrentPass!", "NewStrongPassword99!");

        mockMvc.perform(post("/api/auth/change-password")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(objectMapper.writeValueAsString(request)))
                .andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.error", is("Bad Request")))
                .andExpect(jsonPath("$.detail", is("Current password is incorrect")));
    }

    @Test
    @WithMockUser(username = "analyst_bob", roles = "ANALYST")
    @DisplayName("POST /api/auth/change-password with weak new password returns 400 Bad Request")
    void testChangePassword_WeakPassword_Returns400() throws Exception {
        com.finguard.dto.request.ChangePasswordRequestDto request =
                new com.finguard.dto.request.ChangePasswordRequestDto("OldPassword123!", "short");

        mockMvc.perform(post("/api/auth/change-password")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(objectMapper.writeValueAsString(request)))
                .andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.error", is("Validation Error")));
    }

    @Test
    @DisplayName("POST /api/auth/change-password without authentication returns 401 Unauthorized")
    void testChangePassword_Unauthenticated_Returns401() throws Exception {
        com.finguard.dto.request.ChangePasswordRequestDto request =
                new com.finguard.dto.request.ChangePasswordRequestDto("OldPassword123!", "NewStrongPassword99!");

        mockMvc.perform(post("/api/auth/change-password")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(objectMapper.writeValueAsString(request)))
                .andExpect(status().isUnauthorized())
                .andExpect(jsonPath("$.error", is("Unauthorized")));
    }
}

