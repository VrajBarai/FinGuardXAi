package com.finguard.security;

import com.finguard.dto.request.LoginRequestDto;
import com.finguard.dto.request.RegisterRequestDto;
import com.finguard.dto.response.AuthResponseDto;
import com.finguard.dto.response.UserSummaryDto;
import com.finguard.entity.Role;
import com.finguard.entity.User;
import com.finguard.repository.UserRepository;
import com.finguard.service.AuthServiceImpl;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;
import org.mockito.Mock;
import org.mockito.junit.jupiter.MockitoExtension;
import org.springframework.security.authentication.BadCredentialsException;
import org.springframework.security.authentication.DisabledException;
import org.springframework.security.crypto.bcrypt.BCryptPasswordEncoder;
import org.springframework.security.crypto.password.PasswordEncoder;

import java.util.Optional;
import java.util.UUID;

import static org.junit.jupiter.api.Assertions.*;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.*;

@ExtendWith(MockitoExtension.class)
class AuthServiceTest {

    @Mock
    private UserRepository userRepository;

    @Mock
    private JwtTokenProvider tokenProvider;

    private PasswordEncoder passwordEncoder;
    private AuthServiceImpl authService;

    @BeforeEach
    void setUp() {
        passwordEncoder = new BCryptPasswordEncoder();
        authService = new AuthServiceImpl(userRepository, passwordEncoder, tokenProvider);
    }

    @Test
    @DisplayName("Register user with valid credentials hashes password and assigns ANALYST role by default")
    void testRegister_Success_DefaultRoleAnalyst() {
        when(userRepository.existsByUsernameIgnoreCase("analyst_claire")).thenReturn(false);
        when(userRepository.existsByEmailIgnoreCase("claire@example.com")).thenReturn(false);
        when(tokenProvider.generateToken(any(User.class))).thenReturn("valid.jwt.token");
        when(tokenProvider.getExpirationMs()).thenReturn(3600000L);

        when(userRepository.save(any(User.class))).thenAnswer(invocation -> {
            User u = invocation.getArgument(0);
            u.setId(UUID.randomUUID());
            return u;
        });

        RegisterRequestDto request = new RegisterRequestDto("analyst_claire", "claire@example.com", "SecurePassword99!");
        AuthResponseDto response = authService.register(request);

        assertNotNull(response);
        assertEquals("valid.jwt.token", response.getToken());
        assertEquals("analyst_claire", response.getUser().getUsername());
        assertEquals(Role.ANALYST, response.getUser().getRole());

        verify(userRepository).save(argThat(user ->
                passwordEncoder.matches("SecurePassword99!", user.getPasswordHash()) &&
                user.getRole() == Role.ANALYST
        ));
    }

    @Test
    @DisplayName("Register user attempting to assign ADMIN role throws IllegalArgumentException")
    void testRegister_AdminRoleEscalation_Rejected() {
        when(userRepository.existsByUsernameIgnoreCase("bad_actor")).thenReturn(false);
        when(userRepository.existsByEmailIgnoreCase("bad@example.com")).thenReturn(false);

        RegisterRequestDto request = new RegisterRequestDto("bad_actor", "bad@example.com", "Password123!");
        request.setRequestedRole("ADMIN");

        IllegalArgumentException ex = assertThrows(IllegalArgumentException.class, () -> authService.register(request));
        assertTrue(ex.getMessage().contains("Administrative roles cannot be assigned"));
        verify(userRepository, never()).save(any());
    }

    @Test
    @DisplayName("Register user with weak password throws IllegalArgumentException")
    void testRegister_WeakPassword_Rejected() {
        when(userRepository.existsByUsernameIgnoreCase("weak_user")).thenReturn(false);
        when(userRepository.existsByEmailIgnoreCase("weak@example.com")).thenReturn(false);

        RegisterRequestDto requestShort = new RegisterRequestDto("weak_user", "weak@example.com", "pass1");
        assertThrows(IllegalArgumentException.class, () -> authService.register(requestShort));

        RegisterRequestDto requestNoDigit = new RegisterRequestDto("weak_user", "weak@example.com", "passwordonly");
        assertThrows(IllegalArgumentException.class, () -> authService.register(requestNoDigit));
    }

    @Test
    @DisplayName("Login with valid password returns JWT and user details")
    void testLogin_Success() {
        String rawPassword = "StrongPassword123!";
        User user = new User("auditor_dan", "dan@example.com", passwordEncoder.encode(rawPassword), Role.AUDITOR);
        user.setId(UUID.randomUUID());
        user.setEnabled(true);

        when(userRepository.findByUsernameOrEmail("auditor_dan")).thenReturn(Optional.of(user));
        when(tokenProvider.generateToken(user)).thenReturn("dan.jwt.token");
        when(tokenProvider.getExpirationMs()).thenReturn(3600000L);

        LoginRequestDto request = new LoginRequestDto("auditor_dan", rawPassword);
        AuthResponseDto response = authService.login(request);

        assertNotNull(response);
        assertEquals("dan.jwt.token", response.getToken());
        assertEquals("auditor_dan", response.getUser().getUsername());
        assertEquals(Role.AUDITOR, response.getUser().getRole());
    }

    @Test
    @DisplayName("Login with incorrect password throws BadCredentialsException")
    void testLogin_IncorrectPassword_ThrowsBadCredentials() {
        User user = new User("auditor_dan", "dan@example.com", passwordEncoder.encode("RealPassword123!"), Role.AUDITOR);
        when(userRepository.findByUsernameOrEmail("auditor_dan")).thenReturn(Optional.of(user));

        LoginRequestDto request = new LoginRequestDto("auditor_dan", "WrongPassword!");
        assertThrows(BadCredentialsException.class, () -> authService.login(request));
    }

    @Test
    @DisplayName("Login with disabled account throws DisabledException")
    void testLogin_DisabledUser_ThrowsDisabledException() {
        String rawPassword = "Password123!";
        User user = new User("disabled_user", "disabled@example.com", passwordEncoder.encode(rawPassword), Role.ANALYST);
        user.setEnabled(false);

        when(userRepository.findByUsernameOrEmail("disabled_user")).thenReturn(Optional.of(user));

        LoginRequestDto request = new LoginRequestDto("disabled_user", rawPassword);
        assertThrows(DisabledException.class, () -> authService.login(request));
    }

    @Test
    @DisplayName("Admin updating user role persists new role")
    void testUpdateUserRole_Success() {
        UUID id = UUID.randomUUID();
        User user = new User("analyst_claire", "claire@example.com", "hash", Role.ANALYST);
        user.setId(id);

        when(userRepository.findById(id)).thenReturn(Optional.of(user));
        when(userRepository.save(any(User.class))).thenAnswer(i -> i.getArgument(0));

        UserSummaryDto updated = authService.updateUserRole(id, Role.ADMIN);
        assertEquals(Role.ADMIN, updated.getRole());
        verify(userRepository).save(user);
    }

    @Test
    @DisplayName("Change password with valid current password and strong new password succeeds")
    void testChangePassword_Success() {
        String oldRaw = "OldPassword123!";
        String newRaw = "NewStrongPassword99!";
        User user = new User("analyst_claire", "claire@example.com", passwordEncoder.encode(oldRaw), Role.ANALYST);

        when(userRepository.findByUsername("analyst_claire")).thenReturn(Optional.of(user));
        when(userRepository.save(any(User.class))).thenAnswer(i -> i.getArgument(0));

        com.finguard.dto.request.ChangePasswordRequestDto request =
                new com.finguard.dto.request.ChangePasswordRequestDto(oldRaw, newRaw, newRaw);

        authService.changePassword("analyst_claire", request);

        assertTrue(passwordEncoder.matches(newRaw, user.getPasswordHash()));
        verify(userRepository).save(user);
    }

    @Test
    @DisplayName("Change password with incorrect current password throws IllegalArgumentException")
    void testChangePassword_IncorrectCurrentPassword_ThrowsIllegalArgumentException() {
        String oldRaw = "OldPassword123!";
        User user = new User("analyst_claire", "claire@example.com", passwordEncoder.encode(oldRaw), Role.ANALYST);

        when(userRepository.findByUsername("analyst_claire")).thenReturn(Optional.of(user));

        com.finguard.dto.request.ChangePasswordRequestDto request =
                new com.finguard.dto.request.ChangePasswordRequestDto("WrongCurrentPass!", "NewStrongPassword99!");

        IllegalArgumentException ex = assertThrows(IllegalArgumentException.class,
                () -> authService.changePassword("analyst_claire", request));

        assertTrue(ex.getMessage().contains("Current password is incorrect"));
        verify(userRepository, never()).save(any());
    }

    @Test
    @DisplayName("Change password with weak new password throws IllegalArgumentException")
    void testChangePassword_WeakPassword_ThrowsIllegalArgumentException() {
        String oldRaw = "OldPassword123!";
        User user = new User("analyst_claire", "claire@example.com", passwordEncoder.encode(oldRaw), Role.ANALYST);

        when(userRepository.findByUsername("analyst_claire")).thenReturn(Optional.of(user));

        com.finguard.dto.request.ChangePasswordRequestDto requestShort =
                new com.finguard.dto.request.ChangePasswordRequestDto(oldRaw, "short1");
        assertThrows(IllegalArgumentException.class, () -> authService.changePassword("analyst_claire", requestShort));

        com.finguard.dto.request.ChangePasswordRequestDto requestNoDigitOrSymbol =
                new com.finguard.dto.request.ChangePasswordRequestDto(oldRaw, "alllettersonly");
        assertThrows(IllegalArgumentException.class, () -> authService.changePassword("analyst_claire", requestNoDigitOrSymbol));
    }

    @Test
    @DisplayName("Change password with new password identical to current password throws IllegalArgumentException")
    void testChangePassword_SamePassword_ThrowsIllegalArgumentException() {
        String oldRaw = "OldPassword123!";
        User user = new User("analyst_claire", "claire@example.com", passwordEncoder.encode(oldRaw), Role.ANALYST);

        when(userRepository.findByUsername("analyst_claire")).thenReturn(Optional.of(user));

        com.finguard.dto.request.ChangePasswordRequestDto request =
                new com.finguard.dto.request.ChangePasswordRequestDto(oldRaw, oldRaw);

        IllegalArgumentException ex = assertThrows(IllegalArgumentException.class,
                () -> authService.changePassword("analyst_claire", request));

        assertTrue(ex.getMessage().contains("identical to the current password"));
        verify(userRepository, never()).save(any());
    }

    @Test
    @DisplayName("Change password with mismatched confirmation password throws IllegalArgumentException")
    void testChangePassword_ConfirmMismatch_ThrowsIllegalArgumentException() {
        String oldRaw = "OldPassword123!";
        User user = new User("analyst_claire", "claire@example.com", passwordEncoder.encode(oldRaw), Role.ANALYST);

        when(userRepository.findByUsername("analyst_claire")).thenReturn(Optional.of(user));

        com.finguard.dto.request.ChangePasswordRequestDto request =
                new com.finguard.dto.request.ChangePasswordRequestDto(oldRaw, "NewStrongPassword99!", "DifferentConfirmation!");

        IllegalArgumentException ex = assertThrows(IllegalArgumentException.class,
                () -> authService.changePassword("analyst_claire", request));

        assertTrue(ex.getMessage().contains("do not match"));
        verify(userRepository, never()).save(any());
    }

    @Test
    @DisplayName("Admin reset password with strong new password persists new hash")
    void testAdminResetPassword_Success() {
        UUID id = UUID.randomUUID();
        User user = new User("target_user", "target@example.com", "old_hash", Role.ANALYST);
        user.setId(id);

        when(userRepository.findById(id)).thenReturn(Optional.of(user));
        when(userRepository.save(any(User.class))).thenAnswer(i -> i.getArgument(0));

        com.finguard.dto.request.AdminResetPasswordRequestDto request =
                new com.finguard.dto.request.AdminResetPasswordRequestDto("AdminSetSecure99!");

        authService.adminResetPassword(id, request);

        assertTrue(passwordEncoder.matches("AdminSetSecure99!", user.getPasswordHash()));
        verify(userRepository).save(user);
    }
}

