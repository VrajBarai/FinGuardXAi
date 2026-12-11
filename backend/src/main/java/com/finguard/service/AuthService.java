package com.finguard.service;

import com.finguard.dto.request.AdminResetPasswordRequestDto;
import com.finguard.dto.request.ChangePasswordRequestDto;
import com.finguard.dto.request.LoginRequestDto;
import com.finguard.dto.request.RegisterRequestDto;
import com.finguard.dto.response.AuthResponseDto;
import com.finguard.dto.response.UserSummaryDto;
import com.finguard.entity.Role;

import java.util.List;
import java.util.UUID;

/**
 * Service interface for authentication, user registration, and identity management.
 */
public interface AuthService {

    AuthResponseDto login(LoginRequestDto request);

    AuthResponseDto register(RegisterRequestDto request);

    UserSummaryDto getCurrentUser(String username);

    List<UserSummaryDto> getAllUsers();

    UserSummaryDto updateUserRole(UUID userId, Role newRole);

    UserSummaryDto updateUserStatus(UUID userId, boolean enabled);

    void changePassword(String username, ChangePasswordRequestDto request);

    void adminResetPassword(UUID userId, AdminResetPasswordRequestDto request);
}

