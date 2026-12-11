package com.finguard.controller;

import com.finguard.dto.request.AdminResetPasswordRequestDto;
import com.finguard.dto.request.UpdateUserRoleRequestDto;
import com.finguard.dto.request.UpdateUserStatusRequestDto;
import com.finguard.dto.response.UserSummaryDto;
import com.finguard.service.AuthService;
import jakarta.validation.Valid;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.http.ResponseEntity;
import org.springframework.security.access.prepost.PreAuthorize;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PutMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

import java.util.List;
import java.util.Map;
import java.util.UUID;

/**
 * REST controller for user account administration and role governance.
 * Restricted strictly to accounts with the ADMIN authority.
 */
@RestController
@RequestMapping("/api/admin/users")
@PreAuthorize("hasRole('ADMIN')")
public class AdminUserController {

    private static final Logger logger = LoggerFactory.getLogger(AdminUserController.class);

    private final AuthService authService;

    public AdminUserController(AuthService authService) {
        this.authService = authService;
    }

    @GetMapping
    public ResponseEntity<List<UserSummaryDto>> listUsers() {
        logger.debug("Administrator requested all users list");
        List<UserSummaryDto> users = authService.getAllUsers();
        return ResponseEntity.ok(users);
    }

    @PutMapping("/{id}/role")
    public ResponseEntity<UserSummaryDto> updateUserRole(
            @PathVariable UUID id,
            @Valid @RequestBody UpdateUserRoleRequestDto request) {
        logger.debug("Administrator updating role for user {} to {}", id, request.getRole());
        UserSummaryDto updated = authService.updateUserRole(id, request.getRole());
        return ResponseEntity.ok(updated);
    }

    @PutMapping("/{id}/status")
    public ResponseEntity<UserSummaryDto> updateUserStatus(
            @PathVariable UUID id,
            @Valid @RequestBody UpdateUserStatusRequestDto request) {
        logger.debug("Administrator updating status for user {} to enabled={}", id, request.getEnabled());
        UserSummaryDto updated = authService.updateUserStatus(id, request.getEnabled());
        return ResponseEntity.ok(updated);
    }

    @PutMapping("/{id}/password")
    public ResponseEntity<Map<String, String>> resetUserPassword(
            @PathVariable UUID id,
            @Valid @RequestBody AdminResetPasswordRequestDto request) {
        logger.debug("Administrator resetting password for user ID: {}", id);
        authService.adminResetPassword(id, request);
        return ResponseEntity.ok(Map.of(
                "status", "success",
                "message", "User password reset successfully"
        ));
    }
}

