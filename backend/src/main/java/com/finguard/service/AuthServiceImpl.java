package com.finguard.service;

import com.finguard.dto.request.AdminResetPasswordRequestDto;
import com.finguard.dto.request.ChangePasswordRequestDto;
import com.finguard.dto.request.LoginRequestDto;
import com.finguard.dto.request.RegisterRequestDto;
import com.finguard.dto.response.AuthResponseDto;
import com.finguard.dto.response.UserSummaryDto;
import com.finguard.entity.Role;
import com.finguard.entity.User;
import com.finguard.repository.UserRepository;
import com.finguard.security.JwtTokenProvider;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.security.authentication.BadCredentialsException;
import org.springframework.security.authentication.DisabledException;
import org.springframework.security.crypto.password.PasswordEncoder;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

import java.util.List;
import java.util.UUID;

/**
 * Implementation of user authentication, registration with safe default role, and user management.
 */
@Service
public class AuthServiceImpl implements AuthService {

    private static final Logger logger = LoggerFactory.getLogger(AuthServiceImpl.class);

    private final UserRepository userRepository;
    private final PasswordEncoder passwordEncoder;
    private final JwtTokenProvider tokenProvider;

    public AuthServiceImpl(UserRepository userRepository,
                           PasswordEncoder passwordEncoder,
                           JwtTokenProvider tokenProvider) {
        this.userRepository = userRepository;
        this.passwordEncoder = passwordEncoder;
        this.tokenProvider = tokenProvider;
    }

    @Override
    @Transactional(readOnly = true)
    public AuthResponseDto login(LoginRequestDto request) {
        String identifier = request.getUsernameOrEmail().trim();

        User user = userRepository.findByUsernameOrEmail(identifier)
                .orElseThrow(() -> {
                    logger.warn("Authentication failed for identifier '{}': user not found", identifier);
                    return new BadCredentialsException("Invalid username or password");
                });

        if (!passwordEncoder.matches(request.getPassword(), user.getPasswordHash())) {
            logger.warn("Authentication failed for user '{}': password mismatch", user.getUsername());
            throw new BadCredentialsException("Invalid username or password");
        }

        if (!user.isEnabled()) {
            logger.warn("Authentication failed for disabled user '{}'", user.getUsername());
            throw new DisabledException("Account has been disabled. Please contact an administrator.");
        }

        String token = tokenProvider.generateToken(user);
        logger.info("User '{}' successfully authenticated with role '{}'", user.getUsername(), user.getRole());

        return new AuthResponseDto(
                token,
                "Bearer",
                tokenProvider.getExpirationMs(),
                UserSummaryDto.fromEntity(user)
        );
    }

    @Override
    @Transactional
    public AuthResponseDto register(RegisterRequestDto request) {
        String username = request.getUsername().trim();
        String email = request.getEmail().trim().toLowerCase();

        if (userRepository.existsByUsernameIgnoreCase(username)) {
            throw new IllegalArgumentException("Username '" + username + "' is already taken");
        }

        if (userRepository.existsByEmailIgnoreCase(email)) {
            throw new IllegalArgumentException("Email address '" + email + "' is already registered");
        }

        // Validate password strength policy (min 8 chars, at least one digit or special symbol)
        validatePasswordStrength(request.getPassword());

        // Strict RBAC escalation defense: Public registration can NEVER self-grant ADMIN role
        Role assignedRole = Role.ANALYST;
        if (request.getRequestedRole() != null && !request.getRequestedRole().isBlank()) {
            String requested = request.getRequestedRole().trim().toUpperCase();
            if (Role.ADMIN.name().equals(requested)) {
                logger.warn("Unauthorized role escalation attempt by prospective user '{}' for role ADMIN", username);
                throw new IllegalArgumentException("Administrative roles cannot be assigned through public registration");
            } else if (Role.AUDITOR.name().equals(requested)) {
                assignedRole = Role.AUDITOR;
            } else if (!Role.ANALYST.name().equals(requested)) {
                throw new IllegalArgumentException("Invalid role specified. Supported non-administrative roles: ANALYST, AUDITOR");
            }
        }

        User user = new User(
                username,
                email,
                passwordEncoder.encode(request.getPassword()),
                assignedRole
        );

        User savedUser = userRepository.save(user);
        logger.info("New user registered successfully: username='{}', role='{}'", savedUser.getUsername(), savedUser.getRole());

        String token = tokenProvider.generateToken(savedUser);
        return new AuthResponseDto(
                token,
                "Bearer",
                tokenProvider.getExpirationMs(),
                UserSummaryDto.fromEntity(savedUser)
        );
    }

    @Override
    @Transactional(readOnly = true)
    public UserSummaryDto getCurrentUser(String username) {
        User user = userRepository.findByUsername(username)
                .orElseThrow(() -> new IllegalArgumentException("User not found: " + username));
        return UserSummaryDto.fromEntity(user);
    }

    @Override
    @Transactional(readOnly = true)
    public List<UserSummaryDto> getAllUsers() {
        return userRepository.findAll().stream()
                .map(UserSummaryDto::fromEntity)
                .toList();
    }

    @Override
    @Transactional
    public UserSummaryDto updateUserRole(UUID userId, Role newRole) {
        User user = userRepository.findById(userId)
                .orElseThrow(() -> new IllegalArgumentException("User not found with id: " + userId));

        user.setRole(newRole);
        User updated = userRepository.save(user);
        logger.info("Administrator updated role for user '{}' to '{}'", updated.getUsername(), newRole);
        return UserSummaryDto.fromEntity(updated);
    }

    @Override
    @Transactional
    public UserSummaryDto updateUserStatus(UUID userId, boolean enabled) {
        User user = userRepository.findById(userId)
                .orElseThrow(() -> new IllegalArgumentException("User not found with id: " + userId));

        user.setEnabled(enabled);
        User updated = userRepository.save(user);
        logger.info("Administrator updated status for user '{}': enabled={}", updated.getUsername(), enabled);
        return UserSummaryDto.fromEntity(updated);
    }

    @Override
    @Transactional
    public void changePassword(String username, ChangePasswordRequestDto request) {
        User user = userRepository.findByUsername(username)
                .orElseThrow(() -> new IllegalArgumentException("User not found: " + username));

        // Verify current password using BCrypt
        if (!passwordEncoder.matches(request.getCurrentPassword(), user.getPasswordHash())) {
            logger.warn("Password change rejected for user '{}': current password mismatch", username);
            throw new IllegalArgumentException("Current password is incorrect");
        }

        // Verify optional confirmation password if provided
        if (request.getConfirmPassword() != null && !request.getConfirmPassword().isBlank()
                && !request.getConfirmPassword().equals(request.getNewPassword())) {
            throw new IllegalArgumentException("New password and confirmation password do not match");
        }

        // Enforce password strength
        validatePasswordStrength(request.getNewPassword());

        // Reject new password identical to current password
        if (passwordEncoder.matches(request.getNewPassword(), user.getPasswordHash())) {
            throw new IllegalArgumentException("New password cannot be identical to the current password");
        }

        // Persist only the BCrypt hash of the new password
        user.setPasswordHash(passwordEncoder.encode(request.getNewPassword()));
        userRepository.save(user);
        logger.info("Password successfully changed for user '{}'", username);
    }

    @Override
    @Transactional
    public void adminResetPassword(UUID userId, AdminResetPasswordRequestDto request) {
        User user = userRepository.findById(userId)
                .orElseThrow(() -> new IllegalArgumentException("User not found with id: " + userId));

        // Enforce password strength
        validatePasswordStrength(request.getNewPassword());

        // Persist only the BCrypt hash of the new password
        user.setPasswordHash(passwordEncoder.encode(request.getNewPassword()));
        userRepository.save(user);
        logger.info("Administrator successfully reset password for user '{}'", user.getUsername());
    }

    private void validatePasswordStrength(String password) {
        if (password == null || password.length() < 8) {
            throw new IllegalArgumentException("Password must be at least 8 characters long");
        }
        if (password.length() > 128) {
            throw new IllegalArgumentException("Password cannot exceed 128 characters");
        }
        if (!password.matches(".*[0-9!@#$%^&*()_+\\-=\\[\\]{};':\"\\\\|,.<>/?].*")) {
            throw new IllegalArgumentException("Password must contain at least one digit or special character");
        }
    }
}

