package com.finguard.dto.request;

import com.fasterxml.jackson.annotation.JsonProperty;
import jakarta.validation.constraints.Email;
import jakarta.validation.constraints.NotBlank;
import jakarta.validation.constraints.Pattern;
import jakarta.validation.constraints.Size;

/**
 * DTO for user account registration request.
 * Public registrations receive safe default role ANALYST; arbitrary elevated roles are strictly prevented.
 */
public class RegisterRequestDto {

    @NotBlank(message = "Username is required")
    @Size(min = 3, max = 64, message = "Username must be between 3 and 64 characters")
    @Pattern(regexp = "^[a-zA-Z0-9_\\-\\.]+$", message = "Username can only contain alphanumeric characters, underscores, hyphens, and dots")
    @JsonProperty("username")
    private String username;

    @NotBlank(message = "Email is required")
    @Email(message = "Valid email address is required")
    @Size(max = 128, message = "Email cannot exceed 128 characters")
    @JsonProperty("email")
    private String email;

    @NotBlank(message = "Password is required")
    @Size(min = 8, max = 128, message = "Password must be at least 8 characters long")
    @JsonProperty("password")
    private String password;

    /**
     * Optional requested role field.
     * Note: Server-side validation strictly ignores or forbids assigning ADMIN during public registration.
     */
    @JsonProperty("role")
    private String requestedRole;

    public RegisterRequestDto() {
    }

    public RegisterRequestDto(String username, String email, String password) {
        this.username = username;
        this.email = email;
        this.password = password;
    }

    public String getUsername() {
        return username;
    }

    public void setUsername(String username) {
        this.username = username;
    }

    public String getEmail() {
        return email;
    }

    public void setEmail(String email) {
        this.email = email;
    }

    public String getPassword() {
        return password;
    }

    public void setPassword(String password) {
        this.password = password;
    }

    public String getRequestedRole() {
        return requestedRole;
    }

    public void setRequestedRole(String requestedRole) {
        this.requestedRole = requestedRole;
    }
}
