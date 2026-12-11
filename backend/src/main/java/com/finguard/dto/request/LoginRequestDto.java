package com.finguard.dto.request;

import com.fasterxml.jackson.annotation.JsonAlias;
import com.fasterxml.jackson.annotation.JsonProperty;
import jakarta.validation.constraints.NotBlank;
import jakarta.validation.constraints.Size;

/**
 * DTO for user login authentication request.
 */
public class LoginRequestDto {

    @NotBlank(message = "Username or email is required")
    @Size(max = 128, message = "Identifier cannot exceed 128 characters")
    @JsonProperty("username")
    @JsonAlias({"username_or_email", "email"})
    private String usernameOrEmail;

    @NotBlank(message = "Password is required")
    @Size(max = 128, message = "Password cannot exceed 128 characters")
    @JsonProperty("password")
    private String password;

    public LoginRequestDto() {
    }

    public LoginRequestDto(String usernameOrEmail, String password) {
        this.usernameOrEmail = usernameOrEmail;
        this.password = password;
    }

    public String getUsernameOrEmail() {
        return usernameOrEmail;
    }

    public void setUsernameOrEmail(String usernameOrEmail) {
        this.usernameOrEmail = usernameOrEmail;
    }

    public String getPassword() {
        return password;
    }

    public void setPassword(String password) {
        this.password = password;
    }
}
