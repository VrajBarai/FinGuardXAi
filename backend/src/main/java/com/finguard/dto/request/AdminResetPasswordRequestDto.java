package com.finguard.dto.request;

import com.fasterxml.jackson.annotation.JsonAlias;
import com.fasterxml.jackson.annotation.JsonProperty;
import jakarta.validation.constraints.NotBlank;
import jakarta.validation.constraints.Size;

/**
 * Request payload for administrative password reset of a managed user account.
 */
public class AdminResetPasswordRequestDto {

    @NotBlank(message = "New password is required")
    @Size(min = 8, max = 128, message = "New password must be between 8 and 128 characters")
    @JsonProperty("new_password")
    @JsonAlias({"newPassword"})
    private String newPassword;

    public AdminResetPasswordRequestDto() {
    }

    public AdminResetPasswordRequestDto(String newPassword) {
        this.newPassword = newPassword;
    }

    public String getNewPassword() {
        return newPassword;
    }

    public void setNewPassword(String newPassword) {
        this.newPassword = newPassword;
    }
}
