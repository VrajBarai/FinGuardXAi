package com.finguard.dto.request;

import com.fasterxml.jackson.annotation.JsonProperty;
import com.finguard.entity.Role;
import jakarta.validation.constraints.NotNull;

/**
 * DTO for administrator updating a user's role.
 */
public class UpdateUserRoleRequestDto {

    @NotNull(message = "Role is required")
    @JsonProperty("role")
    private Role role;

    public UpdateUserRoleRequestDto() {
    }

    public UpdateUserRoleRequestDto(Role role) {
        this.role = role;
    }

    public Role getRole() {
        return role;
    }

    public void setRole(Role role) {
        this.role = role;
    }
}
