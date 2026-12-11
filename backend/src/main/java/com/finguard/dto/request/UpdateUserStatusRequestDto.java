package com.finguard.dto.request;

import com.fasterxml.jackson.annotation.JsonProperty;
import jakarta.validation.constraints.NotNull;

/**
 * DTO for administrator updating a user's account activation status.
 */
public class UpdateUserStatusRequestDto {

    @NotNull(message = "Field 'enabled' is required")
    @JsonProperty("enabled")
    private Boolean enabled;

    public UpdateUserStatusRequestDto() {
    }

    public UpdateUserStatusRequestDto(Boolean enabled) {
        this.enabled = enabled;
    }

    public Boolean getEnabled() {
        return enabled;
    }

    public void setEnabled(Boolean enabled) {
        this.enabled = enabled;
    }
}
