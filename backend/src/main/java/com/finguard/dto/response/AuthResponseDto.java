package com.finguard.dto.response;

import com.fasterxml.jackson.annotation.JsonProperty;

/**
 * DTO returned upon successful user authentication or registration.
 */
public class AuthResponseDto {

    @JsonProperty("token")
    private String token;

    @JsonProperty("token_type")
    private String tokenType = "Bearer";

    @JsonProperty("expires_in_ms")
    private long expiresInMs;

    @JsonProperty("user")
    private UserSummaryDto user;

    public AuthResponseDto() {
    }

    public AuthResponseDto(String token, String tokenType, long expiresInMs, UserSummaryDto user) {
        this.token = token;
        this.tokenType = tokenType != null ? tokenType : "Bearer";
        this.expiresInMs = expiresInMs;
        this.user = user;
    }

    public String getToken() {
        return token;
    }

    public void setToken(String token) {
        this.token = token;
    }

    public String getTokenType() {
        return tokenType;
    }

    public void setTokenType(String tokenType) {
        this.tokenType = tokenType;
    }

    public long getExpiresInMs() {
        return expiresInMs;
    }

    public void setExpiresInMs(long expiresInMs) {
        this.expiresInMs = expiresInMs;
    }

    public UserSummaryDto getUser() {
        return user;
    }

    public void setUser(UserSummaryDto user) {
        this.user = user;
    }
}
