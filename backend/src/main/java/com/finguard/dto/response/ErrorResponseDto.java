package com.finguard.dto.response;

import java.time.Instant;

/**
 * Standardized, sanitized error response structure.
 * Prevents leakage of internal stack traces, system paths, or raw database messages.
 */
public class ErrorResponseDto {

    private String error;
    private Object detail;
    private String timestamp = Instant.now().toString();

    public ErrorResponseDto() {
    }

    public ErrorResponseDto(String error, Object detail) {
        this.error = error;
        this.detail = detail;
    }

    public String getError() { return error; }
    public void setError(String error) { this.error = error; }

    public Object getDetail() { return detail; }
    public void setDetail(Object detail) { this.detail = detail; }

    public String getTimestamp() { return timestamp; }
    public void setTimestamp(String timestamp) { this.timestamp = timestamp; }
}
