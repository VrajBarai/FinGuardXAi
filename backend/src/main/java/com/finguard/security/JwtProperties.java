package com.finguard.security;

import org.springframework.boot.context.properties.ConfigurationProperties;

/**
 * Type-safe configuration properties for JWT token generation and verification.
 */
@ConfigurationProperties(prefix = "finguard.security.jwt")
public class JwtProperties {

    /**
     * Secret key for HMAC-SHA256 signature generation.
     * Loaded from environment variable JWT_SECRET.
     */
    private String secret;

    /**
     * Token expiration duration in milliseconds (default 1 hour = 3600000ms).
     */
    private long expirationMs = 3600000L;

    /**
     * Token issuer claim.
     */
    private String issuer = "finguard-xai";

    public String getSecret() {
        return secret;
    }

    public void setSecret(String secret) {
        this.secret = secret;
    }

    public long getExpirationMs() {
        return expirationMs;
    }

    public void setExpirationMs(long expirationMs) {
        this.expirationMs = expirationMs;
    }

    public String getIssuer() {
        return issuer;
    }

    public void setIssuer(String issuer) {
        this.issuer = issuer;
    }
}
