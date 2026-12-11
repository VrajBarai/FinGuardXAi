package com.finguard.security;

import org.springframework.boot.context.properties.ConfigurationProperties;

/**
 * Configuration properties for the secure administrator bootstrapping mechanism.
 * Credentials are loaded exclusively via environment variables.
 */
@ConfigurationProperties(prefix = "finguard.security.admin")
public class AdminBootstrapProperties {

    private boolean bootstrapEnabled = true;
    private String username = "admin";
    private String email = "admin@finguard.local";
    private String password;

    public boolean isBootstrapEnabled() {
        return bootstrapEnabled;
    }

    public void setBootstrapEnabled(boolean bootstrapEnabled) {
        this.bootstrapEnabled = bootstrapEnabled;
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
}
