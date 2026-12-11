package com.finguard.security;

import com.finguard.entity.Role;
import com.finguard.entity.User;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import java.util.UUID;

import static org.junit.jupiter.api.Assertions.*;

class JwtTokenProviderTest {

    private JwtTokenProvider tokenProvider;
    private JwtProperties properties;

    @BeforeEach
    void setUp() {
        properties = new JwtProperties();
        properties.setSecret("super-secret-key-for-unit-testing-finguard-xai-min-256-bits-length!");
        properties.setExpirationMs(10000L); // 10 seconds
        properties.setIssuer("finguard-xai");

        tokenProvider = new JwtTokenProvider(properties);
        tokenProvider.init();
    }

    @Test
    @DisplayName("Generate and validate valid JWT token successfully")
    void testGenerateAndValidateToken_Success() {
        User user = new User("analyst_jane", "jane@example.com", "hash", Role.ANALYST);
        user.setId(UUID.randomUUID());

        String token = tokenProvider.generateToken(user);
        assertNotNull(token);
        assertTrue(tokenProvider.validateToken(token));

        assertEquals("analyst_jane", tokenProvider.getUsernameFromToken(token));
        assertEquals(Role.ANALYST, tokenProvider.getRoleFromToken(token));
        assertEquals(user.getId(), tokenProvider.getUserIdFromToken(token));
    }

    @Test
    @DisplayName("Validate token rejects invalid or tampered token")
    void testValidateToken_RejectsTampered() {
        User user = new User("analyst_jane", "jane@example.com", "hash", Role.ANALYST);
        user.setId(UUID.randomUUID());

        String token = tokenProvider.generateToken(user);
        String tampered = token + "corrupted";

        assertFalse(tokenProvider.validateToken(tampered));
        assertFalse(tokenProvider.validateToken(""));
        assertFalse(tokenProvider.validateToken(null));
        assertFalse(tokenProvider.validateToken("not.a.valid.jwt"));
    }

    @Test
    @DisplayName("Validate token rejects expired token")
    void testValidateToken_RejectsExpired() throws InterruptedException {
        properties.setExpirationMs(50L); // 50ms expiration
        JwtTokenProvider shortLivedProvider = new JwtTokenProvider(properties);
        shortLivedProvider.init();

        User user = new User("analyst_jane", "jane@example.com", "hash", Role.ANALYST);
        user.setId(UUID.randomUUID());

        String token = shortLivedProvider.generateToken(user);
        Thread.sleep(100L); // Wait for expiration

        assertFalse(shortLivedProvider.validateToken(token));
    }
}
