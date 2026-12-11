package com.finguard.security;

import com.finguard.entity.Role;
import com.finguard.entity.User;
import com.finguard.repository.UserRepository;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;
import org.mockito.Mock;
import org.mockito.junit.jupiter.MockitoExtension;
import org.springframework.boot.ApplicationArguments;
import org.springframework.security.crypto.password.PasswordEncoder;

import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.*;

@ExtendWith(MockitoExtension.class)
class AdminBootstrapRunnerTest {

    @Mock
    private UserRepository userRepository;

    @Mock
    private PasswordEncoder passwordEncoder;

    @Mock
    private ApplicationArguments args;

    private AdminBootstrapProperties properties;
    private AdminBootstrapRunner runner;

    @BeforeEach
    void setUp() {
        properties = new AdminBootstrapProperties();
        properties.setBootstrapEnabled(true);
        properties.setUsername("admin");
        properties.setEmail("admin@finguard.local");
        properties.setPassword("AdminPass123!");

        runner = new AdminBootstrapRunner(userRepository, passwordEncoder, properties);
    }

    @Test
    @DisplayName("Admin bootstrap skips and never resets password if an administrator already exists")
    void testBootstrap_SkipsWhenAdminExists() {
        when(userRepository.countByRole(Role.ADMIN)).thenReturn(1L);

        runner.run(args);

        verify(userRepository, never()).save(any(User.class));
        verify(passwordEncoder, never()).encode(any());
    }

    @Test
    @DisplayName("Admin bootstrap skips if user with configured username already exists")
    void testBootstrap_SkipsWhenConfiguredUsernameExists() {
        when(userRepository.countByRole(Role.ADMIN)).thenReturn(0L);
        when(userRepository.existsByUsernameIgnoreCase("admin")).thenReturn(true);

        runner.run(args);

        verify(userRepository, never()).save(any(User.class));
        verify(passwordEncoder, never()).encode(any());
    }

    @Test
    @DisplayName("Admin bootstrap initializes administrator only when no admin or username exists")
    void testBootstrap_InitializesWhenNoneExists() {
        when(userRepository.countByRole(Role.ADMIN)).thenReturn(0L);
        when(userRepository.existsByUsernameIgnoreCase("admin")).thenReturn(false);
        when(userRepository.existsByEmailIgnoreCase("admin@finguard.local")).thenReturn(false);
        when(passwordEncoder.encode("AdminPass123!")).thenReturn("encoded_hash");

        runner.run(args);

        verify(userRepository, times(1)).save(any(User.class));
    }
}
