package com.finguard.security;

import com.finguard.entity.Role;
import com.finguard.entity.User;
import com.finguard.repository.UserRepository;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.boot.ApplicationArguments;
import org.springframework.boot.ApplicationRunner;
import org.springframework.security.crypto.password.PasswordEncoder;
import org.springframework.stereotype.Component;

import java.security.SecureRandom;

/**
 * Startup bootstrap runner creating an initial administrator account if none exists.
 * Does not overwrite existing administrator accounts.
 * Sensitive password credentials are sourced from environment variables.
 */
@Component
public class AdminBootstrapRunner implements ApplicationRunner {

    private static final Logger logger = LoggerFactory.getLogger(AdminBootstrapRunner.class);
    private static final String CHARACTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789!@#$%^&*";

    private final UserRepository userRepository;
    private final PasswordEncoder passwordEncoder;
    private final AdminBootstrapProperties bootstrapProperties;

    public AdminBootstrapRunner(UserRepository userRepository,
                                PasswordEncoder passwordEncoder,
                                AdminBootstrapProperties bootstrapProperties) {
        this.userRepository = userRepository;
        this.passwordEncoder = passwordEncoder;
        this.bootstrapProperties = bootstrapProperties;
    }

    @Override
    public void run(ApplicationArguments args) {
        if (!bootstrapProperties.isBootstrapEnabled()) {
            logger.info("Administrator bootstrapping is disabled via configuration.");
            return;
        }

        String username = bootstrapProperties.getUsername();
        String email = bootstrapProperties.getEmail();

        if (userRepository.countByRole(Role.ADMIN) > 0 ||
                userRepository.existsByUsernameIgnoreCase(username) ||
                userRepository.existsByEmailIgnoreCase(email)) {
            logger.debug("Administrator or bootstrap account already exists. Skipping bootstrap to preserve existing credentials.");
            return;
        }

        String rawPassword = bootstrapProperties.getPassword();
        boolean generated = false;

        if (rawPassword == null || rawPassword.isBlank()) {
            rawPassword = generateSecurePassword(16);
            generated = true;
        }

        User admin = new User(
                username,
                email,
                passwordEncoder.encode(rawPassword),
                Role.ADMIN
        );
        userRepository.save(admin);

        if (generated) {
            logger.info("================================================================================");
            logger.info("FinGuard-XAI Initial Administrator Bootstrapped:");
            logger.info("Username: {}", username);
            logger.info("Email:    {}", email);
            logger.info("Password: {} (Auto-generated; set ADMIN_PASSWORD to customize)", rawPassword);
            logger.info("================================================================================");
        } else {
            logger.info("Administrator account '{}' initialized successfully from environment configuration.", username);
        }
    }

    private String generateSecurePassword(int length) {
        SecureRandom random = new SecureRandom();
        StringBuilder sb = new StringBuilder(length);
        for (int i = 0; i < length; i++) {
            sb.append(CHARACTERS.charAt(random.nextInt(CHARACTERS.length())));
        }
        return sb.toString();
    }
}
