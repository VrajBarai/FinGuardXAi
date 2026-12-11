package com.finguard;

import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.test.context.ActiveProfiles;

@SpringBootTest
@ActiveProfiles("test")
class FinGuardBackendApplicationTests {

    @Test
    @DisplayName("Spring ApplicationContext loads successfully")
    void contextLoads() {
    }
}
