package com.finguard.validation;

import com.finguard.dto.request.TransactionFeaturesDto;
import jakarta.validation.ConstraintViolation;
import jakarta.validation.Validation;
import jakarta.validation.Validator;
import jakarta.validation.ValidatorFactory;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

import java.util.Set;

import static org.junit.jupiter.api.Assertions.*;

class TransactionFeaturesValidationTest {

    private static Validator validator;

    @BeforeAll
    static void setUpValidator() {
        ValidatorFactory factory = Validation.buildDefaultValidatorFactory();
        validator = factory.getValidator();
    }

    private TransactionFeaturesDto createValidDto() {
        TransactionFeaturesDto dto = new TransactionFeaturesDto();
        dto.setTime(100.0);
        dto.setAmount(50.0);
        dto.setV1(0.1); dto.setV2(0.2); dto.setV3(0.3); dto.setV4(0.4);
        dto.setV5(0.5); dto.setV6(0.6); dto.setV7(0.7); dto.setV8(0.8);
        dto.setV9(0.9); dto.setV10(1.0); dto.setV11(1.1); dto.setV12(1.2);
        dto.setV13(1.3); dto.setV14(1.4); dto.setV15(1.5); dto.setV16(1.6);
        dto.setV17(1.7); dto.setV18(1.8); dto.setV19(1.9); dto.setV20(2.0);
        dto.setV21(2.1); dto.setV22(2.2); dto.setV23(2.3); dto.setV24(2.4);
        dto.setV25(2.5); dto.setV26(2.6); dto.setV27(2.7); dto.setV28(2.8);
        return dto;
    }

    @Test
    @DisplayName("Valid TransactionFeaturesDto produces zero violations")
    void testValidDto_ZeroViolations() {
        TransactionFeaturesDto dto = createValidDto();
        Set<ConstraintViolation<TransactionFeaturesDto>> violations = validator.validate(dto);
        assertTrue(violations.isEmpty(), "Expected no violations for valid features");
    }

    @Test
    @DisplayName("Missing 'Amount' produces validation violation")
    void testMissingAmount_HasViolation() {
        TransactionFeaturesDto dto = createValidDto();
        dto.setAmount(null);

        Set<ConstraintViolation<TransactionFeaturesDto>> violations = validator.validate(dto);
        assertFalse(violations.isEmpty());
        assertTrue(violations.stream().anyMatch(v -> v.getPropertyPath().toString().equals("amount")));
    }

    @Test
    @DisplayName("Missing 'Time' produces validation violation")
    void testMissingTime_HasViolation() {
        TransactionFeaturesDto dto = createValidDto();
        dto.setTime(null);

        Set<ConstraintViolation<TransactionFeaturesDto>> violations = validator.validate(dto);
        assertFalse(violations.isEmpty());
        assertTrue(violations.stream().anyMatch(v -> v.getPropertyPath().toString().equals("time")));
    }

    @Test
    @DisplayName("Non-finite NaN value produces finiteNumeric violation")
    void testNanValue_HasViolation() {
        TransactionFeaturesDto dto = createValidDto();
        dto.setV14(Double.NaN);

        Set<ConstraintViolation<TransactionFeaturesDto>> violations = validator.validate(dto);
        assertFalse(violations.isEmpty());
        assertTrue(violations.stream().anyMatch(v -> v.getMessage().contains("finite numeric values")));
    }

    @Test
    @DisplayName("Non-finite Infinity value produces finiteNumeric violation")
    void testInfinityValue_HasViolation() {
        TransactionFeaturesDto dto = createValidDto();
        dto.setV4(Double.POSITIVE_INFINITY);

        Set<ConstraintViolation<TransactionFeaturesDto>> violations = validator.validate(dto);
        assertFalse(violations.isEmpty());
        assertTrue(violations.stream().anyMatch(v -> v.getMessage().contains("finite numeric values")));
    }

    @Test
    @DisplayName("Negative Amount produces DecimalMin violation")
    void testNegativeAmount_HasViolation() {
        TransactionFeaturesDto dto = createValidDto();
        dto.setAmount(-25.0);

        Set<ConstraintViolation<TransactionFeaturesDto>> violations = validator.validate(dto);
        assertFalse(violations.isEmpty());
        assertTrue(violations.stream().anyMatch(v -> v.getPropertyPath().toString().equals("amount")));
    }

    @Test
    @DisplayName("Negative Time produces DecimalMin violation")
    void testNegativeTime_HasViolation() {
        TransactionFeaturesDto dto = createValidDto();
        dto.setTime(-5.0);

        Set<ConstraintViolation<TransactionFeaturesDto>> violations = validator.validate(dto);
        assertFalse(violations.isEmpty());
        assertTrue(violations.stream().anyMatch(v -> v.getPropertyPath().toString().equals("time")));
    }
}
