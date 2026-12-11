package com.finguard.repository;

import com.finguard.entity.TransactionAnalysis;
import org.springframework.data.jpa.domain.Specification;

import java.time.Instant;

/**
 * Reusable JPA Specifications for filtering transaction analyses.
 */
public final class TransactionAnalysisSpecifications {

    private TransactionAnalysisSpecifications() {
    }

    public static Specification<TransactionAnalysis> withVerdict(String verdict) {
        return (root, query, cb) -> {
            if (verdict == null || verdict.isBlank()) {
                return cb.conjunction();
            }
            return cb.equal(cb.upper(root.get("verdict")), verdict.trim().toUpperCase());
        };
    }

    public static Specification<TransactionAnalysis> withModelName(String modelName) {
        return (root, query, cb) -> {
            if (modelName == null || modelName.isBlank()) {
                return cb.conjunction();
            }
            return cb.equal(cb.lower(root.get("modelName")), modelName.trim().toLowerCase());
        };
    }

    public static Specification<TransactionAnalysis> createdBetween(Instant from, Instant to) {
        return (root, query, cb) -> {
            if (from == null && to == null) {
                return cb.conjunction();
            }
            if (from != null && to != null) {
                return cb.between(root.get("createdAt"), from, to);
            }
            if (from != null) {
                return cb.greaterThanOrEqualTo(root.get("createdAt"), from);
            }
            return cb.lessThanOrEqualTo(root.get("createdAt"), to);
        };
    }
}
