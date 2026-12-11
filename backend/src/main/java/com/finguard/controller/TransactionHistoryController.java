package com.finguard.controller;

import com.finguard.dto.response.PaginatedResponseDto;
import com.finguard.dto.response.TransactionAnalysisResponseDto;
import com.finguard.service.TransactionAnalysisService;
import jakarta.validation.constraints.Max;
import jakarta.validation.constraints.Min;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.data.domain.PageRequest;
import org.springframework.data.domain.Pageable;
import org.springframework.data.domain.Sort;
import org.springframework.format.annotation.DateTimeFormat;
import org.springframework.http.ResponseEntity;
import org.springframework.validation.annotation.Validated;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;

import java.time.Instant;
import java.util.Set;
import java.util.UUID;

/**
 * REST controller for transaction analysis audit history and inspection.
 *
 * Endpoints:
 * - GET /api/transactions       : Paginated, filtered history of fraud predictions.
 * - GET /api/transactions/{id}  : Retrieve a single transaction analysis record by UUID or transaction_id.
 */
@RestController
@RequestMapping("/api/transactions")
@Validated
public class TransactionHistoryController {

    private static final Logger logger = LoggerFactory.getLogger(TransactionHistoryController.class);

    private static final Set<String> ALLOWED_SORT_FIELDS = Set.of(
            "createdat", "analysistimestamp", "fraudprobability", "inferencelatencyms", "transactionid"
    );

    private static final Set<String> ALLOWED_MODELS = Set.of(
            "baseline_xgboost", "catboost", "lightgbm", "mlp"
    );

    private static final Set<String> ALLOWED_VERDICTS = Set.of(
            "FRAUD", "LEGITIMATE"
    );

    private final TransactionAnalysisService transactionAnalysisService;

    public TransactionHistoryController(TransactionAnalysisService transactionAnalysisService) {
        this.transactionAnalysisService = transactionAnalysisService;
    }

    @GetMapping
    public ResponseEntity<PaginatedResponseDto<TransactionAnalysisResponseDto>> getTransactions(
            @RequestParam(required = false) String verdict,
            @RequestParam(required = false) String model,
            @RequestParam(required = false) @DateTimeFormat(iso = DateTimeFormat.ISO.DATE_TIME) Instant from,
            @RequestParam(required = false) @DateTimeFormat(iso = DateTimeFormat.ISO.DATE_TIME) Instant to,
            @RequestParam(defaultValue = "0") @Min(value = 0, message = "Page index must be >= 0") int page,
            @RequestParam(defaultValue = "10") @Min(value = 1, message = "Page size must be >= 1")
            @Max(value = 100, message = "Page size must be <= 100") int size,
            @RequestParam(defaultValue = "createdAt") String sortBy,
            @RequestParam(defaultValue = "desc") String sortDir) {

        logger.debug("Received history request: verdict={}, model={}, page={}, size={}",
                verdict, model, page, size);

        // Validate temporal bounds
        if (from != null && to != null && from.isAfter(to)) {
            throw new IllegalArgumentException("Invalid date range: 'from' timestamp (" + from + ") must be before or equal to 'to' timestamp (" + to + ")");
        }

        // Validate verdict filter
        if (verdict != null && !verdict.isBlank() && !"ALL".equalsIgnoreCase(verdict.trim())) {
            if (!ALLOWED_VERDICTS.contains(verdict.trim().toUpperCase())) {
                throw new IllegalArgumentException("Invalid verdict filter: '" + verdict + "'. Allowed: FRAUD, LEGITIMATE, or ALL");
            }
        }

        // Validate model filter
        if (model != null && !model.isBlank() && !"ALL".equalsIgnoreCase(model.trim())) {
            if (!ALLOWED_MODELS.contains(model.trim().toLowerCase())) {
                throw new IllegalArgumentException("Invalid model filter: '" + model + "'. Allowed: baseline_xgboost, catboost, lightgbm, mlp, or ALL");
            }
        }

        // Validate sort direction
        if (!"asc".equalsIgnoreCase(sortDir) && !"desc".equalsIgnoreCase(sortDir)) {
            throw new IllegalArgumentException("Invalid sort direction: '" + sortDir + "'. Allowed: asc, desc");
        }

        // Sanitize sort property
        String normalizedSort = sortBy.toLowerCase().replace("_", "");
        if (!ALLOWED_SORT_FIELDS.contains(normalizedSort)) {
            throw new IllegalArgumentException("Invalid sort field: '" + sortBy + "'. Allowed: createdAt, analysisTimestamp, fraudProbability, inferenceLatencyMs, transactionId");
        }

        // Map normalized sort name back to entity property name
        String entitySortProperty = switch (normalizedSort) {
            case "analysistimestamp" -> "analysisTimestamp";
            case "fraudprobability" -> "fraudProbability";
            case "inferencelatencyms" -> "inferenceLatencyMs";
            case "transactionid" -> "transactionId";
            default -> "createdAt";
        };

        Sort.Direction direction = "asc".equalsIgnoreCase(sortDir) ? Sort.Direction.ASC : Sort.Direction.DESC;
        Pageable pageable = PageRequest.of(page, size, Sort.by(direction, entitySortProperty));

        PaginatedResponseDto<TransactionAnalysisResponseDto> history =
                transactionAnalysisService.getTransactions(verdict, model, from, to, pageable);

        return ResponseEntity.ok(history);
    }

    @GetMapping("/{id}")
    public ResponseEntity<TransactionAnalysisResponseDto> getTransactionById(@PathVariable String id) {
        logger.debug("Received request for single transaction record: {}", id);

        if (id == null || id.isBlank() || id.length() > 128 || !id.matches("^[a-zA-Z0-9_\\-\\.:]+$")) {
            throw new IllegalArgumentException("Invalid transaction identifier format: '" + id + "'");
        }

        // Check if string is a valid UUID
        try {
            UUID uuid = UUID.fromString(id);
            TransactionAnalysisResponseDto response = transactionAnalysisService.getTransactionById(uuid);
            return ResponseEntity.ok(response);
        } catch (IllegalArgumentException notUuid) {
            // Treat as transactionId lookup (e.g. "tx_1234567")
            TransactionAnalysisResponseDto response = transactionAnalysisService.getTransactionByTransactionId(id);
            return ResponseEntity.ok(response);
        }
    }
}
