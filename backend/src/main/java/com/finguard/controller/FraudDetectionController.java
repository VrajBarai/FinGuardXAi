package com.finguard.controller;

import com.finguard.client.MlServiceClient;
import com.finguard.dto.request.LimeExplanationRequestDto;
import com.finguard.dto.request.PredictionRequestDto;
import com.finguard.dto.request.ShapExplanationRequestDto;
import com.finguard.dto.response.LimeExplanationResponseDto;
import com.finguard.dto.response.ModelListResponseDto;
import com.finguard.dto.response.PredictionResponseDto;
import com.finguard.dto.response.ShapExplanationResponseDto;
import jakarta.validation.Valid;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

/**
 * REST controller for transaction fraud prediction and explainability orchestration.
 *
 * Endpoints:
 * - GET  /api/models        : Retrieve catalog of supported ML models from FastAPI.
 * - POST /api/predict       : Validate transaction and forward for fraud inference.
 * - POST /api/explain/shap  : Request local TreeSHAP feature attributions and margin verification.
 * - POST /api/explain/lime  : Request local LIME surrogate explanation with safety limits.
 */
@RestController
@RequestMapping("/api")
public class FraudDetectionController {

    private static final Logger logger = LoggerFactory.getLogger(FraudDetectionController.class);

    private final MlServiceClient mlServiceClient;
    private final com.finguard.service.TransactionAnalysisService transactionAnalysisService;

    public FraudDetectionController(
            MlServiceClient mlServiceClient,
            com.finguard.service.TransactionAnalysisService transactionAnalysisService) {
        this.mlServiceClient = mlServiceClient;
        this.transactionAnalysisService = transactionAnalysisService;
    }

    @GetMapping("/models")
    public ResponseEntity<ModelListResponseDto> getModels() {
        logger.debug("Received request for model catalog");
        ModelListResponseDto response = mlServiceClient.getModels();
        return ResponseEntity.ok(response);
    }

    @PostMapping("/predict")
    public ResponseEntity<PredictionResponseDto> predict(
            @Valid @RequestBody PredictionRequestDto request) {
        logger.debug("Received prediction request for transaction: {}", request.getTransactionId());
        PredictionResponseDto response = mlServiceClient.predict(request);
        transactionAnalysisService.recordPrediction(request, response);
        return ResponseEntity.ok(response);
    }

    @PostMapping("/explain/shap")
    public ResponseEntity<ShapExplanationResponseDto> explainShap(
            @Valid @RequestBody ShapExplanationRequestDto request) {
        logger.debug("Received TreeSHAP explanation request for transaction: {}", request.getTransactionId());
        ShapExplanationResponseDto response = mlServiceClient.explainShap(request);
        return ResponseEntity.ok(response);
    }

    @PostMapping("/explain/lime")
    public ResponseEntity<LimeExplanationResponseDto> explainLime(
            @Valid @RequestBody LimeExplanationRequestDto request) {
        logger.debug("Received LIME explanation request for transaction: {}", request.getTransactionId());
        LimeExplanationResponseDto response = mlServiceClient.explainLime(request);
        return ResponseEntity.ok(response);
    }
}
