package com.finguard.client;

import com.finguard.dto.request.LimeExplanationRequestDto;
import com.finguard.dto.request.PredictionRequestDto;
import com.finguard.dto.request.ShapExplanationRequestDto;
import com.finguard.dto.response.LimeExplanationResponseDto;
import com.finguard.dto.response.MlServiceHealthDto;
import com.finguard.dto.response.ModelListResponseDto;
import com.finguard.dto.response.PredictionResponseDto;
import com.finguard.dto.response.ShapExplanationResponseDto;

/**
 * Client interface for interacting with the FastAPI ML microservice.
 */
public interface MlServiceClient {

    /**
     * Retrieves health and readiness information from the ML service.
     */
    MlServiceHealthDto checkHealth();

    /**
     * Retrieves the inventory of supported fraud detection models.
     */
    ModelListResponseDto getModels();

    /**
     * Dispatches a transaction prediction request to the ML service.
     */
    PredictionResponseDto predict(PredictionRequestDto request);

    /**
     * Requests a local TreeSHAP feature attribution explanation.
     */
    ShapExplanationResponseDto explainShap(ShapExplanationRequestDto request);

    /**
     * Requests a local LIME surrogate rule explanation.
     */
    LimeExplanationResponseDto explainLime(LimeExplanationRequestDto request);
}
