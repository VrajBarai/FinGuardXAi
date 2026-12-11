package com.finguard.client;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.finguard.config.MlServiceProperties;
import com.finguard.dto.request.LimeExplanationRequestDto;
import com.finguard.dto.request.PredictionRequestDto;
import com.finguard.dto.request.ShapExplanationRequestDto;
import com.finguard.dto.response.LimeExplanationResponseDto;
import com.finguard.dto.response.MlServiceHealthDto;
import com.finguard.dto.response.ModelListResponseDto;
import com.finguard.dto.response.PredictionResponseDto;
import com.finguard.dto.response.ShapExplanationResponseDto;
import com.finguard.exception.MlServiceException;
import com.finguard.exception.MlServiceUnavailableException;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Qualifier;
import org.springframework.http.MediaType;
import org.springframework.stereotype.Service;
import org.springframework.web.client.ResourceAccessException;
import org.springframework.web.client.RestClient;
import org.springframework.web.client.RestClientResponseException;

/**
 * Production implementation of MlServiceClient utilizing Spring RestClient.
 */
@Service
public class MlServiceClientImpl implements MlServiceClient {

    private static final Logger logger = LoggerFactory.getLogger(MlServiceClientImpl.class);

    private final RestClient restClient;
    private final RestClient limeRestClient;
    private final MlServiceProperties properties;
    private final ObjectMapper objectMapper;

    public MlServiceClientImpl(
            @Qualifier("mlServiceRestClient") RestClient restClient,
            @Qualifier("limeRestClient") RestClient limeRestClient,
            MlServiceProperties properties,
            ObjectMapper objectMapper) {
        this.restClient = restClient;
        this.limeRestClient = limeRestClient;
        this.properties = properties;
        this.objectMapper = objectMapper;
    }

    @Override
    public MlServiceHealthDto checkHealth() {
        logger.debug("Querying ML service health at {}/health", properties.getBaseUrl());
        try {
            return restClient.get()
                    .uri("/health")
                    .accept(MediaType.APPLICATION_JSON)
                    .retrieve()
                    .body(MlServiceHealthDto.class);
        } catch (ResourceAccessException ex) {
            logger.warn("ML Service health check failed: unreachable at {}", properties.getBaseUrl());
            throw new MlServiceUnavailableException("ML service is unreachable at " + properties.getBaseUrl(), ex);
        } catch (RestClientResponseException ex) {
            logger.warn("ML Service health check returned HTTP {}", ex.getStatusCode());
            throw new MlServiceException(ex.getStatusCode(), parseErrorBody(ex));
        }
    }

    @Override
    public ModelListResponseDto getModels() {
        logger.debug("Fetching model catalog from ML service at {}/models", properties.getBaseUrl());
        try {
            return restClient.get()
                    .uri("/models")
                    .accept(MediaType.APPLICATION_JSON)
                    .retrieve()
                    .body(ModelListResponseDto.class);
        } catch (ResourceAccessException ex) {
            logger.error("Failed to connect to ML service at {}: {}", properties.getBaseUrl(), ex.getMessage());
            throw new MlServiceUnavailableException("ML inference service is unreachable or timed out.", ex);
        } catch (RestClientResponseException ex) {
            logger.warn("ML service returned HTTP {} when retrieving models", ex.getStatusCode());
            throw new MlServiceException(ex.getStatusCode(), parseErrorBody(ex));
        }
    }

    @Override
    public PredictionResponseDto predict(PredictionRequestDto request) {
        logger.info("Forwarding prediction request (transactionId: {}, model: {}) to ML service",
                request.getTransactionId(), request.getModelName());
        try {
            return restClient.post()
                    .uri("/predict")
                    .contentType(MediaType.APPLICATION_JSON)
                    .accept(MediaType.APPLICATION_JSON)
                    .body(request)
                    .retrieve()
                    .body(PredictionResponseDto.class);
        } catch (ResourceAccessException ex) {
            logger.error("ML service connection/timeout failure for predict request: {}", ex.getMessage());
            throw new MlServiceUnavailableException("ML inference service is unreachable or timed out.", ex);
        } catch (RestClientResponseException ex) {
            logger.warn("ML service returned HTTP {} for predict request", ex.getStatusCode());
            throw new MlServiceException(ex.getStatusCode(), parseErrorBody(ex));
        }
    }

    @Override
    public ShapExplanationResponseDto explainShap(ShapExplanationRequestDto request) {
        logger.info("Forwarding TreeSHAP explanation request (transactionId: {}, model: {}) to ML service",
                request.getTransactionId(), request.getModelName());
        try {
            return restClient.post()
                    .uri("/explain/shap")
                    .contentType(MediaType.APPLICATION_JSON)
                    .accept(MediaType.APPLICATION_JSON)
                    .body(request)
                    .retrieve()
                    .body(ShapExplanationResponseDto.class);
        } catch (ResourceAccessException ex) {
            logger.error("ML service connection/timeout failure for SHAP explanation request: {}", ex.getMessage());
            throw new MlServiceUnavailableException("ML inference service is unreachable or timed out.", ex);
        } catch (RestClientResponseException ex) {
            logger.warn("ML service returned HTTP {} for SHAP explanation request", ex.getStatusCode());
            throw new MlServiceException(ex.getStatusCode(), parseErrorBody(ex));
        }
    }

    @Override
    public LimeExplanationResponseDto explainLime(LimeExplanationRequestDto request) {
        logger.info("Forwarding LIME explanation request (transactionId: {}, model: {}, samples: {}) to ML service",
                request.getTransactionId(), request.getModelName(), request.getNumSamples());
        try {
            // Uses limeRestClient with extended read timeout for perturbation iterations
            return limeRestClient.post()
                    .uri("/explain/lime")
                    .contentType(MediaType.APPLICATION_JSON)
                    .accept(MediaType.APPLICATION_JSON)
                    .body(request)
                    .retrieve()
                    .body(LimeExplanationResponseDto.class);
        } catch (ResourceAccessException ex) {
            logger.error("ML service connection/timeout failure for LIME explanation request: {}", ex.getMessage());
            throw new MlServiceUnavailableException("ML inference service timed out during LIME computation.", ex);
        } catch (RestClientResponseException ex) {
            logger.warn("ML service returned HTTP {} for LIME explanation request", ex.getStatusCode());
            throw new MlServiceException(ex.getStatusCode(), parseErrorBody(ex));
        }
    }

    private Object parseErrorBody(RestClientResponseException ex) {
        try {
            String raw = ex.getResponseBodyAsString();
            if (raw != null && !raw.isBlank()) {
                return objectMapper.readValue(raw, Object.class);
            }
        } catch (Exception ignored) {
        }
        return ex.getStatusText();
    }
}
