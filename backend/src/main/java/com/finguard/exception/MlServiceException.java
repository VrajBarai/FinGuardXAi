package com.finguard.exception;

import org.springframework.http.HttpStatusCode;

/**
 * Exception thrown when the upstream ML service returns an HTTP 4xx or 5xx response.
 */
public class MlServiceException extends RuntimeException {

    private final HttpStatusCode statusCode;
    private final Object errorBody;

    public MlServiceException(HttpStatusCode statusCode, Object errorBody) {
        super("ML Service responded with HTTP " + statusCode);
        this.statusCode = statusCode;
        this.errorBody = errorBody;
    }

    public HttpStatusCode getStatusCode() {
        return statusCode;
    }

    public Object getErrorBody() {
        return errorBody;
    }
}
