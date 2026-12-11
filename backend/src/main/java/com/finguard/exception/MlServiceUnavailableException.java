package com.finguard.exception;

/**
 * Exception thrown when the upstream ML service is unreachable, refused connection, or timed out.
 */
public class MlServiceUnavailableException extends RuntimeException {

    public MlServiceUnavailableException(String message) {
        super(message);
    }

    public MlServiceUnavailableException(String message, Throwable cause) {
        super(message, cause);
    }
}
