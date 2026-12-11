package com.finguard.exception;

/**
 * Exception thrown when a requested historical transaction analysis is not found.
 */
public class ResourceNotFoundException extends RuntimeException {

    public ResourceNotFoundException(String message) {
        super(message);
    }
}
