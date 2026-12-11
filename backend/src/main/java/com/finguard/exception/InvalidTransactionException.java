package com.finguard.exception;

/**
 * Exception thrown when transaction features fail domain or schema validation.
 */
public class InvalidTransactionException extends RuntimeException {

    public InvalidTransactionException(String message) {
        super(message);
    }
}
