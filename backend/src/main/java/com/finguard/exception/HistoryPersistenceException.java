package com.finguard.exception;

/**
 * Exception thrown when saving transaction analysis history to PostgreSQL fails.
 *
 * <p><strong>Persistence Failure Policy:</strong></p>
 * FinGuard-XAI enforces transactional audit integrity. An ML prediction cannot appear
 * successful to the caller if its audit record fails to persist to PostgreSQL.
 */
public class HistoryPersistenceException extends RuntimeException {

    public HistoryPersistenceException(String message, Throwable cause) {
        super(message, cause);
    }

    public HistoryPersistenceException(String message) {
        super(message);
    }
}
