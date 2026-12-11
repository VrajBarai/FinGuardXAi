package com.finguard.entity;

/**
 * Supported user roles in FinGuard-XAI RBAC hierarchy.
 *
 * <ul>
 *   <li>ADMIN: Full system access including user administration, prediction, and history inspection.</li>
 *   <li>ANALYST: Model execution, local TreeSHAP/LIME explanation generation, and audit history inspection.</li>
 *   <li>AUDITOR: Read-only access to transaction history, model catalog, and analysis details.</li>
 * </ul>
 */
public enum Role {
    ADMIN,
    ANALYST,
    AUDITOR
}
