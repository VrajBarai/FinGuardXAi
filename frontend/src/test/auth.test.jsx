import React from 'react';
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import {
  setAuthToken,
  getAuthToken,
  loginUser,
  registerUser,
  fetchCurrentUser,
  logoutUser,
  onUnauthorized,
} from '../api/client';
import { Header } from '../components/Header';
import { AuthModal } from '../components/AuthModal';
import { ChangePasswordModal } from '../components/ChangePasswordModal';
import { AuthProvider, useAuth } from '../context/AuthContext';
import App from '../App';


describe('Frontend Authentication & RBAC Suite', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    setAuthToken(null);
  });

  describe('API Client Authentication Behavior', () => {
    it('manages token in storage and attaches Bearer header', async () => {
      setAuthToken('test-jwt-token-123');
      expect(getAuthToken()).toBe('test-jwt-token-123');

      global.fetch = vi.fn().mockResolvedValue({
        ok: true,
        json: async () => ({ id: '1', username: 'analyst_bob' }),
      });

      await fetchCurrentUser();

      expect(global.fetch).toHaveBeenCalledWith(
        expect.stringContaining('/api/auth/me'),
        expect.objectContaining({
          headers: expect.objectContaining({
            Authorization: 'Bearer test-jwt-token-123',
          }),
        })
      );
    });

    it('loginUser posts credentials and stores returned token', async () => {
      const mockAuthResponse = {
        token: 'new-jwt-token',
        token_type: 'Bearer',
        user: { id: 'uuid-1', username: 'analyst_jane', role: 'ANALYST' },
      };

      global.fetch = vi.fn().mockResolvedValue({
        ok: true,
        json: async () => mockAuthResponse,
      });

      const res = await loginUser({ username: 'analyst_jane', password: 'Password123!' });
      expect(res.token).toBe('new-jwt-token');
      expect(getAuthToken()).toBe('new-jwt-token');
    });

    it('registerUser sends registration payload and stores returned token', async () => {
      const mockAuthResponse = {
        token: 'registered-jwt-token',
        user: { id: 'uuid-2', username: 'new_analyst', role: 'ANALYST' },
      };

      global.fetch = vi.fn().mockResolvedValue({
        ok: true,
        json: async () => mockAuthResponse,
      });

      const res = await registerUser({
        username: 'new_analyst',
        email: 'new@example.com',
        password: 'Password123!',
        role: 'ANALYST',
      });

      expect(res.token).toBe('registered-jwt-token');
      expect(getAuthToken()).toBe('registered-jwt-token');
    });

    it('logoutUser clears token from storage', () => {
      setAuthToken('active-token');
      expect(getAuthToken()).toBe('active-token');

      logoutUser();
      expect(getAuthToken()).toBeNull();
    });

    it('triggers onUnauthorized callback on 401 response', async () => {
      const unauthorizedCb = vi.fn();
      onUnauthorized(unauthorizedCb);

      global.fetch = vi.fn().mockResolvedValue({
        ok: false,
        status: 401,
        statusText: 'Unauthorized',
        json: async () => ({ error: 'Unauthorized', detail: 'Token expired' }),
      });

      await expect(fetchCurrentUser()).rejects.toThrow();
      expect(unauthorizedCb).toHaveBeenCalled();
    });
  });

  describe('Header Component Role Indicators', () => {
    it('displays Sign In button when user is unauthenticated', () => {
      render(<Header health={{ status: 'UP' }} isHealthLoading={false} />);
      expect(screen.getByText('Sign In')).toBeDefined();
    });

    it('displays username, role pill, and Admin button for ADMIN user', async () => {
      // Wrapper providing mock authenticated ADMIN context
      function TestWrapper() {
        return (
          <AuthProvider>
            <Header health={{ status: 'UP' }} isHealthLoading={false} />
          </AuthProvider>
        );
      }

      // Pre-seed token & mock me call
      setAuthToken('admin-token');
      global.fetch = vi.fn().mockResolvedValue({
        ok: true,
        json: async () => ({ id: 'admin-id', username: 'system_admin', role: 'ADMIN', enabled: true }),
      });

      render(<TestWrapper />);

      await waitFor(() => {
        expect(screen.getByText('system_admin')).toBeDefined();
        expect(screen.getByText('ADMIN')).toBeDefined();
        expect(screen.getByText('Admin')).toBeDefined(); // Admin console button
        expect(screen.getByText('Password')).toBeDefined(); // Password button
      });
    });
  });

  describe('AuthModal Interactions', () => {
    it('fills demo credentials when Quick Demo button is clicked', () => {
      render(
        <AuthProvider>
          <AuthModal isOpen={true} onClose={() => {}} />
        </AuthProvider>
      );

      const auditorPresetBtn = screen.getByText(/Auditor/i);
      fireEvent.click(auditorPresetBtn);

      const usernameInput = screen.getByPlaceholderText(/admin or user@domain.com/i);
      expect(usernameInput.value).toBe('auditor_demo');
    });

    it('toggles between Sign In and Register forms', () => {
      render(
        <AuthProvider>
          <AuthModal isOpen={true} onClose={() => {}} />
        </AuthProvider>
      );

      expect(screen.getByText('FinGuard-XAI Authentication')).toBeDefined();

      const registerToggleBtn = screen.getByText('Register');
      fireEvent.click(registerToggleBtn);

      expect(screen.getByText('Create FinGuard Account')).toBeDefined();
      expect(screen.getByPlaceholderText('analyst@finguard.local')).toBeDefined();
    });

    it('opens Register mode and returns to Sign In via "← Back to Sign In" button', () => {
      render(
        <AuthProvider>
          <AuthModal isOpen={true} onClose={() => {}} />
        </AuthProvider>
      );

      // Initially in Sign In mode
      expect(screen.getByText('FinGuard-XAI Authentication')).toBeDefined();

      // Click Register to navigate to Register mode
      const registerToggleBtn = screen.getByText('Register');
      fireEvent.click(registerToggleBtn);

      // Verify on Register screen
      expect(screen.getByText('Create FinGuard Account')).toBeDefined();

      // Verify "← Back to Sign In" button is visible
      const backBtn = screen.getByText('← Back to Sign In');
      expect(backBtn).toBeDefined();

      // Click "← Back to Sign In"
      fireEvent.click(backBtn);

      // Verify returned to Sign In screen without page reload
      expect(screen.getByText('FinGuard-XAI Authentication')).toBeDefined();
      expect(screen.getByPlaceholderText(/admin or user@domain.com/i)).toBeDefined();
    });

    it('ensures bottom "Sign In" link on Register screen also returns to Sign In', () => {
      render(
        <AuthProvider>
          <AuthModal isOpen={true} onClose={() => {}} />
        </AuthProvider>
      );

      // Navigate to Register
      fireEvent.click(screen.getByText('Register'));
      expect(screen.getByText('Create FinGuard Account')).toBeDefined();

      // Click bottom "Sign In" link
      const bottomSignInBtn = screen.getByRole('button', { name: 'Sign In' });
      fireEvent.click(bottomSignInBtn);

      // Verify returned to Sign In mode
      expect(screen.getByText('FinGuard-XAI Authentication')).toBeDefined();
    });
  });


  describe('ChangePasswordModal Interactions', () => {
    it('renders ChangePasswordModal when open', () => {
      render(
        <AuthProvider>
          <ChangePasswordModal isOpen={true} onClose={() => {}} />
        </AuthProvider>
      );

      expect(screen.getByText('Change Password')).toBeDefined();
      expect(screen.getByPlaceholderText('Enter existing password')).toBeDefined();
      expect(screen.getByPlaceholderText('Min 8 characters, with digit/symbol')).toBeDefined();
      expect(screen.getByPlaceholderText('Re-enter new password')).toBeDefined();
    });

    it('displays error if new password is too short', () => {
      render(
        <AuthProvider>
          <ChangePasswordModal isOpen={true} onClose={() => {}} />
        </AuthProvider>
      );

      const currentPass = screen.getByPlaceholderText('Enter existing password');
      const newPass = screen.getByPlaceholderText('Min 8 characters, with digit/symbol');
      const confirmPass = screen.getByPlaceholderText('Re-enter new password');
      const submitBtn = screen.getByText('Update Password');

      fireEvent.change(currentPass, { target: { value: 'OldPass123!' } });
      fireEvent.change(newPass, { target: { value: 'short' } });
      fireEvent.change(confirmPass, { target: { value: 'short' } });
      fireEvent.click(submitBtn);

      expect(screen.getByText(/New password must be at least 8 characters long/i)).toBeDefined();
    });
  });

  describe('Regression Suite: Login Flow and Post-Login Dashboard Rendering', () => {
    it('handles successful login via AuthModal, stores token, and closes modal', async () => {
      const mockClose = vi.fn();
      global.fetch = vi.fn().mockImplementation((url) => {
        if (url.includes('/api/auth/login')) {
          return Promise.resolve({
            ok: true,
            json: async () => ({
              token: 'jwt-analyst-token',
              token_type: 'Bearer',
              user: { id: 'u-1', username: 'analyst_demo', role: 'ANALYST', enabled: true },
            }),
          });
        }
        return Promise.resolve({ ok: true, json: async () => ({}) });
      });

      render(
        <AuthProvider>
          <AuthModal isOpen={true} onClose={mockClose} />
        </AuthProvider>
      );

      fireEvent.change(screen.getByPlaceholderText(/admin or user@domain.com/i), {
        target: { value: 'analyst_demo' },
      });
      fireEvent.change(screen.getByPlaceholderText('••••••••••••'), {
        target: { value: 'Analyst@2026!' },
      });

      const submitBtn = screen.getByRole('button', { name: 'Sign In' });
      fireEvent.click(submitBtn);

      await waitFor(() => {
        expect(getAuthToken()).toBe('jwt-analyst-token');
        expect(mockClose).toHaveBeenCalled();
      });
    });

    it('handles failed login with error message and keeps modal open', async () => {
      const mockClose = vi.fn();
      global.fetch = vi.fn().mockImplementation((url) => {
        if (url.includes('/api/auth/login')) {
          return Promise.resolve({
            ok: false,
            status: 401,
            json: async () => ({ error: 'Unauthorized', message: 'Invalid username or password' }),
          });
        }
        return Promise.resolve({ ok: true, json: async () => ({}) });
      });

      render(
        <AuthProvider>
          <AuthModal isOpen={true} onClose={mockClose} />
        </AuthProvider>
      );

      fireEvent.change(screen.getByPlaceholderText(/admin or user@domain.com/i), {
        target: { value: 'wrong_user' },
      });
      fireEvent.change(screen.getByPlaceholderText('••••••••••••'), {
        target: { value: 'WrongPass!' },
      });

      const submitBtn = screen.getByRole('button', { name: 'Sign In' });
      fireEvent.click(submitBtn);

      await waitFor(() => {
        expect(screen.getByText(/Invalid username or password/i)).toBeDefined();
        expect(mockClose).not.toHaveBeenCalled();
        expect(getAuthToken()).toBeNull();
      });
    });

    it('renders entire App dashboard smoothly post-login for ANALYST without blank screen or errors', async () => {
      setAuthToken('valid-analyst-token');

      global.fetch = vi.fn().mockImplementation((url) => {
        if (url.includes('/api/auth/me')) {
          return Promise.resolve({
            ok: true,
            json: async () => ({ id: 'u-1', username: 'analyst_user', role: 'ANALYST', enabled: true }),
          });
        }
        if (url.includes('/api/health')) {
          return Promise.resolve({
            ok: true,
            json: async () => ({ status: 'UP', ml_service: { status: 'UP', details: { models_loaded: 4 } } }),
          });
        }
        if (url.includes('/api/models')) {
          return Promise.resolve({
            ok: true,
            json: async () => ({
              models: [
                {
                  id: 'baseline_xgboost',
                  name: 'Baseline XGBoost',
                  architecture: 'Histogram GBDT',
                  default_threshold: 0.5,
                  optimal_threshold: 0.1725,
                  supported_explainers: ['shap', 'lime'],
                  is_default: true,
                },
              ],
              default_model: 'baseline_xgboost',
            }),
          });
        }
        if (url.includes('/api/history') || url.includes('/api/transactions')) {
          return Promise.resolve({
            ok: true,
            json: async () => ({ items: [], total_items: 0, total_pages: 0, current_page: 0 }),
          });
        }
        return Promise.resolve({ ok: true, json: async () => ({}) });
      });

      render(
        <AuthProvider>
          <App />
        </AuthProvider>
      );

      // Verify dashboard elements render after login without throwing
      await waitFor(() => {
        expect(screen.getByText('analyst_user')).toBeDefined();
        expect(screen.getByText('ANALYST')).toBeDefined();
        expect(screen.getByText('Password')).toBeDefined();
        expect(screen.getByText('Logout')).toBeDefined();
        expect(screen.getAllByText('Baseline XGBoost').length).toBeGreaterThan(0);
      });

      // Verify Guest Preview mode banner is NOT rendered
      expect(screen.queryByText('Guest Preview Mode')).toBeNull();
    });

    it('renders role-aware features for AUDITOR user (read-only banner, audit history)', async () => {
      setAuthToken('valid-auditor-token');

      global.fetch = vi.fn().mockImplementation((url) => {
        if (url.includes('/api/auth/me')) {
          return Promise.resolve({
            ok: true,
            json: async () => ({ id: 'u-2', username: 'compliance_auditor', role: 'AUDITOR', enabled: true }),
          });
        }
        if (url.includes('/api/health')) {
          return Promise.resolve({
            ok: true,
            json: async () => ({ status: 'UP', ml_service: { status: 'UP' } }),
          });
        }
        if (url.includes('/api/models')) {
          return Promise.resolve({
            ok: true,
            json: async () => ({
              models: [
                {
                  id: 'baseline_xgboost',
                  name: 'Baseline XGBoost',
                  architecture: 'Histogram GBDT',
                  default_threshold: 0.5,
                  optimal_threshold: 0.1725,
                  supported_explainers: ['shap', 'lime'],
                  is_default: true,
                },
              ],
              default_model: 'baseline_xgboost',
            }),
          });
        }
        if (url.includes('/api/history') || url.includes('/api/transactions')) {
          return Promise.resolve({
            ok: true,
            json: async () => ({ items: [], total_items: 0, total_pages: 0, current_page: 0 }),
          });
        }
        return Promise.resolve({ ok: true, json: async () => ({}) });
      });

      render(
        <AuthProvider>
          <App />
        </AuthProvider>
      );

      await waitFor(() => {
        expect(screen.getByText('compliance_auditor')).toBeDefined();
        expect(screen.getAllByText('AUDITOR').length).toBeGreaterThan(0);
        expect(screen.getByText(/Auditor Governance Mode/i)).toBeDefined();
      });
    });

    it('handles expired token gracefully without crashing the UI', async () => {
      setAuthToken('expired-token');

      global.fetch = vi.fn().mockImplementation((url) => {
        if (url.includes('/api/auth/me')) {
          return Promise.resolve({
            ok: false,
            status: 401,
            json: async () => ({ error: 'Unauthorized', message: 'Token has expired' }),
          });
        }
        if (url.includes('/api/health')) {
          return Promise.resolve({
            ok: true,
            json: async () => ({ status: 'UP', ml_service: { status: 'UP' } }),
          });
        }
        if (url.includes('/api/models')) {
          return Promise.resolve({
            ok: true,
            json: async () => ({ models: [], default_model: null }),
          });
        }
        return Promise.resolve({ ok: true, json: async () => ({}) });
      });

      render(
        <AuthProvider>
          <App />
        </AuthProvider>
      );

      // Should fall back to guest preview mode without crashing
      await waitFor(() => {
        expect(screen.getByText('Guest Preview Mode')).toBeDefined();
        expect(screen.getByText('Sign In / Register')).toBeDefined();
      });
    });
  });
});

