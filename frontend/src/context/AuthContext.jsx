import React, { createContext, useContext, useState, useEffect, useCallback } from 'react';
import {
  loginUser,
  registerUser,
  fetchCurrentUser,
  logoutUser,
  getAuthToken,
  setAuthToken,
  onUnauthorized,
} from '../api/client';

const AuthContext = createContext(null);

export function AuthProvider({ children }) {
  const [user, setUser] = useState(null);
  const [token, setToken] = useState(getAuthToken());
  const [isLoading, setIsLoading] = useState(true);
  const [authError, setAuthError] = useState('');

  const logout = useCallback(() => {
    logoutUser();
    setUser(null);
    setToken(null);
    setAuthError('');
  }, []);

  // Listen for 401 unauthorized signals from API client
  useEffect(() => {
    onUnauthorized(() => {
      logout();
      setAuthError('Your session has expired. Please sign in again.');
    });
  }, [logout]);

  // Restore session from token on startup
  useEffect(() => {
    const initializeAuth = async () => {
      const existingToken = getAuthToken();
      if (!existingToken) {
        setIsLoading(false);
        return;
      }

      try {
        const currentUser = await fetchCurrentUser();
        setUser(currentUser);
        setToken(existingToken);
      } catch (err) {
        logout();
      } finally {
        setIsLoading(false);
      }
    };

    initializeAuth();
  }, [logout]);

  const login = async (username, password) => {
    setIsLoading(true);
    setAuthError('');
    try {
      const data = await loginUser({ username, password });
      setUser(data.user);
      setToken(data.token);
      return data.user;
    } catch (err) {
      const msg = err.details?.detail || err.message || 'Login failed';
      setAuthError(msg);
      throw err;
    } finally {
      setIsLoading(false);
    }
  };

  const register = async (username, email, password, role) => {
    setIsLoading(true);
    setAuthError('');
    try {
      const data = await registerUser({ username, email, password, role });
      setUser(data.user);
      setToken(data.token);
      return data.user;
    } catch (err) {
      const msg = err.details?.detail || err.message || 'Registration failed';
      setAuthError(msg);
      throw err;
    } finally {
      setIsLoading(false);
    }
  };

  const role = user?.role || null;
  const isAuthenticated = Boolean(user && token);
  const isAdmin = role === 'ADMIN';
  const isAuditor = role === 'AUDITOR';
  const isAnalyst = role === 'ANALYST';
  const canPredict = isAdmin || isAnalyst;
  const canExplain = isAdmin || isAnalyst;
  const canAudit = Boolean(role);

  return (
    <AuthContext.Provider
      value={{
        user,
        token,
        role,
        isAuthenticated,
        isLoading,
        authError,
        setAuthError,
        login,
        register,
        logout,
        isAdmin,
        isAuditor,
        isAnalyst,
        canPredict,
        canExplain,
        canAudit,
      }}
    >
      {children}
    </AuthContext.Provider>
  );
}

export function useAuth() {
  const context = useContext(AuthContext);
  if (!context) {
    return {
      user: null,
      token: null,
      role: null,
      isAuthenticated: false,
      isLoading: false,
      authError: '',
      setAuthError: () => {},
      login: async () => {},
      register: async () => {},
      logout: () => {},
      isAdmin: false,
      isAuditor: false,
      isAnalyst: false,
      canPredict: false,
      canExplain: false,
      canAudit: false,
    };
  }
  return context;
}
