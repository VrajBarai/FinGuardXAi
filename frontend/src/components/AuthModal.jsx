import React, { useState } from 'react';
import { useAuth } from '../context/AuthContext';
import { Shield, Lock, User, Mail, AlertCircle, X, CheckCircle, Key } from 'lucide-react';

export function AuthModal({ isOpen, onClose }) {
  const { login, register, authError, setAuthError } = useAuth();
  const [isRegisterMode, setIsRegisterMode] = useState(false);
  const [username, setUsername] = useState('');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [role, setRole] = useState('ANALYST');
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [localMessage, setLocalMessage] = useState('');

  if (!isOpen) return null;

  const handleSubmit = async (e) => {
    e.preventDefault();
    setAuthError('');
    setLocalMessage('');
    setIsSubmitting(true);

    try {
      if (isRegisterMode) {
        await register(username, email, password, role);
      } else {
        await login(username, password);
      }
      onClose();
    } catch (err) {
      // Error handled by AuthContext
    } finally {
      setIsSubmitting(false);
    }
  };

  // Quick Demo Persona Helper for local research testing
  const handleQuickFill = (persona) => {
    setIsRegisterMode(false);
    if (persona === 'ADMIN') {
      setUsername('admin');
      setPassword('Admin@FinGuard2026!');
    } else if (persona === 'ANALYST') {
      setUsername('analyst_demo');
      setPassword('Analyst@2026!');
    } else if (persona === 'AUDITOR') {
      setUsername('auditor_demo');
      setPassword('Auditor@2026!');
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-slate-950/80 backdrop-blur-sm animate-fade-in">
      <div className="relative w-full max-w-md p-6 bg-slate-900 border border-slate-800 rounded-2xl shadow-2xl">
        <button
          onClick={onClose}
          className="absolute top-4 right-4 text-slate-400 hover:text-white transition-colors"
          aria-label="Close modal"
        >
          <X className="w-5 h-5" />
        </button>

        {/* Modal Header */}
        <div className="flex items-center space-x-3 mb-4">
          <div className="p-2.5 bg-blue-500/10 border border-blue-500/20 rounded-xl text-blue-400">
            <Shield className="w-6 h-6" />
          </div>
          <div>
            <h2 className="text-xl font-bold text-white">
              {isRegisterMode ? 'Create FinGuard Account' : 'FinGuard-XAI Authentication'}
            </h2>
            <p className="text-xs text-slate-400">
              {isRegisterMode ? 'Register with default non-admin role' : 'Sign in with username or email'}
            </p>
          </div>
        </div>

        {/* Back to Sign In Navigation Button for Registration Mode */}
        {isRegisterMode && (
          <div className="mb-4">
            <button
              type="button"
              onClick={() => {
                setIsRegisterMode(false);
                setAuthError('');
              }}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 hover:text-white border border-slate-700 text-xs font-medium transition-all shadow-sm focus:outline-none focus:ring-1 focus:ring-blue-500"
              title="Return to Sign In"
            >
              ← Back to Sign In
            </button>
          </div>
        )}

        {/* Demo Persona Quick Fill Bar (Sign In Mode Only) */}
        {!isRegisterMode && (
          <div className="mb-5 p-3 bg-slate-950/60 border border-slate-800 rounded-xl">
            <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400 mb-2 flex items-center">
              <Key className="w-3.5 h-3.5 mr-1 text-amber-400" />
              Quick Demo Personas (Local Prototype):
            </div>
            <div className="grid grid-cols-3 gap-2">
              <button
                type="button"
                onClick={() => handleQuickFill('ADMIN')}
                className="px-2 py-1.5 text-xs font-medium rounded-lg bg-purple-500/10 text-purple-300 border border-purple-500/20 hover:bg-purple-500/20 transition-all text-center"
              >
                👑 Admin
              </button>
              <button
                type="button"
                onClick={() => handleQuickFill('ANALYST')}
                className="px-2 py-1.5 text-xs font-medium rounded-lg bg-blue-500/10 text-blue-300 border border-blue-500/20 hover:bg-blue-500/20 transition-all text-center"
              >
                🔍 Analyst
              </button>
              <button
                type="button"
                onClick={() => handleQuickFill('AUDITOR')}
                className="px-2 py-1.5 text-xs font-medium rounded-lg bg-emerald-500/10 text-emerald-300 border border-emerald-500/20 hover:bg-emerald-500/20 transition-all text-center"
              >
                📋 Auditor
              </button>
            </div>
          </div>
        )}


        {/* Error Notification */}
        {authError && (
          <div className="mb-4 p-3 bg-rose-500/10 border border-rose-500/20 rounded-xl flex items-start space-x-2 text-rose-300 text-xs">
            <AlertCircle className="w-4 h-4 flex-shrink-0 mt-0.5 text-rose-400" />
            <span>{authError}</span>
          </div>
        )}

        {/* Auth Form */}
        <form onSubmit={handleSubmit} className="space-y-4">
          <div>
            <label className="block text-xs font-medium text-slate-300 mb-1">
              Username {isRegisterMode ? '' : 'or Email'}
            </label>
            <div className="relative">
              <User className="absolute left-3 top-2.5 w-4 h-4 text-slate-500" />
              <input
                type="text"
                required
                value={username}
                onChange={(e) => setUsername(e.target.value)}
                placeholder={isRegisterMode ? 'e.g. analyst_sarah' : 'admin or user@domain.com'}
                className="w-full pl-9 pr-3 py-2 text-sm bg-slate-950 border border-slate-800 rounded-xl text-white placeholder-slate-600 focus:outline-none focus:border-blue-500 transition-colors"
              />
            </div>
          </div>

          {isRegisterMode && (
            <div>
              <label className="block text-xs font-medium text-slate-300 mb-1">Email Address</label>
              <div className="relative">
                <Mail className="absolute left-3 top-2.5 w-4 h-4 text-slate-500" />
                <input
                  type="email"
                  required
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  placeholder="analyst@finguard.local"
                  className="w-full pl-9 pr-3 py-2 text-sm bg-slate-950 border border-slate-800 rounded-xl text-white placeholder-slate-600 focus:outline-none focus:border-blue-500 transition-colors"
                />
              </div>
            </div>
          )}

          <div>
            <label className="block text-xs font-medium text-slate-300 mb-1">Password</label>
            <div className="relative">
              <Lock className="absolute left-3 top-2.5 w-4 h-4 text-slate-500" />
              <input
                type="password"
                required
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder="••••••••••••"
                className="w-full pl-9 pr-3 py-2 text-sm bg-slate-950 border border-slate-800 rounded-xl text-white placeholder-slate-600 focus:outline-none focus:border-blue-500 transition-colors"
              />
            </div>
            {isRegisterMode && (
              <p className="mt-1 text-[11px] text-slate-500">
                Minimum 8 characters with at least one number or special symbol.
              </p>
            )}
          </div>

          {isRegisterMode && (
            <div>
              <label className="block text-xs font-medium text-slate-300 mb-1">Initial Role Request</label>
              <select
                value={role}
                onChange={(e) => setRole(e.target.value)}
                className="w-full px-3 py-2 text-sm bg-slate-950 border border-slate-800 rounded-xl text-white focus:outline-none focus:border-blue-500 transition-colors"
              >
                <option value="ANALYST">ANALYST (Prediction & Explanations)</option>
                <option value="AUDITOR">AUDITOR (Read-Only Audit Logs)</option>
              </select>
              <p className="mt-1 text-[11px] text-slate-500">
                🛡️ ADMIN roles cannot be self-assigned; they must be granted by an administrator.
              </p>
            </div>
          )}

          <button
            type="submit"
            disabled={isSubmitting}
            className="w-full py-2.5 px-4 bg-gradient-to-r from-blue-600 to-indigo-600 hover:from-blue-500 hover:to-indigo-500 text-white font-medium text-sm rounded-xl shadow-lg shadow-blue-500/20 disabled:opacity-50 transition-all flex items-center justify-center space-x-2"
          >
            {isSubmitting ? (
              <span className="flex items-center space-x-2">
                <span className="w-4 h-4 border-2 border-white/20 border-t-white rounded-full animate-spin" />
                <span>Authenticating...</span>
              </span>
            ) : (
              <span>{isRegisterMode ? 'Create Account' : 'Sign In'}</span>
            )}
          </button>
        </form>

        {/* Toggle Mode */}
        <div className="mt-4 pt-4 border-t border-slate-800 text-center text-xs text-slate-400">
          {isRegisterMode ? (
            <span>
              Already have an account?{' '}
              <button
                type="button"
                onClick={() => {
                  setIsRegisterMode(false);
                  setAuthError('');
                }}
                className="text-blue-400 hover:text-blue-300 font-semibold"
              >
                Sign In
              </button>
            </span>
          ) : (
            <span>
              Don't have an account yet?{' '}
              <button
                type="button"
                onClick={() => {
                  setIsRegisterMode(true);
                  setAuthError('');
                }}
                className="text-blue-400 hover:text-blue-300 font-semibold"
              >
                Register
              </button>
            </span>
          )}
        </div>
      </div>
    </div>
  );
}
