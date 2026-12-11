import React from 'react';
import { ShieldCheck, RefreshCw, AlertCircle, Server, Cpu, User, LogIn, LogOut, Settings, KeyRound } from 'lucide-react';
import { useAuth } from '../context/AuthContext';

export function Header({
  health,
  isHealthLoading,
  onRefreshHealth,
  healthError,
  onOpenAuthModal,
  onOpenAdminPanel,
  onOpenChangePassword,
}) {
  const { user, isAuthenticated, logout, isAdmin, role } = useAuth();
  const backendUp = health?.status === 'UP';
  const mlUp = health?.ml_service?.status === 'UP';
  const mlDetails = health?.ml_service?.details;

  const getRoleBadgeStyle = (userRole) => {
    switch (userRole) {
      case 'ADMIN':
        return 'bg-purple-500/10 text-purple-300 border-purple-500/30';
      case 'AUDITOR':
        return 'bg-emerald-500/10 text-emerald-300 border-emerald-500/30';
      case 'ANALYST':
      default:
        return 'bg-blue-500/10 text-blue-300 border-blue-500/30';
    }
  };

  return (
    <header className="border-b border-slate-800 bg-[#0d1322]/90 backdrop-blur sticky top-0 z-40">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-3.5">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-3">
          {/* Brand Branding */}
          <div className="flex items-center gap-3">
            <div className="p-2.5 rounded-xl bg-gradient-to-br from-cyan-500/20 to-blue-600/20 border border-cyan-500/40 text-cyan-400 shadow-sm">
              <ShieldCheck className="w-6 h-6 text-cyan-400" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-xl font-bold tracking-tight text-white flex items-center gap-2">
                  FinGuard<span className="text-cyan-400">-XAI</span>
                </h1>
                <span className="text-xs px-2 py-0.5 rounded-full font-mono font-medium bg-slate-800 text-slate-300 border border-slate-700">
                  v0.1.0 Research
                </span>
              </div>
              <p className="text-xs text-slate-400">
                Explainable Credit Card Fraud Detection • Hybrid Resampling & Gradient Boosting
              </p>
            </div>
          </div>

          {/* Right Section: System Diagnostics & Authentication Actions */}
          <div className="flex flex-wrap items-center gap-2.5 self-start lg:self-center">
            {/* Backend Health Badge */}
            <div
              className={`flex items-center gap-2 px-3 py-1.5 rounded-lg border text-xs font-medium transition-colors ${
                backendUp
                  ? 'bg-emerald-950/40 border-emerald-800/60 text-emerald-300'
                  : 'bg-rose-950/40 border-rose-800/60 text-rose-300'
              }`}
              title="Spring Boot Backend Status (port 8080)"
            >
              <Server className="w-3.5 h-3.5" />
              <span>Spring Boot:</span>
              <span className="flex items-center gap-1 font-semibold">
                {backendUp ? (
                  <>
                    <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse" />
                    UP
                  </>
                ) : (
                  <>
                    <span className="w-2 h-2 rounded-full bg-rose-400" />
                    DOWN
                  </>
                )}
              </span>
            </div>

            {/* FastAPI ML Microservice Health Badge */}
            <div
              className={`flex items-center gap-2 px-3 py-1.5 rounded-lg border text-xs font-medium transition-colors ${
                mlUp
                  ? 'bg-cyan-950/40 border-cyan-800/60 text-cyan-300'
                  : 'bg-amber-950/40 border-amber-800/60 text-amber-300'
              }`}
              title={
                mlUp
                  ? `FastAPI ML Service UP (Models Loaded: ${mlDetails?.models_loaded ?? 4})`
                  : 'FastAPI ML Service Unavailable'
              }
            >
              <Cpu className="w-3.5 h-3.5" />
              <span>FastAPI ML:</span>
              <span className="flex items-center gap-1 font-semibold">
                {mlUp ? (
                  <>
                    <span className="w-2 h-2 rounded-full bg-cyan-400 animate-pulse" />
                    UP ({mlDetails?.models_loaded ?? 4} models)
                  </>
                ) : (
                  <>
                    <span className="w-2 h-2 rounded-full bg-amber-400" />
                    DOWN
                  </>
                )}
              </span>
            </div>

            {/* Refresh Diagnostics */}
            <button
              onClick={onRefreshHealth}
              disabled={isHealthLoading}
              className="p-1.5 rounded-lg bg-slate-800/80 hover:bg-slate-700 border border-slate-700 text-slate-300 hover:text-white transition disabled:opacity-50"
              title="Refresh Service Diagnostics"
            >
              <RefreshCw className={`w-4 h-4 ${isHealthLoading ? 'animate-spin text-cyan-400' : ''}`} />
            </button>

            {/* Authentication & Role-Aware Controls */}
            {isAuthenticated ? (
              <div className="flex items-center space-x-2 pl-2 border-l border-slate-800">
                <div className="flex items-center space-x-2 px-2.5 py-1 bg-slate-900 border border-slate-800 rounded-lg">
                  <User className="w-3.5 h-3.5 text-slate-400" />
                  <span className="text-xs font-medium text-white">{user?.username}</span>
                  <span
                    className={`px-1.5 py-0.5 text-[10px] font-bold uppercase rounded border ${getRoleBadgeStyle(
                      role
                    )}`}
                  >
                    {role}
                  </span>
                </div>

                <button
                  onClick={onOpenChangePassword}
                  className="flex items-center space-x-1 px-2.5 py-1.5 bg-slate-800/80 hover:bg-slate-700 text-slate-300 hover:text-white border border-slate-700 rounded-lg text-xs font-medium transition-colors"
                  title="Change your account password"
                >
                  <KeyRound className="w-3.5 h-3.5 text-cyan-400" />
                  <span>Password</span>
                </button>

                {isAdmin && (
                  <button
                    onClick={onOpenAdminPanel}
                    className="flex items-center space-x-1 px-2.5 py-1.5 bg-purple-500/10 hover:bg-purple-500/20 text-purple-300 border border-purple-500/30 rounded-lg text-xs font-medium transition-colors"
                    title="User Account Governance (Admin Only)"
                  >
                    <Settings className="w-3.5 h-3.5" />
                    <span>Admin</span>
                  </button>
                )}

                <button
                  onClick={logout}
                  className="flex items-center space-x-1 px-2.5 py-1.5 bg-slate-800 hover:bg-slate-700 text-slate-300 hover:text-white border border-slate-700 rounded-lg text-xs font-medium transition-colors"
                  title="Sign out of current session"
                >
                  <LogOut className="w-3.5 h-3.5" />
                  <span>Logout</span>
                </button>
              </div>
            ) : (

              <div className="pl-2 border-l border-slate-800">
                <button
                  onClick={onOpenAuthModal}
                  className="flex items-center space-x-1.5 px-3 py-1.5 bg-gradient-to-r from-blue-600 to-indigo-600 hover:from-blue-500 hover:to-indigo-500 text-white rounded-lg text-xs font-semibold shadow-md shadow-blue-500/20 transition-all"
                >
                  <LogIn className="w-3.5 h-3.5" />
                  <span>Sign In</span>
                </button>
              </div>
            )}
          </div>
        </div>

        {/* Diagnostic Error Banner if Services Unreachable */}
        {healthError && (
          <div className="mt-3 p-2.5 rounded-lg bg-rose-950/70 border border-rose-800 text-rose-200 text-xs flex items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <AlertCircle className="w-4 h-4 shrink-0 text-rose-400" />
              <span>
                <strong>Service Connection Issue:</strong> {healthError}
              </span>
            </div>
            <button
              onClick={onRefreshHealth}
              className="px-2.5 py-1 rounded bg-rose-900/80 hover:bg-rose-800 text-rose-100 font-semibold text-xs transition"
            >
              Retry
            </button>
          </div>
        )}
      </div>
    </header>
  );
}
