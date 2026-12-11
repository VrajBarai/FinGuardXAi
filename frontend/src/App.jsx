import React, { useState, useEffect, useCallback } from 'react';
import { Header } from './components/Header';
import { ModelCards } from './components/ModelCards';
import { TransactionForm } from './components/TransactionForm';
import { PredictionResult } from './components/PredictionResult';
import { ShapExplanationView } from './components/ShapExplanationView';
import { LimeExplanationView } from './components/LimeExplanationView';
import { TransactionHistory } from './components/TransactionHistory';
import { AuthModal } from './components/AuthModal';
import { AdminPanel } from './components/AdminPanel';
import { ChangePasswordModal } from './components/ChangePasswordModal';
import { Footer } from './components/Footer';
import { fetchHealth, fetchModels, predictFraud, explainShap, explainLime } from './api/client';
import { useAuth } from './context/AuthContext';
import { SAMPLE_LEGITIMATE } from './constants/samples';
import { AlertCircle, ShieldAlert, LogIn, Key } from 'lucide-react';

export default function App() {
  const { isAuthenticated, user, role, canPredict, canExplain, isAuditor } = useAuth();

  // Modals
  const [isAuthModalOpen, setIsAuthModalOpen] = useState(false);
  const [isAdminPanelOpen, setIsAdminPanelOpen] = useState(false);
  const [isChangePasswordOpen, setIsChangePasswordOpen] = useState(false);

  // Service Diagnostics
  const [health, setHealth] = useState(null);
  const [isHealthLoading, setIsHealthLoading] = useState(false);
  const [healthError, setHealthError] = useState('');

  // Model Inventory
  const [models, setModels] = useState([]);
  const [selectedModel, setSelectedModel] = useState(null);
  const [isModelsLoading, setIsModelsLoading] = useState(false);
  const [modelsError, setModelsError] = useState('');

  // Transaction Input
  const [transaction, setTransaction] = useState(SAMPLE_LEGITIMATE.data);
  const [transactionId, setTransactionId] = useState(SAMPLE_LEGITIMATE.id);
  const [threshold, setThreshold] = useState(0.1725); // Validation-optimal XGBoost threshold

  // Inference State
  const [predictionResult, setPredictionResult] = useState(null);
  const [isPredicting, setIsPredicting] = useState(false);
  const [predictError, setPredictError] = useState('');

  // Explainability State
  const [shapData, setShapData] = useState(null);
  const [isShapLoading, setIsShapLoading] = useState(false);
  const [shapError, setShapError] = useState('');

  const [limeData, setLimeData] = useState(null);
  const [isLimeLoading, setIsLimeLoading] = useState(false);
  const [limeError, setLimeError] = useState('');

  const [activeExplanationType, setActiveExplanationType] = useState(null);
  const [historyRefreshKey, setHistoryRefreshKey] = useState(0);

  // Load features from historical transaction inspection
  const handleLoadFromHistory = (features, txId) => {
    if (features) {
      setTransaction(features);
    }
    if (txId) {
      setTransactionId(txId);
    }
    window.scrollTo({ top: 300, behavior: 'smooth' });
  };

  // Load health data
  const loadHealth = useCallback(async () => {
    setIsHealthLoading(true);
    setHealthError('');
    try {
      const data = await fetchHealth();
      setHealth(data);
    } catch (err) {
      setHealthError(err.message || 'Failed to connect to backend.');
      setHealth({ status: 'DOWN', ml_service: { status: 'DOWN' } });
    } finally {
      setIsHealthLoading(false);
    }
  }, []);

  // Load models catalog
  const loadModels = useCallback(async () => {
    setIsModelsLoading(true);
    setModelsError('');
    try {
      const data = await fetchModels();
      const modelList = data.models || [];
      setModels(modelList);

      // Select default model or first available
      if (modelList.length > 0) {
        const defaultMod =
          modelList.find((m) => m.id === data.default_model) ||
          modelList.find((m) => m.is_default) ||
          modelList[0];
        setSelectedModel(defaultMod);
        if (defaultMod.optimal_threshold) {
          setThreshold(defaultMod.optimal_threshold);
        }
      }
    } catch (err) {
      if (err.status === 401) {
        setModelsError('Authentication required to load model inventory. Please sign in.');
      } else {
        setModelsError(err.message || 'Unable to retrieve models catalog from Spring Boot.');
      }
    } finally {
      setIsModelsLoading(false);
    }
  }, []);

  // Initial load and reload when authentication state changes
  useEffect(() => {
    let ignore = false;
    const initialize = async () => {
      if (!ignore) {
        await Promise.allSettled([loadHealth(), loadModels()]);
      }
    };
    initialize();
    return () => {
      ignore = true;
    };
  }, [loadHealth, loadModels, isAuthenticated]);

  // Handle Model Selection
  const handleSelectModel = (model) => {
    setSelectedModel(model);
    if (model.optimal_threshold) {
      setThreshold(model.optimal_threshold);
    } else if (model.default_threshold) {
      setThreshold(model.default_threshold);
    }
    // Clear previous prediction & explanations since model changed
    setPredictionResult(null);
    setShapData(null);
    setLimeData(null);
    setActiveExplanationType(null);
  };

  // Run Fraud Prediction
  const handlePredict = async (parsedTx) => {
    if (!isAuthenticated) {
      setIsAuthModalOpen(true);
      return;
    }
    if (!canPredict) {
      setPredictError('Your account role (AUDITOR) has read-only audit permissions. Fraud prediction is restricted to Analysts and Administrators.');
      return;
    }

    setIsPredicting(true);
    setPredictError('');
    setShapData(null);
    setLimeData(null);
    setActiveExplanationType(null);

    try {
      const response = await predictFraud({
        transaction: parsedTx,
        transactionId: transactionId || `tx_${Date.now()}`,
        modelName: selectedModel?.id || 'baseline_xgboost',
        threshold: Number(threshold),
      });
      setPredictionResult(response);
      setHistoryRefreshKey((prev) => prev + 1);
    } catch (err) {
      if (err.status === 401) {
        setIsAuthModalOpen(true);
      }
      setPredictError(err.details?.detail || err.message || 'Prediction request failed.');
    } finally {
      setIsPredicting(false);
    }
  };

  // Run TreeSHAP Explanation
  const handleExplainShap = async (topK = 5) => {
    if (!predictionResult) return;
    if (!isAuthenticated) {
      setIsAuthModalOpen(true);
      return;
    }
    if (!canExplain) {
      setShapError('Your account role (AUDITOR) has read-only access. Explainability computation is restricted to Analysts and Administrators.');
      return;
    }

    setIsShapLoading(true);
    setShapError('');
    setActiveExplanationType('shap');

    try {
      const cleanTx = {};
      Object.entries(transaction).forEach(([k, v]) => {
        cleanTx[k] = Number(v);
      });

      const response = await explainShap({
        transaction: cleanTx,
        transactionId: predictionResult.transaction_id || transactionId,
        modelName: selectedModel?.id || 'baseline_xgboost',
        threshold: Number(threshold),
        topK,
      });
      setShapData(response);
    } catch (err) {
      setShapError(err.details?.detail || err.message || 'TreeSHAP explanation request failed.');
    } finally {
      setIsShapLoading(false);
    }
  };

  // Run LIME Explanation
  const handleExplainLime = async (numSamples = 500) => {
    if (!predictionResult) return;
    if (!isAuthenticated) {
      setIsAuthModalOpen(true);
      return;
    }
    if (!canExplain) {
      setLimeError('Your account role (AUDITOR) has read-only access. Explainability computation is restricted to Analysts and Administrators.');
      return;
    }

    setIsLimeLoading(true);
    setLimeError('');
    setActiveExplanationType('lime');

    try {
      const cleanTx = {};
      Object.entries(transaction).forEach(([k, v]) => {
        cleanTx[k] = Number(v);
      });

      const response = await explainLime({
        transaction: cleanTx,
        transactionId: predictionResult.transaction_id || transactionId,
        modelName: selectedModel?.id || 'baseline_xgboost',
        threshold: Number(threshold),
        numFeatures: 8,
        numSamples,
      });
      setLimeData(response);
    } catch (err) {
      setLimeError(err.details?.detail || err.message || 'LIME explanation request failed.');
    } finally {
      setIsLimeLoading(false);
    }
  };

  return (
    <div className="min-h-screen flex flex-col bg-[#090d16] text-slate-100 font-sans selection:bg-cyan-500/30 selection:text-cyan-200">
      {/* Sticky Header with Real-Time Diagnostics & Auth Actions */}
      <Header
        health={health}
        isHealthLoading={isHealthLoading}
        onRefreshHealth={loadHealth}
        healthError={healthError}
        onOpenAuthModal={() => setIsAuthModalOpen(true)}
        onOpenAdminPanel={() => setIsAdminPanelOpen(true)}
        onOpenChangePassword={() => setIsChangePasswordOpen(true)}
      />


      {/* Main Dashboard Container */}
      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-6 sm:py-8 space-y-8">
        {/* Role-Aware Governance Banner */}
        {!isAuthenticated ? (
          <div className="p-4 rounded-xl bg-blue-950/40 border border-blue-800/60 text-blue-200 text-xs flex flex-col sm:flex-row sm:items-center justify-between gap-3">
            <div className="flex items-center gap-2.5">
              <Key className="w-5 h-5 text-blue-400 shrink-0" />
              <div>
                <strong className="block text-white text-sm">Guest Preview Mode</strong>
                <span>
                  Please sign in to run fraud predictions, generate SHAP/LIME explainability, and inspect transaction history.
                </span>
              </div>
            </div>
            <button
              onClick={() => setIsAuthModalOpen(true)}
              className="px-3.5 py-1.5 rounded-lg bg-blue-600 hover:bg-blue-500 text-white font-semibold text-xs transition shrink-0 flex items-center space-x-1.5 shadow-md shadow-blue-600/20"
            >
              <LogIn className="w-3.5 h-3.5" />
              <span>Sign In / Register</span>
            </button>
          </div>
        ) : isAuditor ? (
          <div className="p-4 rounded-xl bg-emerald-950/40 border border-emerald-800/60 text-emerald-200 text-xs flex items-center gap-3">
            <ShieldAlert className="w-5 h-5 text-emerald-400 shrink-0" />
            <div>
              <strong className="block text-emerald-100 text-sm">Auditor Governance Mode</strong>
              <span>
                Your account has <strong>AUDITOR</strong> role permissions (Read-Only). You can inspect model catalog and full PostgreSQL audit history below, while live inference and explainability generation are restricted to Analyst and Admin roles.
              </span>
            </div>
          </div>
        ) : null}

        {/* Section 1: Model Selection Cards */}
        <section>
          {modelsError ? (
            <div className="p-4 rounded-xl bg-rose-950/50 border border-rose-800 text-rose-200 text-xs flex items-center justify-between gap-3">
              <div className="flex items-center gap-2">
                <AlertCircle className="w-4 h-4 text-rose-400 shrink-0" />
                <span>
                  <strong>Failed to load model catalog:</strong> {modelsError}
                </span>
              </div>
              <button
                onClick={loadModels}
                className="px-3 py-1.5 rounded-lg bg-rose-900 hover:bg-rose-800 text-rose-100 text-xs font-semibold transition"
              >
                Retry Models
              </button>
            </div>
          ) : (
            <ModelCards
              models={models}
              selectedModelId={selectedModel?.id}
              onSelectModel={handleSelectModel}
              isLoading={isModelsLoading}
            />
          )}
        </section>

        {/* Section 2: Transaction Inspection & Input Form */}
        <section>
          <TransactionForm
            transaction={transaction}
            setTransaction={setTransaction}
            transactionId={transactionId}
            setTransactionId={setTransactionId}
            threshold={threshold}
            setThreshold={setThreshold}
            selectedModel={selectedModel}
            onSubmit={handlePredict}
            isPredicting={isPredicting}
          />
        </section>

        {/* Prediction Error Alert */}
        {predictError && (
          <div className="p-4 rounded-xl bg-rose-950/70 border border-rose-800 text-rose-200 text-xs flex items-center justify-between gap-3">
            <div className="flex items-center gap-2">
              <AlertCircle className="w-5 h-5 text-rose-400 shrink-0" />
              <div>
                <strong className="block text-rose-100 text-sm">Prediction Request Failed</strong>
                <span>{predictError}</span>
              </div>
            </div>
            <button
              onClick={() => handlePredict(transaction)}
              className="px-3 py-1.5 rounded-lg bg-rose-900 hover:bg-rose-800 text-white font-semibold text-xs transition shrink-0"
            >
              Retry Prediction
            </button>
          </div>
        )}

        {/* Section 3: Prediction Outcome Card */}
        {predictionResult && (
          <section>
            <PredictionResult
              result={predictionResult}
              selectedModel={selectedModel}
              onExplainShap={handleExplainShap}
              onExplainLime={handleExplainLime}
              isShapLoading={isShapLoading}
              isLimeLoading={isLimeLoading}
              activeExplanationType={activeExplanationType}
            />
          </section>
        )}

        {/* Explanation Error Alerts */}
        {shapError && (
          <div className="p-3.5 rounded-xl bg-rose-950/60 border border-rose-800 text-rose-200 text-xs flex items-center gap-2">
            <AlertCircle className="w-4 h-4 text-rose-400 shrink-0" />
            <span>
              <strong>TreeSHAP Error:</strong> {shapError}
            </span>
          </div>
        )}

        {limeError && (
          <div className="p-3.5 rounded-xl bg-rose-950/60 border border-rose-800 text-rose-200 text-xs flex items-center gap-2">
            <AlertCircle className="w-4 h-4 text-rose-400 shrink-0" />
            <span>
              <strong>LIME Error:</strong> {limeError}
            </span>
          </div>
        )}

        {/* Section 4: Explainability Views (TreeSHAP & LIME) */}
        {shapData && (
          <section>
            <ShapExplanationView shapData={shapData} />
          </section>
        )}

        {limeData && (
          <section>
            <LimeExplanationView limeData={limeData} />
          </section>
        )}

        {/* Section 5: Audit Transaction History (PostgreSQL Persistence) */}
        <section id="audit-history">
          <TransactionHistory
            models={models}
            onLoadTransaction={handleLoadFromHistory}
            refreshTrigger={historyRefreshKey}
          />
        </section>
      </main>

      {/* Auth Modal */}
      <AuthModal
        isOpen={isAuthModalOpen}
        onClose={() => setIsAuthModalOpen(false)}
      />

      {/* Admin Panel Modal */}
      <AdminPanel
        isOpen={isAdminPanelOpen}
        onClose={() => setIsAdminPanelOpen(false)}
      />

      {/* Change Password Modal */}
      <ChangePasswordModal
        isOpen={isChangePasswordOpen}
        onClose={() => setIsChangePasswordOpen(false)}
      />

      {/* Footer */}
      <Footer />

    </div>
  );
}
