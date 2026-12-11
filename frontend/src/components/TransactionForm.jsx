import React, { useState } from 'react';
import { Sliders, Sparkles, AlertTriangle, ArrowRight, RotateCcw, Info, Hash } from 'lucide-react';
import { ALL_SAMPLES } from '../constants/samples';

const PCA_TABS = [
  { id: '1-7', label: 'V1 – V7', fields: ['V1', 'V2', 'V3', 'V4', 'V5', 'V6', 'V7'] },
  { id: '8-14', label: 'V8 – V14', fields: ['V8', 'V9', 'V10', 'V11', 'V12', 'V13', 'V14'] },
  { id: '15-21', label: 'V15 – V21', fields: ['V15', 'V16', 'V17', 'V18', 'V19', 'V20', 'V21'] },
  { id: '22-28', label: 'V22 – V28', fields: ['V22', 'V23', 'V24', 'V25', 'V26', 'V27', 'V28'] },
];

export function TransactionForm({
  transaction,
  setTransaction,
  transactionId,
  setTransactionId,
  threshold,
  setThreshold,
  selectedModel,
  onSubmit,
  isPredicting,
}) {
  const [activePcaTab, setActivePcaTab] = useState('1-7');
  const [validationError, setValidationError] = useState('');

  // Handle single feature input change
  const handleFeatureChange = (feature, value) => {
    setValidationError('');
    setTransaction((prev) => ({
      ...prev,
      [feature]: value === '' ? '' : value,
    }));
  };

  // Load a preset sample
  const handleLoadSample = (sample) => {
    setValidationError('');
    setTransaction({ ...sample.data });
    setTransactionId(sample.id);
  };

  // Clear all features to empty
  const handleReset = () => {
    setValidationError('');
    const empty = { Time: '', Amount: '' };
    for (let i = 1; i <= 28; i++) {
      empty[`V${i}`] = '';
    }
    setTransaction(empty);
    setTransactionId(`tx_${Date.now()}`);
  };

  // Validate all 30 features before triggering inference
  const handleSubmit = (e) => {
    e.preventDefault();
    setValidationError('');

    const missing = [];
    const nonNumeric = [];
    const parsedTx = {};

    // Validate Time & Amount
    ['Time', 'Amount'].forEach((f) => {
      const val = transaction[f];
      if (val === '' || val === null || val === undefined) {
        missing.push(f);
      } else {
        const num = Number(val);
        if (!Number.isFinite(num)) {
          nonNumeric.push(f);
        } else {
          parsedTx[f] = num;
        }
      }
    });

    // Validate V1-V28
    for (let i = 1; i <= 28; i++) {
      const f = `V${i}`;
      const val = transaction[f];
      if (val === '' || val === null || val === undefined) {
        missing.push(f);
      } else {
        const num = Number(val);
        if (!Number.isFinite(num)) {
          nonNumeric.push(f);
        } else {
          parsedTx[f] = num;
        }
      }
    }

    if (missing.length > 0) {
      setValidationError(
        `Missing required feature(s): ${missing.slice(0, 5).join(', ')}${
          missing.length > 5 ? ` and ${missing.length - 5} more` : ''
        }. Fill all 30 features or load a preset sample.`
      );
      return;
    }

    if (nonNumeric.length > 0) {
      setValidationError(
        `Feature(s) must be finite numbers: ${nonNumeric.join(', ')}`
      );
      return;
    }

    onSubmit(parsedTx);
  };

  const optimalCutoff = selectedModel?.optimal_threshold ?? 0.1725;
  const defaultCutoff = selectedModel?.default_threshold ?? 0.5;

  return (
    <div className="bg-slate-900/70 border border-slate-800 rounded-2xl p-5 sm:p-6 shadow-xl backdrop-blur">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 mb-5 pb-4 border-b border-slate-800">
        <div>
          <h2 className="text-base font-semibold text-white flex items-center gap-2">
            <Sliders className="w-5 h-5 text-cyan-400" />
            Transaction Feature Input & Analysis
          </h2>
          <p className="text-xs text-slate-400 mt-0.5">
            Provide 30 benchmark features (Time, V1–V28 PCA components, and Amount)
          </p>
        </div>

        {/* Preset Sample Buttons */}
        <div className="flex items-center flex-wrap gap-2">
          <span className="text-xs font-medium text-slate-400 mr-1 flex items-center gap-1">
            <Sparkles className="w-3.5 h-3.5 text-cyan-400" /> Presets:
          </span>
          {ALL_SAMPLES.map((sample) => (
            <button
              key={sample.id}
              type="button"
              onClick={() => handleLoadSample(sample)}
              className="text-xs px-2.5 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 hover:text-white border border-slate-700 transition font-medium"
              title={sample.description}
            >
              {sample.name.split(' ')[0]} ({sample.expectedVerdict.includes('Legit') ? 'Normal' : sample.expectedVerdict.includes('Fraud') ? 'Fraud' : 'Border'})
            </button>
          ))}
          <button
            type="button"
            onClick={handleReset}
            className="text-xs p-1.5 rounded-lg bg-slate-800/60 hover:bg-slate-700 text-slate-400 hover:text-rose-400 border border-slate-700/60 transition"
            title="Reset form"
          >
            <RotateCcw className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      <form onSubmit={handleSubmit} className="space-y-5">
        {/* Row 1: Transaction Metadata (ID, Time, Amount) and Threshold Controls */}
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          {/* Transaction ID */}
          <div>
            <label className="block text-xs font-medium text-slate-300 mb-1.5 flex items-center gap-1">
              <Hash className="w-3 h-3 text-cyan-400" /> Transaction ID
            </label>
            <input
              type="text"
              value={transactionId}
              onChange={(e) => setTransactionId(e.target.value)}
              placeholder="e.g. tx_sample_001"
              className="w-full px-3 py-2 rounded-lg bg-slate-950/80 border border-slate-800 text-slate-200 font-mono text-xs focus:outline-none focus:border-cyan-500 transition"
            />
          </div>

          {/* Time (seconds) */}
          <div>
            <label className="block text-xs font-medium text-slate-300 mb-1.5">
              Time (Seconds Elapsed)
            </label>
            <input
              type="number"
              step="any"
              value={transaction.Time ?? ''}
              onChange={(e) => handleFeatureChange('Time', e.target.value)}
              placeholder="e.g. 406.0"
              className="w-full px-3 py-2 rounded-lg bg-slate-950/80 border border-slate-800 text-slate-200 font-mono text-xs focus:outline-none focus:border-cyan-500 transition"
            />
          </div>

          {/* Amount ($) */}
          <div>
            <label className="block text-xs font-medium text-slate-300 mb-1.5">
              Transaction Amount ($ USD)
            </label>
            <input
              type="number"
              step="any"
              value={transaction.Amount ?? ''}
              onChange={(e) => handleFeatureChange('Amount', e.target.value)}
              placeholder="e.g. 149.62"
              className="w-full px-3 py-2 rounded-lg bg-slate-950/80 border border-slate-800 text-slate-200 font-mono text-xs focus:outline-none focus:border-cyan-500 transition"
            />
          </div>
        </div>

        {/* Row 2: Decision Threshold Selection Box */}
        <div className="p-4 rounded-xl bg-slate-950/50 border border-slate-800/80">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 mb-2.5">
            <div>
              <span className="text-xs font-semibold text-slate-200 flex items-center gap-1.5">
                <Sliders className="w-3.5 h-3.5 text-cyan-400" />
                Fraud Classification Decision Threshold:
                <span className="font-mono text-cyan-400 font-bold ml-1">
                  {Number(threshold).toFixed(4)}
                </span>
              </span>
              <p className="text-[11px] text-slate-400 mt-0.5">
                Transactions with fraud probability &ge; threshold are flagged as fraud.
              </p>
            </div>

            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => setThreshold(optimalCutoff)}
                className={`text-xs px-2.5 py-1 rounded-md border font-mono transition font-semibold ${
                  Math.abs(Number(threshold) - optimalCutoff) < 0.001
                    ? 'bg-cyan-950 text-cyan-300 border-cyan-700'
                    : 'bg-slate-800/80 text-slate-300 border-slate-700 hover:bg-slate-700'
                }`}
                title="Validation-optimal threshold maximizes PR-AUC / F1 on imbalanced test split"
              >
                Optimal ({optimalCutoff.toFixed(4)})
              </button>
              <button
                type="button"
                onClick={() => setThreshold(defaultCutoff)}
                className={`text-xs px-2.5 py-1 rounded-md border font-mono transition ${
                  Math.abs(Number(threshold) - defaultCutoff) < 0.001
                    ? 'bg-slate-800 text-white border-slate-600'
                    : 'bg-slate-900 text-slate-400 border-slate-800 hover:bg-slate-800'
                }`}
              >
                Default ({defaultCutoff.toFixed(2)})
              </button>
            </div>
          </div>

          <div className="flex items-center gap-4">
            <input
              type="range"
              min="0.01"
              max="0.99"
              step="0.0025"
              value={threshold}
              onChange={(e) => setThreshold(parseFloat(e.target.value))}
              className="w-full accent-cyan-400 h-1.5 bg-slate-800 rounded-lg cursor-pointer"
            />
            <input
              type="number"
              min="0.0001"
              max="0.9999"
              step="0.0001"
              value={threshold}
              onChange={(e) => {
                const val = parseFloat(e.target.value);
                if (!isNaN(val) && val >= 0 && val <= 1) {
                  setThreshold(val);
                }
              }}
              className="w-20 px-2 py-1 rounded bg-slate-900 border border-slate-700 text-slate-200 font-mono text-xs text-right"
            />
          </div>
        </div>

        {/* Row 3: PCA Features V1-V28 (Tabbed Grouping) */}
        <div>
          <div className="flex items-center justify-between mb-2">
            <div className="flex items-center gap-1.5">
              <span className="text-xs font-medium text-slate-300">
                PCA Anonymized Features (V1 – V28):
              </span>
              <span className="text-[11px] text-slate-400 flex items-center gap-0.5" title="Components extracted via Principal Component Analysis to preserve cardholder privacy.">
                <Info className="w-3 h-3 text-slate-400" />
              </span>
            </div>

            {/* Sub-tabs */}
            <div className="flex items-center gap-1 bg-slate-950 p-1 rounded-lg border border-slate-800">
              {PCA_TABS.map((tab) => (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setActivePcaTab(tab.id)}
                  className={`text-xs px-2.5 py-1 rounded-md font-mono transition ${
                    activePcaTab === tab.id
                      ? 'bg-cyan-950/80 text-cyan-300 font-semibold border border-cyan-800/80'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  {tab.label}
                </button>
              ))}
            </div>
          </div>

          {/* Active Tab PCA Fields */}
          {PCA_TABS.map((tab) => {
            if (tab.id !== activePcaTab) return null;

            return (
              <div key={tab.id} className="grid grid-cols-2 sm:grid-cols-4 md:grid-cols-7 gap-2.5 p-3 rounded-xl bg-slate-950/60 border border-slate-800/80">
                {tab.fields.map((feature) => (
                  <div key={feature}>
                    <label className="block text-[11px] font-mono text-slate-400 mb-1">
                      {feature}
                    </label>
                    <input
                      type="number"
                      step="any"
                      value={transaction[feature] ?? ''}
                      onChange={(e) => handleFeatureChange(feature, e.target.value)}
                      placeholder="0.0"
                      className="w-full px-2 py-1.5 rounded bg-slate-900 border border-slate-800 text-slate-200 font-mono text-xs focus:outline-none focus:border-cyan-500 transition"
                    />
                  </div>
                ))}
              </div>
            );
          })}
        </div>

        {/* Validation Error Banner */}
        {validationError && (
          <div className="p-3 rounded-lg bg-rose-950/80 border border-rose-800 text-rose-200 text-xs flex items-center gap-2">
            <AlertTriangle className="w-4 h-4 text-rose-400 shrink-0" />
            <span>{validationError}</span>
          </div>
        )}

        {/* Submit Button */}
        <div className="pt-2 flex items-center justify-between">
          <p className="text-[11px] text-slate-400">
            Selected Model: <span className="font-mono font-medium text-slate-300">{selectedModel?.name || 'Baseline XGBoost'}</span>
          </p>

          <button
            type="submit"
            disabled={isPredicting}
            className="flex items-center gap-2 px-5 py-2.5 rounded-xl bg-gradient-to-r from-cyan-600 to-blue-600 hover:from-cyan-500 hover:to-blue-500 text-white font-semibold text-sm shadow-md shadow-cyan-950/50 transition disabled:opacity-50"
          >
            {isPredicting ? (
              <>
                <span className="w-4 h-4 border-2 border-white/30 border-t-white rounded-full animate-spin" />
                Running Inference...
              </>
            ) : (
              <>
                Evaluate Fraud Risk
                <ArrowRight className="w-4 h-4" />
              </>
            )}
          </button>
        </div>
      </form>
    </div>
  );
}
