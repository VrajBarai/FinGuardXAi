import React, { useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Clock,
  Sparkles,
  Info,
} from 'lucide-react';

export function PredictionResult({
  result,
  selectedModel,
  onExplainShap,
  onExplainLime,
  isShapLoading,
  isLimeLoading,
  activeExplanationType,
}) {
  const supportsShap = selectedModel?.supported_explainers?.includes('shap') ?? true;
  const [topK, setTopK] = useState(5);
  const [limeSamples, setLimeSamples] = useState(500);

  if (!result) return null;

  const isFraud = result.is_fraud;
  const prob = result.fraud_probability ?? 0;
  const probPercent = (prob * 100).toFixed(4);
  const threshold = result.threshold ?? 0.5;
  const latency = result.latency_ms ?? 0;

  return (
    <div className="bg-slate-900/80 border border-slate-800 rounded-2xl p-5 sm:p-6 shadow-xl backdrop-blur space-y-5 animate-in fade-in duration-300">
      {/* Top Banner: Fraud Risk Classification */}
      <div
        className={`p-4 rounded-xl border flex flex-col sm:flex-row sm:items-center justify-between gap-4 ${
          isFraud
            ? 'bg-rose-950/50 border-rose-800/80 text-rose-100 shadow-md shadow-rose-950/20'
            : 'bg-emerald-950/50 border-emerald-800/80 text-emerald-100 shadow-md shadow-emerald-950/20'
        }`}
      >
        <div className="flex items-start gap-3">
          <div
            className={`p-2 rounded-lg mt-0.5 ${
              isFraud ? 'bg-rose-900/80 text-rose-300' : 'bg-emerald-900/80 text-emerald-300'
            }`}
          >
            {isFraud ? (
              <AlertTriangle className="w-6 h-6 stroke-[2.5]" />
            ) : (
              <CheckCircle2 className="w-6 h-6 stroke-[2.5]" />
            )}
          </div>
          <div>
            <div className="flex items-center gap-2">
              <span className="text-xs uppercase font-mono tracking-wider font-semibold opacity-80">
                Evaluation Verdict
              </span>
              <span
                className={`text-[10px] px-2 py-0.5 rounded-full font-mono font-bold ${
                  isFraud ? 'bg-rose-900 text-rose-200' : 'bg-emerald-900 text-emerald-200'
                }`}
              >
                Class {result.predicted_class}
              </span>
            </div>
            <h3 className="text-lg font-bold tracking-tight mt-0.5">
              {isFraud ? 'HIGH RISK — POTENTIAL FRAUD DETECTED' : 'LOW RISK — TRANSACTION EVALUATED LEGITIMATE'}
            </h3>
            <p className="text-xs opacity-90 mt-0.5">
              {isFraud
                ? `Model estimated fraud probability (${probPercent}%) meets or exceeds the operational decision threshold (${threshold.toFixed(4)}).`
                : `Model estimated fraud probability (${probPercent}%) remains below the operational decision threshold (${threshold.toFixed(4)}).`}
            </p>
          </div>
        </div>

        {/* Latency Badge */}
        <div className="flex items-center gap-1.5 text-xs font-mono px-3 py-1.5 rounded-lg bg-black/30 border border-white/10 self-start sm:self-auto shrink-0">
          <Clock className="w-3.5 h-3.5 text-slate-400" />
          <span>Inference:</span>
          <span className="font-semibold text-white">{latency.toFixed(2)} ms</span>
        </div>
      </div>

      {/* Probability Gauge & Key Metrics Cards */}
      <div className="grid grid-cols-1 md:grid-cols-4 gap-3.5">
        {/* Metric 1: Fraud Probability */}
        <div className="p-3.5 rounded-xl bg-slate-950/70 border border-slate-800">
          <span className="text-xs text-slate-400 block mb-1">Fraud Probability</span>
          <div className="flex items-baseline gap-1.5">
            <span className="text-xl font-bold font-mono text-white">
              {probPercent}%
            </span>
            <span className="text-[11px] font-mono text-slate-400">
              ({prob.toExponential(3)})
            </span>
          </div>
          {/* Progress Bar with threshold marker */}
          <div className="mt-2 w-full bg-slate-800 h-2 rounded-full overflow-hidden relative">
            <div
              className={`h-full transition-all duration-500 rounded-full ${
                isFraud ? 'bg-rose-500' : 'bg-emerald-500'
              }`}
              style={{ width: `${Math.min(Math.max(prob * 100, 2), 100)}%` }}
            />
          </div>
        </div>

        {/* Metric 2: Operational Threshold */}
        <div className="p-3.5 rounded-xl bg-slate-950/70 border border-slate-800">
          <span className="text-xs text-slate-400 block mb-1">Decision Cutoff Threshold</span>
          <span className="text-xl font-bold font-mono text-cyan-400">
            {threshold.toFixed(4)}
          </span>
          <span className="text-[11px] text-slate-400 block mt-1">
            {Math.abs(threshold - 0.1725) < 0.01
              ? 'Validation-Optimal'
              : Math.abs(threshold - 0.5) < 0.01
              ? 'Default Cutoff (0.50)'
              : 'Custom User Cutoff'}
          </span>
        </div>

        {/* Metric 3: Model Used */}
        <div className="p-3.5 rounded-xl bg-slate-950/70 border border-slate-800">
          <span className="text-xs text-slate-400 block mb-1">Evaluated Model</span>
          <span className="text-sm font-semibold text-white block truncate" title={result.model_name}>
            {result.model_name}
          </span>
          <span className="text-[11px] font-mono text-slate-400 block mt-1">
            ID: {result.transaction_id || 'N/A'}
          </span>
        </div>

        {/* Metric 4: Predicted Class */}
        <div className="p-3.5 rounded-xl bg-slate-950/70 border border-slate-800">
          <span className="text-xs text-slate-400 block mb-1">Predicted Binary Class</span>
          <span
            className={`text-xl font-bold font-mono ${
              isFraud ? 'text-rose-400' : 'text-emerald-400'
            }`}
          >
            Class {result.predicted_class} ({isFraud ? 'Fraud' : 'Legit'})
          </span>
          <span className="text-[11px] text-slate-400 block mt-1">
            {isFraud ? 'Flagged for inspection' : 'Automated clearing'}
          </span>
        </div>
      </div>

      {/* Model Estimate Legal/Operational Caveat */}
      <div className="p-3 rounded-xl bg-slate-950/40 border border-slate-800/80 text-xs text-slate-400 flex items-start gap-2">
        <Info className="w-4 h-4 text-cyan-400 shrink-0 mt-0.5" />
        <p>
          <strong className="text-slate-300">Auditing Disclaimer:</strong> The estimated fraud probability represents
          the statistical score computed by the trained model against historical transaction distributions. It is an
          investigative indicator for risk triage and does not constitute definitive proof of fraudulent intent.
        </p>
      </div>

      {/* Explainability Request Actions */}
      <div className="pt-2 border-t border-slate-800/80 flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-300 flex items-center gap-1.5">
            <Sparkles className="w-4 h-4 text-cyan-400" />
            Explain Model Decision
          </h4>
          <p className="text-[11px] text-slate-400 mt-0.5">
            Audit which features drove this score using TreeSHAP (game-theoretic additive margins) or LIME (local surrogate rules).
          </p>
        </div>

        <div className="flex items-center flex-wrap gap-2.5">
          {/* SHAP Action with Top-K option */}
          <div className="flex items-center rounded-lg bg-slate-950 border border-slate-800 p-0.5">
            <button
              type="button"
              onClick={() => onExplainShap(topK)}
              disabled={!supportsShap || isShapLoading || isLimeLoading}
              title={!supportsShap ? 'TreeSHAP requires tree ensemble architecture (not supported for neural MLP)' : 'Compute exact local Shapley attributions'}
              className={`px-3 py-1.5 rounded-md text-xs font-semibold transition flex items-center gap-1.5 ${
                activeExplanationType === 'shap'
                  ? 'bg-cyan-600 text-white'
                  : !supportsShap
                  ? 'bg-slate-900 text-slate-400 cursor-not-allowed'
                  : 'bg-slate-800 hover:bg-slate-700 text-cyan-300'
              } disabled:opacity-50`}
            >
              {isShapLoading ? (
                <>
                  <span className="w-3.5 h-3.5 border-2 border-white/30 border-t-white rounded-full animate-spin" />
                  Computing SHAP...
                </>
              ) : (
                'Explain with TreeSHAP'
              )}
            </button>
            <div className="px-2 text-[11px] text-slate-400 flex items-center gap-1 border-l border-slate-800 ml-1">
              <span>Top:</span>
              <select
                value={topK}
                onChange={(e) => setTopK(Number(e.target.value))}
                className="bg-transparent text-slate-200 font-mono text-xs focus:outline-none"
              >
                <option value={5} className="bg-slate-900">5</option>
                <option value={8} className="bg-slate-900">8</option>
                <option value={10} className="bg-slate-900">10</option>
                <option value={15} className="bg-slate-900">15</option>
              </select>
            </div>
          </div>

          {/* LIME Action with samples option */}
          <div className="flex items-center rounded-lg bg-slate-950 border border-slate-800 p-0.5">
            <button
              type="button"
              onClick={() => onExplainLime(limeSamples)}
              disabled={isShapLoading || isLimeLoading}
              className={`px-3 py-1.5 rounded-md text-xs font-semibold transition flex items-center gap-1.5 ${
                activeExplanationType === 'lime'
                  ? 'bg-blue-600 text-white'
                  : 'bg-slate-800 hover:bg-slate-700 text-blue-300'
              } disabled:opacity-50`}
            >
              {isLimeLoading ? (
                <>
                  <span className="w-3.5 h-3.5 border-2 border-white/30 border-t-white rounded-full animate-spin" />
                  Sampling LIME...
                </>
              ) : (
                'Explain with LIME'
              )}
            </button>
            <div className="px-2 text-[11px] text-slate-400 flex items-center gap-1 border-l border-slate-800 ml-1">
              <span>N:</span>
              <select
                value={limeSamples}
                onChange={(e) => setLimeSamples(Number(e.target.value))}
                className="bg-transparent text-slate-200 font-mono text-xs focus:outline-none"
              >
                <option value={200} className="bg-slate-900">200</option>
                <option value={500} className="bg-slate-900">500</option>
                <option value={1000} className="bg-slate-900">1000</option>
              </select>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
