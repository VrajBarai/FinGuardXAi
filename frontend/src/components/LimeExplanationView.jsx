import React from 'react';
import {
  Sliders,
  AlertTriangle,
  Clock,
  Info,
} from 'lucide-react';

export function LimeExplanationView({ limeData }) {
  if (!limeData) return null;

  const r2 = limeData.surrogate_score_r2 ?? 0;
  const isR2Low = r2 < 0.5;
  const supporting = limeData.top_supporting_features || [];
  const opposing = limeData.top_opposing_features || [];
  const latency = limeData.explanation_latency_ms ?? 0;
  const intercept = limeData.intercept ?? 0;
  const latencyWarning = limeData.latency_warning;

  // Maximum absolute weight for scaling bars
  const maxWeight = Math.max(
    ...supporting.map((s) => Math.abs(s.weight)),
    ...opposing.map((o) => Math.abs(o.weight)),
    0.01
  );

  return (
    <div className="bg-slate-900/80 border border-slate-800 rounded-2xl p-5 sm:p-6 shadow-xl backdrop-blur space-y-5 animate-in fade-in duration-300">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pb-4 border-b border-slate-800">
        <div>
          <div className="flex items-center gap-2">
            <span className="p-1.5 rounded-lg bg-blue-500/20 text-blue-400 border border-blue-500/30">
              <Sliders className="w-4 h-4" />
            </span>
            <h3 className="text-base font-bold text-white">
              LIME Local Surrogate Rule Explanation
            </h3>
            <span className="text-xs px-2 py-0.5 rounded-full font-mono bg-blue-950 text-blue-300 border border-blue-800 font-semibold">
              Perturbation Surrogate
            </span>
          </div>
          <p className="text-xs text-slate-400 mt-1">
            Local linear decision boundary surrogate fitted over perturbed instances in neighborhood
          </p>
        </div>

        {/* Latency & Surrogate Fit Badges */}
        <div className="flex items-center gap-2 self-start sm:self-center">
          {/* Surrogate Fit R² */}
          <div
            className={`flex items-center gap-1.5 px-2.5 py-1 rounded-lg border text-xs font-mono font-medium ${
              !isR2Low
                ? 'bg-emerald-950/40 border-emerald-800/80 text-emerald-300'
                : 'bg-amber-950/50 border-amber-800/80 text-amber-300'
            }`}
          >
            <span>Surrogate R&sup2;:</span>
            <span className="font-bold">{r2.toFixed(4)}</span>
          </div>

          {/* Latency */}
          <div className="flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-slate-950 border border-slate-800 text-xs font-mono text-slate-300">
            <Clock className="w-3.5 h-3.5 text-slate-400" />
            <span>Latency:</span>
            <span className="font-bold text-white">{latency.toFixed(2)} ms</span>
          </div>
        </div>
      </div>

      {/* Prominent Warning if Surrogate R² is Low */}
      {isR2Low && (
        <div className="p-4 rounded-xl bg-amber-950/60 border border-amber-700/80 text-amber-200 text-xs flex items-start gap-3 shadow-md shadow-amber-950/30">
          <AlertTriangle className="w-5 h-5 text-amber-400 shrink-0 mt-0.5" />
          <div className="space-y-1">
            <h5 className="font-bold text-amber-300 text-sm">
              Surrogate Reliability Warning: Low Fidelity ($R^2 = {r2.toFixed(3)}$)
            </h5>
            <p>
              The local linear surrogate model only explains{' '}
              <strong className="text-white">{(r2 * 100).toFixed(1)}%</strong> of the variance around this transaction’s
              highly non-linear decision boundary.
            </p>
            <p className="text-amber-300/80 text-[11px]">
              <strong>Recommendation:</strong> Treat the rules below as approximate heuristic indicators rather than exact
              ground truth. Refer to TreeSHAP for game-theoretically exact attributions.
            </p>
          </div>
        </div>
      )}

      {/* Latency Warning Banner if Sampling Took Long */}
      {latencyWarning && (
        <div className="p-3 rounded-lg bg-slate-950 border border-slate-800 text-slate-400 text-xs flex items-center gap-2">
          <Clock className="w-4 h-4 text-cyan-400 shrink-0" />
          <span>{latencyWarning}</span>
        </div>
      )}

      {/* Model Output & Intercept Info Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 text-xs">
        <div className="p-3 rounded-xl bg-slate-950/60 border border-slate-800">
          <span className="text-slate-400 block mb-0.5">Surrogate Intercept</span>
          <span className="font-mono font-bold text-sm text-slate-200">
            {intercept.toFixed(4)}
          </span>
          <span className="text-[11px] text-slate-400 block mt-1">
            Base probability of the local linear approximation
          </span>
        </div>

        <div className="p-3 rounded-xl bg-slate-950/60 border border-slate-800">
          <span className="text-slate-400 block mb-0.5">Surrogate Score ($R^2$)</span>
          <span
            className={`font-mono font-bold text-sm ${
              !isR2Low ? 'text-emerald-400' : 'text-amber-400'
            }`}
          >
            {r2.toFixed(4)} {!isR2Low ? '(Adequate)' : '(Low Fidelity)'}
          </span>
          <span className="text-[11px] text-slate-400 block mt-1">
            Quality of local hyperplane fit
          </span>
        </div>

        <div className="p-3 rounded-xl bg-slate-950/60 border border-slate-800">
          <span className="text-slate-400 block mb-0.5">Explanation Output Space</span>
          <span className="font-mono font-bold text-sm text-cyan-400">
            Probability [0, 1]
          </span>
          <span className="text-[11px] text-slate-400 block mt-1">
            Rule weights shift probability directly
          </span>
        </div>
      </div>

      {/* Decision Rules Grid: Supporting vs Opposing */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        {/* Supporting Rules (Supporting Fraud Class) */}
        <div className="space-y-2.5 p-4 rounded-xl bg-slate-950/40 border border-slate-800/80">
          <div className="flex items-center justify-between">
            <h4 className="text-xs font-semibold text-rose-300 uppercase tracking-wide flex items-center gap-1.5">
              <span className="w-2 h-2 rounded-full bg-rose-500" />
              Rules Supporting Fraud Classification
            </h4>
            <span className="text-[11px] text-slate-400 font-mono">
              + Probability Weight
            </span>
          </div>

          {supporting.length === 0 ? (
            <p className="text-xs text-slate-400 italic py-2">
              No local rules supporting fraud were identified.
            </p>
          ) : (
            <div className="space-y-2 pt-1">
              {supporting.map((ruleItem, idx) => {
                const widthPercent = Math.min(
                  Math.max((Math.abs(ruleItem.weight) / maxWeight) * 100, 4),
                  100
                );
                return (
                  <div key={idx} className="space-y-1">
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-mono text-slate-200 text-xs">
                        {ruleItem.rule}
                      </span>
                      <span className="font-mono font-bold text-rose-400">
                        +{ruleItem.weight.toFixed(4)}
                      </span>
                    </div>
                    <div className="w-full bg-slate-800/60 h-2 rounded-full overflow-hidden">
                      <div
                        className="bg-rose-500 h-full rounded-full transition-all duration-300"
                        style={{ width: `${widthPercent}%` }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>

        {/* Opposing Rules (Supporting Legitimate Class) */}
        <div className="space-y-2.5 p-4 rounded-xl bg-slate-950/40 border border-slate-800/80">
          <div className="flex items-center justify-between">
            <h4 className="text-xs font-semibold text-emerald-300 uppercase tracking-wide flex items-center gap-1.5">
              <span className="w-2 h-2 rounded-full bg-emerald-500" />
              Rules Opposing Fraud (Supporting Legit)
            </h4>
            <span className="text-[11px] text-slate-400 font-mono">
              - Probability Weight
            </span>
          </div>

          {opposing.length === 0 ? (
            <p className="text-xs text-slate-400 italic py-2">
              No local rules opposing fraud were identified.
            </p>
          ) : (
            <div className="space-y-2 pt-1">
              {opposing.map((ruleItem, idx) => {
                const widthPercent = Math.min(
                  Math.max((Math.abs(ruleItem.weight) / maxWeight) * 100, 4),
                  100
                );
                return (
                  <div key={idx} className="space-y-1">
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-mono text-slate-200 text-xs">
                        {ruleItem.rule}
                      </span>
                      <span className="font-mono font-bold text-emerald-400">
                        {ruleItem.weight.toFixed(4)}
                      </span>
                    </div>
                    <div className="w-full bg-slate-800/60 h-2 rounded-full overflow-hidden">
                      <div
                        className="bg-emerald-500 h-full rounded-full transition-all duration-300"
                        style={{ width: `${widthPercent}%` }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </div>

      {/* Methodological Caveats */}
      <div className="p-3 rounded-xl bg-slate-950/40 border border-slate-800/80 text-xs text-slate-400 space-y-1">
        <p className="flex items-center gap-1.5 font-semibold text-slate-300">
          <Info className="w-3.5 h-3.5 text-blue-400" /> LIME Interpretability Caveats:
        </p>
        <ul className="list-disc pl-5 space-y-0.5 text-[11px] text-slate-400">
          <li>
            <strong>Perturbation Sampling Variance:</strong> LIME creates synthetic perturbations around the target transaction to fit an interpretable ridge regression. Explanations can vary slightly between runs due to random sampling.
          </li>
          <li>
            <strong>Non-Causal Associations:</strong> Rule weights describe the surrogate model’s local approximation slope and do not indicate real-world causal mechanisms.
          </li>
        </ul>
      </div>
    </div>
  );
}
