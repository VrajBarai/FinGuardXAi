import React, { useState } from 'react';
import {
  Sparkles,
  CheckCircle2,
  Clock,
  Info,
  ChevronDown,
  ChevronUp,
  Scale,
  BarChart2,
} from 'lucide-react';

export function ShapExplanationView({ shapData }) {
  const [showAllFeatures, setShowAllFeatures] = useState(false);

  if (!shapData) return null;

  const posContributions = shapData.top_positive_contributions || [];
  const negContributions = shapData.top_negative_contributions || [];
  const allContribs = shapData.all_contributions || {};
  const featureValues = shapData.feature_values || {};

  // Find max absolute contribution for bar scaling
  const allAbs = Object.values(allContribs).map((v) => Math.abs(v));
  const maxAbs = Math.max(...allAbs, 0.001);

  // Sort all 30 features by absolute contribution
  const sortedAllFeatures = Object.entries(allContribs)
    .map(([feature, contribution]) => ({
      feature,
      contribution,
      value: featureValues[feature] ?? 0,
      abs: Math.abs(contribution),
    }))
    .sort((a, b) => b.abs - a.abs);

  const baseVal = shapData.base_value ?? 0;
  const rawOutput = shapData.raw_model_output ?? 0;
  const isConsistent = shapData.is_additively_consistent;
  const diff = shapData.additive_difference ?? 0;
  const latency = shapData.explanation_latency_ms ?? 0;

  return (
    <div className="bg-slate-900/80 border border-slate-800 rounded-2xl p-5 sm:p-6 shadow-xl backdrop-blur space-y-5 animate-in fade-in duration-300">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pb-4 border-b border-slate-800">
        <div>
          <div className="flex items-center gap-2">
            <span className="p-1.5 rounded-lg bg-cyan-500/20 text-cyan-400 border border-cyan-500/30">
              <Sparkles className="w-4 h-4" />
            </span>
            <h3 className="text-base font-bold text-white">
              TreeSHAP Feature Attribution Analysis
            </h3>
            <span className="text-xs px-2 py-0.5 rounded-full font-mono bg-cyan-950 text-cyan-300 border border-cyan-800 font-semibold">
              Exact Local Shapley
            </span>
          </div>
          <p className="text-xs text-slate-400 mt-1">
            Game-theoretic feature attributions in the model's raw log-odds margin space
          </p>
        </div>

        {/* Latency & Consistency Badges */}
        <div className="flex items-center gap-2 self-start sm:self-center">
          {/* Additive Consistency */}
          <div
            className={`flex items-center gap-1.5 px-2.5 py-1 rounded-lg border text-xs font-mono font-medium ${
              isConsistent
                ? 'bg-emerald-950/40 border-emerald-800/80 text-emerald-300'
                : 'bg-amber-950/40 border-amber-800/80 text-amber-300'
            }`}
            title={`Additive difference: ${diff}`}
          >
            <CheckCircle2 className="w-3.5 h-3.5" />
            <span>Consistency:</span>
            <span className="font-bold">{isConsistent ? 'Verified' : 'Approximate'}</span>
          </div>

          {/* Latency */}
          <div className="flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-slate-950 border border-slate-800 text-xs font-mono text-slate-300">
            <Clock className="w-3.5 h-3.5 text-slate-400" />
            <span>Latency:</span>
            <span className="font-bold text-white">{latency.toFixed(2)} ms</span>
          </div>
        </div>
      </div>

      {/* Math Decomposition Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 text-xs">
        <div className="p-3 rounded-xl bg-slate-950/60 border border-slate-800">
          <span className="text-slate-400 block mb-0.5">Base Value (Expected Margin)</span>
          <span className="font-mono font-bold text-sm text-slate-200">
            {baseVal.toFixed(4)}
          </span>
          <span className="text-[11px] text-slate-400 block mt-1">
            Average training log-odds margin E[f(x)]
          </span>
        </div>

        <div className="p-3 rounded-xl bg-slate-950/60 border border-slate-800">
          <span className="text-slate-400 block mb-0.5">Sum of Attributions (&Sigma; &phi;)</span>
          <span className="font-mono font-bold text-sm text-cyan-400">
            {(rawOutput - baseVal).toFixed(4)}
          </span>
          <span className="text-[11px] text-slate-400 block mt-1">
            Net push from feature contributions
          </span>
        </div>

        <div className="p-3 rounded-xl bg-slate-950/60 border border-slate-800">
          <span className="text-slate-400 block mb-0.5">Raw Model Output (Margin)</span>
          <span
            className={`font-mono font-bold text-sm ${
              rawOutput >= 0 ? 'text-rose-400' : 'text-emerald-400'
            }`}
          >
            {rawOutput.toFixed(4)}
          </span>
          <span className="text-[11px] text-slate-400 block mt-1">
            Base ({baseVal.toFixed(2)}) + &Sigma;&phi; = {rawOutput.toFixed(2)}
          </span>
        </div>
      </div>

      {/* Scientific Distinction Callout */}
      <div className="p-3 rounded-xl bg-blue-950/30 border border-blue-900/50 text-xs text-blue-200 flex items-start gap-2.5">
        <Scale className="w-4 h-4 text-cyan-400 shrink-0 mt-0.5" />
        <div className="space-y-1">
          <p>
            <strong>Log-Odds Margin vs. Probability:</strong> TreeSHAP attributions are computed in the model's additive margin space
            (logit(p) = ln(p / (1-p))), where tree leaf outputs sum linearly.
          </p>
          <p className="text-blue-300/80 text-[11px]">
            &bull; <strong>Positive (&phi; &gt; 0):</strong> Features shifting model output toward fraud (higher risk).<br />
            &bull; <strong>Negative (&phi; &lt; 0):</strong> Features shifting model output toward legitimate (lower risk).
          </p>
        </div>
      </div>

      {/* Horizontal Bar Charts: Top Positive vs Top Negative */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        {/* Positive Contributions (Pushing toward Fraud) */}
        <div className="space-y-2.5 p-4 rounded-xl bg-slate-950/40 border border-slate-800/80">
          <div className="flex items-center justify-between">
            <h4 className="text-xs font-semibold text-rose-300 uppercase tracking-wide flex items-center gap-1.5">
              <span className="w-2 h-2 rounded-full bg-rose-500" />
              Top Features Pushing Toward Fraud
            </h4>
            <span className="text-[11px] text-slate-400 font-mono">
              + SHAP Margin
            </span>
          </div>

          {posContributions.length === 0 ? (
            <p className="text-xs text-slate-400 italic py-2">
              No features significantly pushed the decision toward fraud.
            </p>
          ) : (
            <div className="space-y-2 pt-1">
              {posContributions.map((item) => {
                const widthPercent = Math.min(
                  Math.max((Math.abs(item.contribution) / maxAbs) * 100, 4),
                  100
                );
                return (
                  <div key={item.feature} className="space-y-1">
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-mono font-medium text-slate-200">
                        {item.feature}{' '}
                        <span className="text-slate-400 font-normal">
                          = {item.value !== null && item.value !== undefined ? item.value.toFixed(3) : 'N/A'}
                        </span>
                      </span>
                      <span className="font-mono font-bold text-rose-400">
                        +{item.contribution.toFixed(4)}
                      </span>
                    </div>
                    <div className="w-full bg-slate-800/60 h-2.5 rounded-full overflow-hidden">
                      <div
                        className="bg-gradient-to-r from-rose-600 to-rose-400 h-full rounded-full transition-all duration-300"
                        style={{ width: `${widthPercent}%` }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>

        {/* Negative Contributions (Pushing toward Legitimate) */}
        <div className="space-y-2.5 p-4 rounded-xl bg-slate-950/40 border border-slate-800/80">
          <div className="flex items-center justify-between">
            <h4 className="text-xs font-semibold text-emerald-300 uppercase tracking-wide flex items-center gap-1.5">
              <span className="w-2 h-2 rounded-full bg-emerald-500" />
              Top Features Pushing Toward Legitimate
            </h4>
            <span className="text-[11px] text-slate-400 font-mono">
              - SHAP Margin
            </span>
          </div>

          {negContributions.length === 0 ? (
            <p className="text-xs text-slate-400 italic py-2">
              No features significantly pushed the decision toward legitimate.
            </p>
          ) : (
            <div className="space-y-2 pt-1">
              {negContributions.map((item) => {
                const widthPercent = Math.min(
                  Math.max((Math.abs(item.contribution) / maxAbs) * 100, 4),
                  100
                );
                return (
                  <div key={item.feature} className="space-y-1">
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-mono font-medium text-slate-200">
                        {item.feature}{' '}
                        <span className="text-slate-400 font-normal">
                          = {item.value !== null && item.value !== undefined ? item.value.toFixed(3) : 'N/A'}
                        </span>
                      </span>
                      <span className="font-mono font-bold text-emerald-400">
                        {item.contribution.toFixed(4)}
                      </span>
                    </div>
                    <div className="w-full bg-slate-800/60 h-2.5 rounded-full overflow-hidden">
                      <div
                        className="bg-gradient-to-r from-emerald-600 to-emerald-400 h-full rounded-full transition-all duration-300"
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

      {/* Collapsible Complete 30 Features Table */}
      <div className="border-t border-slate-800/80 pt-3">
        <button
          type="button"
          onClick={() => setShowAllFeatures(!showAllFeatures)}
          className="w-full py-2 px-3 rounded-lg bg-slate-950/60 hover:bg-slate-950 border border-slate-800 text-xs font-medium text-slate-300 flex items-center justify-between transition"
        >
          <span className="flex items-center gap-2">
            <BarChart2 className="w-4 h-4 text-cyan-400" />
            Complete Feature Breakdown (All 30 Features Sorted by Magnitude)
          </span>
          {showAllFeatures ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
        </button>

        {showAllFeatures && (
          <div className="mt-3 overflow-x-auto rounded-xl border border-slate-800 bg-slate-950/80">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-900 border-b border-slate-800 text-slate-400 uppercase font-mono text-[11px]">
                <tr>
                  <th className="py-2.5 px-3">Rank</th>
                  <th className="py-2.5 px-3">Feature</th>
                  <th className="py-2.5 px-3">Transaction Value</th>
                  <th className="py-2.5 px-3">SHAP Attribution (&phi;)</th>
                  <th className="py-2.5 px-3">Direction</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-900 font-mono">
                {sortedAllFeatures.map((item, idx) => (
                  <tr key={item.feature} className="hover:bg-slate-900/50">
                    <td className="py-2 px-3 text-slate-400">#{idx + 1}</td>
                    <td className="py-2 px-3 font-semibold text-white">{item.feature}</td>
                    <td className="py-2 px-3 text-slate-300">{Number(item.value).toFixed(4)}</td>
                    <td
                      className={`py-2 px-3 font-bold ${
                        item.contribution > 0 ? 'text-rose-400' : 'text-emerald-400'
                      }`}
                    >
                      {item.contribution > 0 ? `+${item.contribution.toFixed(4)}` : item.contribution.toFixed(4)}
                    </td>
                    <td className="py-2 px-3">
                      <span
                        className={`text-[10px] px-1.5 py-0.5 rounded font-sans font-medium ${
                          item.contribution > 0
                            ? 'bg-rose-950 text-rose-300 border border-rose-800'
                            : 'bg-emerald-950 text-emerald-300 border border-emerald-800'
                        }`}
                      >
                        {item.contribution > 0 ? 'Toward Fraud' : 'Toward Legit'}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {/* Methodological Caveats */}
      <div className="p-3 rounded-xl bg-slate-950/40 border border-slate-800/80 text-xs text-slate-400 space-y-1">
        <p className="flex items-center gap-1.5 font-semibold text-slate-300">
          <Info className="w-3.5 h-3.5 text-cyan-400" /> Methodological & Interpretability Notes:
        </p>
        <ul className="list-disc pl-5 space-y-0.5 text-[11px] text-slate-400">
          <li>
            <strong>Anonymized PCA Components:</strong> Features V1–V28 are orthogonal numerical dimensions derived from Principal Component Analysis to preserve cardholder privacy. They do not map directly to individual real-world business attributes (such as merchant name or geography).
          </li>
          <li>
            <strong>Associational, Not Causal:</strong> SHAP values describe how the model’s internal decision trees weighted each input to compute the margin. They reflect learned associations rather than causal human behavior.
          </li>
        </ul>
      </div>
    </div>
  );
}
