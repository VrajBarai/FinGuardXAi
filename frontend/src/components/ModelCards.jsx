import React from 'react';
import { Check, Layers } from 'lucide-react';

export function ModelCards({ models, selectedModelId, onSelectModel, isLoading }) {
  if (isLoading && (!models || models.length === 0)) {
    return (
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        {[1, 2, 3, 4].map((i) => (
          <div key={i} className="animate-pulse p-4 rounded-xl bg-slate-900/60 border border-slate-800">
            <div className="h-5 bg-slate-800 rounded w-3/4 mb-3" />
            <div className="h-3 bg-slate-800 rounded w-1/2 mb-4" />
            <div className="h-8 bg-slate-800 rounded mb-2" />
          </div>
        ))}
      </div>
    );
  }

  if (!models || models.length === 0) {
    return (
      <div className="p-4 rounded-xl bg-slate-900/40 border border-slate-800 text-slate-400 text-sm text-center">
        No models loaded from backend. Verify Spring Boot connection.
      </div>
    );
  }

  return (
    <div className="space-y-3">
      <div className="flex items-center justify-between">
        <h2 className="text-sm font-semibold tracking-wide text-slate-300 uppercase flex items-center gap-2">
          <Layers className="w-4 h-4 text-cyan-400" />
          Available Detection Models ({models.length})
        </h2>
        <span className="text-xs text-slate-400">
          Click a model to inspect or run inference
        </span>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3.5">
        {models.map((model) => {
          const isSelected = selectedModelId === model.id;
          const optimal = model.optimal_threshold ?? 0.1725;
          const defaultThresh = model.default_threshold ?? 0.5;

          return (
            <div
              key={model.id}
              onClick={() => onSelectModel(model)}
              className={`cursor-pointer p-4 rounded-xl border transition-all text-left relative flex flex-col justify-between ${
                isSelected
                  ? 'bg-slate-900/90 border-cyan-500 shadow-md shadow-cyan-950/40 ring-1 ring-cyan-500/50'
                  : 'bg-slate-900/50 border-slate-800 hover:border-slate-700 hover:bg-slate-900/80'
              }`}
            >
              <div>
                <div className="flex items-start justify-between gap-2 mb-1.5">
                  <h3 className="font-semibold text-sm text-white flex items-center gap-1.5">
                    {model.name}
                  </h3>
                  {model.is_default && (
                    <span className="text-[10px] px-1.5 py-0.5 rounded font-mono font-semibold bg-cyan-950 text-cyan-300 border border-cyan-800">
                      Default
                    </span>
                  )}
                </div>

                <p className="text-xs text-slate-400 mb-3 font-mono line-clamp-1" title={model.architecture}>
                  {model.architecture || model.id}
                </p>

                {/* Threshold Info */}
                <div className="grid grid-cols-2 gap-2 text-xs mb-3 p-2 rounded-lg bg-slate-950/60 border border-slate-800/80">
                  <div>
                    <span className="text-[11px] text-slate-400 block">Optimal Cutoff</span>
                    <span className="font-mono font-medium text-cyan-400">
                      {optimal.toFixed(4)}
                    </span>
                  </div>
                  <div>
                    <span className="text-[11px] text-slate-400 block">Default Cutoff</span>
                    <span className="font-mono font-medium text-slate-300">
                      {defaultThresh.toFixed(2)}
                    </span>
                  </div>
                </div>

                {/* Supported Explainers */}
                <div className="flex flex-wrap gap-1.5 mb-2">
                  {(model.supported_explainers || ['shap', 'lime']).map((exp) => (
                    <span
                      key={exp}
                      className="text-[10px] uppercase font-mono px-1.5 py-0.5 rounded bg-slate-800 text-slate-300 border border-slate-700"
                    >
                      {exp === 'shap' ? 'TreeSHAP' : exp.toUpperCase()}
                    </span>
                  ))}
                  <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-slate-800/60 text-slate-400">
                    30 features
                  </span>
                </div>
              </div>

              {/* Selection indicator */}
              <div className="mt-2 pt-2 border-t border-slate-800/60 flex items-center justify-between text-xs">
                <span className={isSelected ? 'text-cyan-400 font-medium' : 'text-slate-400'}>
                  {isSelected ? 'Active Model' : 'Select'}
                </span>
                {isSelected ? (
                  <div className="w-4 h-4 rounded-full bg-cyan-500/20 text-cyan-400 flex items-center justify-center">
                    <Check className="w-3 h-3 stroke-[3]" />
                  </div>
                ) : (
                  <span className="w-2 h-2 rounded-full bg-slate-700" />
                )}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
