import React, { useState, useEffect, useCallback } from 'react';
import {
  History,
  Filter,
  RefreshCw,
  ChevronLeft,
  ChevronRight,
  Eye,
  ShieldAlert,
  ShieldCheck,
  X,
  AlertTriangle,
  Layers,
  Database,
  ArrowUpDown,
  Loader2
} from 'lucide-react';
import { fetchTransactions, fetchTransactionById } from '../api/client';

export function TransactionHistory({
  models = [],
  onLoadTransaction = null,
  refreshTrigger = 0
}) {
  // Query state
  const [verdictFilter, setVerdictFilter] = useState('ALL');
  const [modelFilter, setModelFilter] = useState('ALL');
  const [fromDate, setFromDate] = useState('');
  const [toDate, setToDate] = useState('');
  const [page, setPage] = useState(0);
  const [pageSize, setPageSize] = useState(10);
  const [sortBy, setSortBy] = useState('createdAt');
  const [sortDir, setSortDir] = useState('desc');

  // Data state
  const [historyData, setHistoryData] = useState(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState('');

  // Inspection modal state
  const [selectedRecord, setSelectedRecord] = useState(null);
  const [isDetailLoading, setIsDetailLoading] = useState(false);
  const [detailError, setDetailError] = useState('');

  // Toggle sorting by column
  const handleSort = (field) => {
    if (sortBy === field) {
      setSortDir((d) => (d === 'asc' ? 'desc' : 'asc'));
    } else {
      setSortBy(field);
      setSortDir('desc');
    }
    setPage(0);
  };

  // Fetch paginated history from Spring Boot
  const loadHistory = useCallback(async () => {
    setIsLoading(true);
    setError('');
    try {
      const params = {
        page,
        size: pageSize,
        sortBy,
        sortDir,
      };

      if (verdictFilter !== 'ALL') params.verdict = verdictFilter;
      if (modelFilter !== 'ALL') params.model = modelFilter;
      if (fromDate) params.from = new Date(fromDate).toISOString();
      if (toDate) params.to = new Date(toDate).toISOString();

      const data = await fetchTransactions(params);
      setHistoryData(data);
    } catch (err) {
      setError(err.message || 'Failed to load transaction history from PostgreSQL.');
    } finally {
      setIsLoading(false);
    }
  }, [page, pageSize, verdictFilter, modelFilter, fromDate, toDate, sortBy, sortDir]);

  // Load when query params or external trigger (new prediction made) changes
  useEffect(() => {
    let ignore = false;
    const execute = async () => {
      if (!ignore) {
        await loadHistory();
      }
    };
    execute();
    return () => {
      ignore = true;
    };
  }, [loadHistory, refreshTrigger]);

  // Reset page to 0 when filters change
  const handleVerdictChange = (val) => {
    setVerdictFilter(val);
    setPage(0);
  };

  const handleModelChange = (val) => {
    setModelFilter(val);
    setPage(0);
  };

  const handleResetFilters = () => {
    setVerdictFilter('ALL');
    setModelFilter('ALL');
    setFromDate('');
    setToDate('');
    setPage(0);
  };

  // Inspect record details
  const handleOpenDetail = async (item) => {
    setSelectedRecord(item);
    setIsDetailLoading(true);
    setDetailError('');

    try {
      // Re-fetch individual record by ID for complete audit feature snapshot
      const full = await fetchTransactionById(item.id || item.transaction_id);
      setSelectedRecord(full);
    } catch (err) {
      // If single fetch fails, fall back to table item
      setDetailError(err.message || 'Could not load full detail snapshot.');
    } finally {
      setIsDetailLoading(false);
    }
  };

  // Format timestamp helper
  const formatTimestamp = (isoStr) => {
    if (!isoStr) return '—';
    try {
      const d = new Date(isoStr);
      return d.toLocaleString(undefined, {
        month: 'short',
        day: 'numeric',
        year: 'numeric',
        hour: '2-digit',
        minute: '2-digit',
        second: '2-digit',
      });
    } catch {
      return isoStr;
    }
  };

  const items = historyData?.items || [];
  const totalElements = historyData?.total_elements || 0;
  const totalPages = historyData?.total_pages || 0;

  return (
    <div className="rounded-2xl border border-slate-800 bg-slate-900/60 backdrop-blur-md p-5 sm:p-6 shadow-xl relative overflow-hidden">
      {/* Header & Title */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 pb-5 border-b border-slate-800/80">
        <div className="space-y-1">
          <div className="flex items-center gap-2.5">
            <div className="p-2 rounded-lg bg-cyan-950/60 border border-cyan-700/50 text-cyan-400">
              <Database className="w-5 h-5" />
            </div>
            <div>
              <h2 className="text-lg font-bold text-white tracking-tight flex items-center gap-2">
                Audit Transaction History
                <span className="text-[10px] font-mono font-medium px-2 py-0.5 rounded-full bg-slate-800 text-slate-300 border border-slate-700">
                  PostgreSQL Persistence
                </span>
              </h2>
              <p className="text-xs text-slate-400">
                Immutable audit records of completed machine learning fraud analyses.
              </p>
            </div>
          </div>
        </div>

        {/* Action Controls */}
        <div className="flex items-center gap-2.5 self-start md:self-auto">
          <button
            onClick={() => loadHistory()}
            disabled={isLoading}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-800/90 hover:bg-slate-700/90 border border-slate-700 text-xs font-medium text-slate-200 transition disabled:opacity-50"
            title="Refresh history"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${isLoading ? 'animate-spin text-cyan-400' : ''}`} />
            <span>Refresh</span>
          </button>
        </div>
      </div>

      {/* Audit Disclaimer Notice */}
      <div className="my-4 px-4 py-2.5 rounded-xl bg-amber-950/20 border border-amber-800/30 text-amber-200/90 text-xs flex items-start gap-2.5">
        <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
        <div className="space-y-0.5">
          <span className="font-semibold text-amber-300">Auditing Policy:</span>
          <p className="text-[11px] text-amber-200/80 leading-relaxed">
            All verdicts reflect model inference decisions at the calibrated decision threshold. Model predictions are <strong>not</strong> confirmed bank chargeback or ground-truth dispute labels. Sensitive cardholder credentials (PAN, CVV, PIN) are never accepted or persisted.
          </p>
        </div>
      </div>

      {/* Filter Toolbar */}
      <div className="p-4 rounded-xl bg-slate-950/50 border border-slate-800/80 space-y-3.5 mb-5">
        <div className="flex items-center gap-2 text-xs font-semibold text-slate-300 uppercase tracking-wider">
          <Filter className="w-3.5 h-3.5 text-cyan-400" />
          <span>Filters & Range</span>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
          {/* Verdict Filter */}
          <div>
            <label className="block text-[11px] font-medium text-slate-400 mb-1">
              Inference Verdict
            </label>
            <select
              value={verdictFilter}
              onChange={(e) => handleVerdictChange(e.target.value)}
              className="w-full bg-slate-900 border border-slate-700/80 rounded-lg px-2.5 py-1.5 text-xs text-slate-200 focus:outline-none focus:border-cyan-500"
            >
              <option value="ALL">All Verdicts</option>
              <option value="FRAUD">Fraud Only (Flagged)</option>
              <option value="LEGITIMATE">Legitimate Only (Cleared)</option>
            </select>
          </div>

          {/* Model Filter */}
          <div>
            <label className="block text-[11px] font-medium text-slate-400 mb-1">
              Model Filter
            </label>
            <select
              value={modelFilter}
              onChange={(e) => handleModelChange(e.target.value)}
              className="w-full bg-slate-900 border border-slate-700/80 rounded-lg px-2.5 py-1.5 text-xs text-slate-200 focus:outline-none focus:border-cyan-500"
            >
              <option value="ALL">All Models</option>
              {models.length > 0 ? (
                models.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.name || m.id}
                  </option>
                ))
              ) : (
                <>
                  <option value="baseline_xgboost">Baseline XGBoost</option>
                  <option value="catboost">CatBoost</option>
                  <option value="lightgbm">LightGBM</option>
                  <option value="mlp_neural_network">MLP Neural Network</option>
                </>
              )}
            </select>
          </div>

          {/* From Date */}
          <div>
            <label className="block text-[11px] font-medium text-slate-400 mb-1">
              From Timestamp
            </label>
            <input
              type="datetime-local"
              value={fromDate}
              onChange={(e) => {
                setFromDate(e.target.value);
                setPage(0);
              }}
              className="w-full bg-slate-900 border border-slate-700/80 rounded-lg px-2.5 py-1.5 text-xs text-slate-200 focus:outline-none focus:border-cyan-500"
            />
          </div>

          {/* To Date */}
          <div>
            <label className="block text-[11px] font-medium text-slate-400 mb-1">
              To Timestamp
            </label>
            <input
              type="datetime-local"
              value={toDate}
              onChange={(e) => {
                setToDate(e.target.value);
                setPage(0);
              }}
              className="w-full bg-slate-900 border border-slate-700/80 rounded-lg px-2.5 py-1.5 text-xs text-slate-200 focus:outline-none focus:border-cyan-500"
            />
          </div>
        </div>

        {/* Filter controls row */}
        <div className="flex items-center justify-between pt-1 text-xs text-slate-400">
          <div>
            <span>
              Showing <strong className="text-white">{items.length}</strong> of{' '}
              <strong className="text-white">{totalElements}</strong> recorded analyses
            </span>
          </div>
          {(verdictFilter !== 'ALL' || modelFilter !== 'ALL' || fromDate || toDate) && (
            <button
              onClick={handleResetFilters}
              className="text-cyan-400 hover:text-cyan-300 text-[11px] underline underline-offset-2"
            >
              Reset active filters
            </button>
          )}
        </div>
      </div>

      {/* Error Alert */}
      {error && (
        <div className="my-4 p-4 rounded-xl bg-rose-950/60 border border-rose-800 text-rose-200 text-xs flex items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <ShieldAlert className="w-5 h-5 text-rose-400 shrink-0" />
            <div>
              <strong className="block text-rose-100 font-medium">Failed to retrieve audit records</strong>
              <span>{error}</span>
            </div>
          </div>
          <button
            onClick={() => loadHistory()}
            className="px-3 py-1.5 rounded-lg bg-rose-900 hover:bg-rose-800 text-white font-semibold text-xs transition shrink-0"
          >
            Retry
          </button>
        </div>
      )}

      {/* Table Content */}
      <div className="overflow-x-auto rounded-xl border border-slate-800 bg-slate-950/40">
        <table className="w-full text-left text-xs border-collapse">
          <thead>
            <tr className="border-b border-slate-800 bg-slate-900/80 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              <th className="py-3 px-3.5">Transaction ID</th>
              <th className="py-3 px-3">
                <button
                  onClick={() => handleSort('createdAt')}
                  className="inline-flex items-center gap-1 hover:text-white transition cursor-pointer"
                  title="Sort by Timestamp"
                >
                  <span>Timestamp</span>
                  <ArrowUpDown className="w-3 h-3 text-slate-500" />
                </button>
              </th>
              <th className="py-3 px-3">Model</th>
              <th className="py-3 px-3">
                <button
                  onClick={() => handleSort('fraudProbability')}
                  className="inline-flex items-center gap-1 hover:text-white transition cursor-pointer"
                  title="Sort by Fraud Probability"
                >
                  <span>Fraud Probability</span>
                  <ArrowUpDown className="w-3 h-3 text-slate-500" />
                </button>
              </th>
              <th className="py-3 px-3">Threshold</th>
              <th className="py-3 px-3">Verdict (Inference)</th>
              <th className="py-3 px-3">
                <button
                  onClick={() => handleSort('inferenceLatencyMs')}
                  className="inline-flex items-center gap-1 hover:text-white transition cursor-pointer"
                  title="Sort by Latency"
                >
                  <span>Latency</span>
                  <ArrowUpDown className="w-3 h-3 text-slate-500" />
                </button>
              </th>
              <th className="py-3 px-3 text-right">Action</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/60 text-slate-300">
            {isLoading ? (
              // Skeleton loading rows
              Array.from({ length: 4 }).map((_, idx) => (
                <tr key={`skel-${idx}`} className="animate-pulse">
                  <td className="py-3.5 px-3.5">
                    <div className="h-4 w-24 bg-slate-800 rounded"></div>
                  </td>
                  <td className="py-3.5 px-3">
                    <div className="h-4 w-32 bg-slate-800 rounded"></div>
                  </td>
                  <td className="py-3.5 px-3">
                    <div className="h-4 w-28 bg-slate-800 rounded"></div>
                  </td>
                  <td className="py-3.5 px-3">
                    <div className="h-4 w-20 bg-slate-800 rounded"></div>
                  </td>
                  <td className="py-3.5 px-3">
                    <div className="h-4 w-12 bg-slate-800 rounded"></div>
                  </td>
                  <td className="py-3.5 px-3">
                    <div className="h-5 w-20 bg-slate-800 rounded-full"></div>
                  </td>
                  <td className="py-3.5 px-3">
                    <div className="h-4 w-14 bg-slate-800 rounded"></div>
                  </td>
                  <td className="py-3.5 px-3 text-right">
                    <div className="h-7 w-16 bg-slate-800 rounded ml-auto"></div>
                  </td>
                </tr>
              ))
            ) : items.length === 0 ? (
              // Empty State
              <tr>
                <td colSpan={8} className="py-12 text-center text-slate-500">
                  <div className="max-w-xs mx-auto space-y-2">
                    <History className="w-8 h-8 text-slate-600 mx-auto" />
                    <p className="font-semibold text-slate-300 text-sm">
                      No transaction analyses recorded yet
                    </p>
                    <p className="text-[11px] text-slate-500">
                      Submit a transaction for evaluation in the section above to persist fraud analyses to PostgreSQL and inspect audit records here.
                    </p>
                  </div>
                </td>
              </tr>
            ) : (
              // Render Table Rows
              items.map((row) => {
                const isFraud = Boolean(row.is_fraud || row.verdict === 'FRAUD');
                const prob = Number(row.fraud_probability || 0);

                return (
                  <tr
                    key={row.id || row.transaction_id}
                    className="hover:bg-slate-800/40 transition-colors"
                  >
                    {/* Transaction ID */}
                    <td className="py-3 px-3.5 font-mono font-medium text-slate-200">
                      <span className="truncate max-w-[130px] block" title={row.transaction_id}>
                        {row.transaction_id}
                      </span>
                    </td>

                    {/* Timestamp */}
                    <td className="py-3 px-3 text-slate-400 text-[11px] whitespace-nowrap">
                      {formatTimestamp(row.created_at || row.analysis_timestamp)}
                    </td>

                    {/* Model */}
                    <td className="py-3 px-3 text-slate-300 font-medium">
                      <span className="px-2 py-0.5 rounded bg-slate-800/80 border border-slate-700/60 text-[11px] font-mono">
                        {row.model_name}
                      </span>
                    </td>

                    {/* Fraud Probability */}
                    <td className="py-3 px-3">
                      <div className="space-y-1">
                        <div className="flex items-center justify-between text-[11px] font-mono">
                          <span
                            className={
                              isFraud ? 'text-rose-400 font-bold' : 'text-emerald-400 font-medium'
                            }
                          >
                            {(prob * 100).toFixed(2)}%
                          </span>
                        </div>
                        <div className="w-20 bg-slate-800 rounded-full h-1.5 overflow-hidden">
                          <div
                            className={`h-full rounded-full ${
                              isFraud ? 'bg-rose-500' : 'bg-emerald-500'
                            }`}
                            style={{ width: `${Math.min(100, Math.max(1, prob * 100))}%` }}
                          />
                        </div>
                      </div>
                    </td>

                    {/* Threshold */}
                    <td className="py-3 px-3 text-slate-400 font-mono text-[11px]">
                      {row.decision_threshold !== undefined && row.decision_threshold !== null
                        ? Number(row.decision_threshold).toFixed(4)
                        : '0.5000'}
                    </td>

                    {/* Verdict */}
                    <td className="py-3 px-3 whitespace-nowrap">
                      <div className="inline-flex flex-col items-start">
                        <span
                          className={`inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-[11px] font-bold border ${
                            isFraud
                              ? 'bg-rose-950/70 border-rose-700/80 text-rose-300'
                              : 'bg-emerald-950/70 border-emerald-700/80 text-emerald-300'
                          }`}
                        >
                          {isFraud ? (
                            <ShieldAlert className="w-3 h-3 text-rose-400 shrink-0" />
                          ) : (
                            <ShieldCheck className="w-3 h-3 text-emerald-400 shrink-0" />
                          )}
                          {isFraud ? 'FRAUD' : 'LEGITIMATE'}
                        </span>
                        <span className="text-[9px] text-slate-500 uppercase tracking-wider mt-0.5">
                          Model Prediction
                        </span>
                      </div>
                    </td>

                    {/* Latency */}
                    <td className="py-3 px-3 text-slate-400 font-mono text-[11px] whitespace-nowrap">
                      {row.inference_latency_ms !== null && row.inference_latency_ms !== undefined ? (
                        <span>{Number(row.inference_latency_ms).toFixed(1)} ms</span>
                      ) : (
                        <span className="text-slate-600">—</span>
                      )}
                    </td>

                    {/* Action Button */}
                    <td className="py-3 px-3 text-right whitespace-nowrap">
                      <button
                        onClick={() => handleOpenDetail(row)}
                        className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-slate-800 hover:bg-cyan-950 hover:text-cyan-300 hover:border-cyan-700 border border-slate-700 text-[11px] font-medium text-slate-300 transition"
                      >
                        <Eye className="w-3 h-3" />
                        <span>Inspect</span>
                      </button>
                    </td>
                  </tr>
                );
              })
            )}
          </tbody>
        </table>
      </div>

      {/* Pagination Bar */}
      {totalPages > 1 && (
        <div className="flex flex-col sm:flex-row items-center justify-between gap-3 pt-4 border-t border-slate-800/80 mt-4 text-xs text-slate-400">
          <div className="flex items-center gap-2">
            <span>Rows per page:</span>
            <select
              value={pageSize}
              onChange={(e) => {
                setPageSize(Number(e.target.value));
                setPage(0);
              }}
              className="bg-slate-900 border border-slate-700 rounded px-2 py-1 text-slate-200 text-xs focus:outline-none"
            >
              <option value={5}>5</option>
              <option value={10}>10</option>
              <option value={25}>25</option>
              <option value={50}>50</option>
            </select>
          </div>

          <div className="flex items-center gap-3">
            <span>
              Page <strong className="text-white">{page + 1}</strong> of{' '}
              <strong className="text-white">{totalPages}</strong>
            </span>

            <div className="flex items-center gap-1">
              <button
                onClick={() => setPage((p) => Math.max(0, p - 1))}
                disabled={page === 0 || isLoading}
                className="p-1.5 rounded-lg border border-slate-700 bg-slate-800/80 hover:bg-slate-700 text-slate-200 disabled:opacity-40 disabled:cursor-not-allowed transition"
                title="Previous page"
              >
                <ChevronLeft className="w-4 h-4" />
              </button>
              <button
                onClick={() => setPage((p) => Math.min(totalPages - 1, p + 1))}
                disabled={page >= totalPages - 1 || isLoading}
                className="p-1.5 rounded-lg border border-slate-700 bg-slate-800/80 hover:bg-slate-700 text-slate-200 disabled:opacity-40 disabled:cursor-not-allowed transition"
                title="Next page"
              >
                <ChevronRight className="w-4 h-4" />
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Detail Inspection Modal */}
      {selectedRecord && (
        <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/80 backdrop-blur-sm animate-in fade-in duration-200">
          <div className="relative w-full max-w-3xl max-h-[90vh] flex flex-col rounded-2xl border border-slate-700 bg-slate-900 shadow-2xl overflow-hidden">
            {/* Modal Header */}
            <div className="flex items-center justify-between p-5 border-b border-slate-800 bg-slate-950/70">
              <div className="flex items-center gap-2.5">
                <div className="p-2 rounded-lg bg-cyan-950/80 border border-cyan-800 text-cyan-400">
                  <Database className="w-5 h-5" />
                </div>
                <div>
                  <h3 className="text-base font-bold text-white tracking-tight">
                    Transaction Audit Detail
                  </h3>
                  <p className="text-xs text-slate-400 font-mono">
                    ID: {selectedRecord.transaction_id}
                  </p>
                </div>
              </div>
              <button
                onClick={() => setSelectedRecord(null)}
                className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 transition"
              >
                <X className="w-5 h-5" />
              </button>
            </div>

            {/* Modal Body */}
            <div className="flex-1 overflow-y-auto p-5 space-y-5">
              {/* Detail Loading / Error State */}
              {isDetailLoading && (
                <div className="flex items-center gap-2 p-2.5 rounded-lg bg-cyan-950/40 border border-cyan-800 text-cyan-300 text-xs animate-pulse">
                  <Loader2 className="w-4 h-4 animate-spin shrink-0" />
                  <span>Loading full audit snapshot from database...</span>
                </div>
              )}

              {detailError && (
                <div className="p-2.5 rounded-lg bg-amber-950/50 border border-amber-800 text-amber-200 text-xs">
                  <span>{detailError}</span>
                </div>
              )}

              {/* Ground-Truth Notice Banner */}
              <div className="p-3.5 rounded-xl bg-cyan-950/40 border border-cyan-800/60 text-cyan-200 text-xs flex items-center gap-2.5">
                <AlertTriangle className="w-4 h-4 text-cyan-400 shrink-0" />
                <span>
                  <strong>Audit Status:</strong> Recorded verdict is an algorithmic prediction at decision threshold{' '}
                  <span className="font-mono">{selectedRecord.decision_threshold}</span>, NOT verified dispute ground truth.
                </span>
              </div>

              {/* High-level metrics */}
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                <div className="p-3 rounded-xl bg-slate-950/50 border border-slate-800">
                  <span className="text-[10px] text-slate-400 uppercase font-semibold block">Verdict</span>
                  <span
                    className={`text-sm font-bold mt-1 inline-flex items-center gap-1 ${
                      selectedRecord.is_fraud || selectedRecord.verdict === 'FRAUD'
                        ? 'text-rose-400'
                        : 'text-emerald-400'
                    }`}
                  >
                    {selectedRecord.verdict}
                  </span>
                </div>

                <div className="p-3 rounded-xl bg-slate-950/50 border border-slate-800">
                  <span className="text-[10px] text-slate-400 uppercase font-semibold block">Fraud Probability</span>
                  <span className="text-sm font-mono font-bold text-white mt-1 block">
                    {(Number(selectedRecord.fraud_probability || 0) * 100).toFixed(3)}%
                  </span>
                </div>

                <div className="p-3 rounded-xl bg-slate-950/50 border border-slate-800">
                  <span className="text-[10px] text-slate-400 uppercase font-semibold block">Model</span>
                  <span className="text-xs font-mono font-semibold text-slate-200 mt-1 block truncate">
                    {selectedRecord.model_name}
                  </span>
                </div>

                <div className="p-3 rounded-xl bg-slate-950/50 border border-slate-800">
                  <span className="text-[10px] text-slate-400 uppercase font-semibold block">Inference Latency</span>
                  <span className="text-sm font-mono text-cyan-300 mt-1 block">
                    {selectedRecord.inference_latency_ms
                      ? `${Number(selectedRecord.inference_latency_ms).toFixed(2)} ms`
                      : '—'}
                  </span>
                </div>
              </div>

              {/* Persistence Metadata */}
              <div className="p-3.5 rounded-xl bg-slate-950/40 border border-slate-800 space-y-1.5 text-xs">
                <span className="text-[11px] font-semibold text-slate-400 uppercase tracking-wider block">
                  Database Record Info
                </span>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 text-[11px] text-slate-300">
                  <div>
                    <span className="text-slate-500">Database UUID: </span>
                    <span className="font-mono text-slate-400">{selectedRecord.id || '—'}</span>
                  </div>
                  <div>
                    <span className="text-slate-500">Persisted At: </span>
                    <span>{formatTimestamp(selectedRecord.created_at || selectedRecord.analysis_timestamp)}</span>
                  </div>
                  <div>
                    <span className="text-slate-500">Status: </span>
                    <span className="text-emerald-400 font-semibold">{selectedRecord.analysis_status || 'SUCCESS'}</span>
                  </div>
                  <div>
                    <span className="text-slate-500">Predicted Class: </span>
                    <span className="font-mono">{selectedRecord.predicted_class}</span>
                  </div>
                </div>
              </div>

              {/* Feature Snapshot */}
              <div className="space-y-2">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold text-slate-300 uppercase tracking-wider flex items-center gap-1.5">
                    <Layers className="w-3.5 h-3.5 text-cyan-400" />
                    Audit Feature Snapshot (30 PCA Dimensions)
                  </span>
                  <span className="text-[11px] text-slate-500">
                    No PAN / CVV credentials stored
                  </span>
                </div>

                {selectedRecord.feature_snapshot &&
                Object.keys(selectedRecord.feature_snapshot).length > 0 ? (
                  <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-5 gap-2 max-h-56 overflow-y-auto p-3 rounded-xl bg-slate-950/80 border border-slate-800/80 font-mono text-[11px]">
                    {Object.entries(selectedRecord.feature_snapshot).map(([key, val]) => (
                      <div
                        key={key}
                        className="p-1.5 rounded bg-slate-900 border border-slate-800 flex justify-between items-center"
                      >
                        <span className="text-slate-400">{key}:</span>
                        <span className="text-slate-200 font-medium">
                          {typeof val === 'number' ? Number(val).toFixed(3) : String(val)}
                        </span>
                      </div>
                    ))}
                  </div>
                ) : (
                  <div className="p-4 rounded-xl bg-slate-950/40 border border-slate-800 text-center text-slate-500 text-xs">
                    No feature snapshot available for this analysis.
                  </div>
                )}
              </div>
            </div>

            {/* Modal Footer */}
            <div className="flex items-center justify-between p-4 border-t border-slate-800 bg-slate-950/70">
              {onLoadTransaction && selectedRecord.feature_snapshot && (
                <button
                  onClick={() => {
                    onLoadTransaction(selectedRecord.feature_snapshot, selectedRecord.transaction_id);
                    setSelectedRecord(null);
                  }}
                  className="px-3.5 py-1.5 rounded-lg bg-cyan-900/60 hover:bg-cyan-800 text-cyan-200 border border-cyan-700 text-xs font-semibold transition"
                >
                  Load Features Into Form
                </button>
              )}
              <button
                onClick={() => setSelectedRecord(null)}
                className="ml-auto px-4 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-medium transition"
              >
                Close
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
