import { useCallback, useEffect, useMemo, useState } from "react";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Database,
  Gauge,
  Info,
  Layers,
  RefreshCw,
  Server,
  Zap,
} from "lucide-react";
import { api } from "../lib/api";
import type { AnalyticsOverviewResponse, QueryTracePoint } from "../types/api";

interface TelemetryDashboardProps {
  token: string;
}

const STEP_COLORS: Record<string, { bar: string; hex: string; label: string }> = {
  embed_query_ms: { bar: "bg-sky-500", hex: "#0ea5e9", label: "Embed" },
  vector_search_ms: { bar: "bg-indigo-500", hex: "#6366f1", label: "pgvector" },
  keyword_search_ms: { bar: "bg-violet-500", hex: "#8b5cf6", label: "BM25/FTS" },
  fusion_ms: { bar: "bg-teal-500", hex: "#14b8a6", label: "RRF" },
  reranking_ms: { bar: "bg-amber-500", hex: "#f59e0b", label: "Rerank" },
  generation_ms: { bar: "bg-rose-500", hex: "#f43f5e", label: "LLM" },
  citation_db_ms: { bar: "bg-zinc-400", hex: "#a1a1aa", label: "Post/DB" },
};

const WATERFALL_KEYS: Array<keyof QueryTracePoint> = [
  "embed_query_ms",
  "vector_search_ms",
  "keyword_search_ms",
  "fusion_ms",
  "reranking_ms",
  "generation_ms",
  "citation_db_ms",
];

function InsightBadge({ severity }: { severity: string }) {
  if (severity === "critical") {
    return <AlertTriangle className="h-4 w-4 text-rose-500 shrink-0" />;
  }
  if (severity === "warning") {
    return <AlertTriangle className="h-4 w-4 text-amber-500 shrink-0" />;
  }
  if (severity === "ok") {
    return <CheckCircle2 className="h-4 w-4 text-emerald-500 shrink-0" />;
  }
  return <Info className="h-4 w-4 text-sky-500 shrink-0" />;
}

export function TelemetryDashboard({ token }: TelemetryDashboardProps) {
  const [windowMinutes, setWindowMinutes] = useState<number>(1440);
  const [refreshSeconds, setRefreshSeconds] = useState<number>(15);
  const [data, setData] = useState<AnalyticsOverviewResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [selectedTraceId, setSelectedTraceId] = useState<string | null>(null);

  // Interactive Load & Capacity Simulator + Live Burst Test Controls
  const [targetRpm, setTargetRpm] = useState<number>(60);
  const [workers, setWorkers] = useState<number>(2);
  const [simEmbedCache, setSimEmbedCache] = useState<boolean>(false);
  const [simTrimContext, setSimTrimContext] = useState<boolean>(false);
  const [simDisableRerank, setSimDisableRerank] = useState<boolean>(false);
  const [simStreaming, setSimStreaming] = useState<boolean>(true);
  const [burstRunning, setBurstRunning] = useState<boolean>(false);
  const [burstResult, setBurstResult] = useState<string | null>(null);

  const runLiveBurstTest = async () => {
    if (burstRunning) return;
    setBurstRunning(true);
    setBurstResult(null);
    const started = performance.now();
    try {
      const promises = Array.from({ length: 5 }, (_, i) =>
        api.askQuestion(token, {
          question:
            i % 2 === 0
              ? "What are the key SLA or RPO targets mentioned in the documents?"
              : "What security or authentication policies are specified?",
        }),
      );
      const settled = await Promise.allSettled(promises);
      const okCount = settled.filter((r) => r.status === "fulfilled").length;
      const wallMs = performance.now() - started;
      setBurstResult(
        `5 parallel queries finished in ${wallMs.toFixed(0)} ms wall time (${okCount}/5 succeeded). Cache & traces updated below.`,
      );
      await fetchMetrics();
    } catch (err) {
      setBurstResult(err instanceof Error ? err.message : "Burst test failed.");
    } finally {
      setBurstRunning(false);
    }
  };

  const fetchMetrics = useCallback(async () => {
    try {
      setError(null);
      const res = await api.getAnalyticsOverview(token, windowMinutes);
      setData(res);
      setSelectedTraceId((prev) => prev ?? res.traces[0]?.query_id ?? null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load telemetry.");
    } finally {
      setLoading(false);
    }
  }, [token, windowMinutes]);

  useEffect(() => {
    setLoading(true);
    void fetchMetrics();
  }, [fetchMetrics]);

  useEffect(() => {
    if (refreshSeconds <= 0) return;
    const id = window.setInterval(() => {
      void fetchMetrics();
    }, refreshSeconds * 1000);
    return () => window.clearInterval(id);
  }, [refreshSeconds, fetchMetrics]);

  const selectedTrace = useMemo(() => {
    if (!data || data.traces.length === 0) return null;
    return data.traces.find((t) => t.query_id === selectedTraceId) ?? data.traces[0];
  }, [data, selectedTraceId]);

  const chartTraces = useMemo(() => {
    if (!data) return [];
    return [...data.traces].slice(0, 24).reverse();
  }, [data]);

  const maxChartMs = useMemo(() => {
    const vals = chartTraces.map((t) => t.total_latency_ms);
    return Math.max(50, ...vals);
  }, [chartTraces]);

  // Capacity & Queueing Projection (M/M/c approximation from measured step timings)
  const sim = useMemo(() => {
    const stepMap = new Map((data?.steps ?? []).map((s) => [s.step_key, s.avg_ms]));
    const hasData = (data?.summary.total_queries ?? 0) > 0;
    const baseEmbed = hasData ? (stepMap.get("embed_query_ms") ?? 180) : 180;
    const baseVec = hasData ? (stepMap.get("vector_search_ms") ?? 25) : 25;
    const baseKw = hasData ? (stepMap.get("keyword_search_ms") ?? 15) : 15;
    const baseFusion = hasData ? (stepMap.get("fusion_ms") ?? 2) : 2;
    const baseRerank = hasData ? (stepMap.get("reranking_ms") ?? 8) : 8;
    const baseLlm = hasData ? (stepMap.get("generation_ms") ?? 1100) : 1100;
    const basePost = hasData ? (stepMap.get("citation_db_ms") ?? 10) : 10;

    const effEmbed = simEmbedCache ? baseEmbed * 0.45 : baseEmbed;
    const effRerank = simDisableRerank ? 0 : baseRerank;
    const effLlm = simTrimContext ? baseLlm * 0.7 : baseLlm;
    const serviceTimeMs = Math.max(10, effEmbed + baseVec + baseKw + baseFusion + effRerank + effLlm + basePost);
    const perceivedTtftMs = effEmbed + baseVec + baseKw + baseFusion + effRerank + (simStreaming ? 180 : effLlm);

    const arrivalRatePerSec = targetRpm / 60;
    const serviceRatePerWorkerPerSec = 1000 / serviceTimeMs;
    const totalCapacityPerSec = workers * serviceRatePerWorkerPerSec;
    const maxSustainableRpm = Math.floor(totalCapacityPerSec * 60);
    const utilization = totalCapacityPerSec > 0 ? arrivalRatePerSec / totalCapacityPerSec : 1;

    // Approximate queueing multiplier 1 / (1 - rho^c) for M/M/c
    let queueWaitMs = 0;
    if (utilization >= 0.98) {
      queueWaitMs = serviceTimeMs * 12;
    } else {
      const rhoPow = Math.pow(Math.max(0, utilization), workers);
      queueWaitMs = (serviceTimeMs * rhoPow) / Math.max(0.02, 1 - utilization) / workers;
    }

    const projectedAvgMs = serviceTimeMs + queueWaitMs;
    const projectedP95Ms = projectedAvgMs * 1.45;
    const concurrentInFlight = arrivalRatePerSec * (projectedAvgMs / 1000);

    return {
      usingMeasured: hasData,
      serviceTimeMs,
      perceivedTtftMs,
      maxSustainableRpm,
      utilizationPct: Math.min(999, utilization * 100),
      queueWaitMs,
      projectedAvgMs,
      projectedP95Ms,
      concurrentInFlight,
      saturated: utilization >= 0.95,
      elevated: utilization >= 0.7 && utilization < 0.95,
    };
  }, [data, targetRpm, workers, simEmbedCache, simTrimContext, simDisableRerank, simStreaming]);

  const waterfallSpans = useMemo(() => {
    if (!selectedTrace) return [];
    let offset = 0;
    return WATERFALL_KEYS.map((key) => {
      const dur = Number(selectedTrace[key] ?? 0);
      const start = offset;
      offset += dur;
      return {
        key,
        label: STEP_COLORS[key]?.label ?? key,
        color: STEP_COLORS[key]?.bar ?? "bg-zinc-400",
        start,
        duration: dur,
      };
    });
  }, [selectedTrace]);

  return (
    <div className="flex-1 overflow-y-auto px-4 sm:px-6 py-5 space-y-5 bg-zinc-50/70 dark:bg-zinc-950/60">
      <div className="max-w-6xl mx-auto space-y-5">
        {/* Grafana-Style Toolbar */}
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-zinc-200/90 dark:border-zinc-800 bg-white dark:bg-zinc-950 px-4 py-3">
          <div className="space-y-1">
            <div className="flex items-center gap-2">
              <Activity className="h-4 w-4 text-emerald-500" />
              <h1 className="text-sm font-semibold tracking-tight">
                RAG Pipeline Observability & Latency Planner
              </h1>
              {refreshSeconds > 0 && (
                <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded bg-emerald-50 dark:bg-emerald-950/50 text-[10px] font-mono font-medium text-emerald-700 dark:text-emerald-300 border border-emerald-200/70 dark:border-emerald-900">
                  <span className="h-1.5 w-1.5 rounded-full bg-emerald-500 animate-pulse" />
                  LIVE
                </span>
              )}
            </div>
            {data && (
              <div className="flex flex-wrap items-center gap-1.5 font-mono text-[10px] text-zinc-500">
                <span>llm={String(data.active_config.llm_model)}</span>
                <span>·</span>
                <span>embed={String(data.active_config.embedding_provider)}({String(data.active_config.embedding_dimension)}d)</span>
                <span>·</span>
                <span>lexical={String(data.active_config.keyword_backend)}</span>
                <span>·</span>
                <span>rerank={data.active_config.reranker_enabled ? String(data.active_config.reranker_provider) : "off"}</span>
              </div>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {/* Time Window Selector */}
            <div className="inline-flex rounded-lg border border-zinc-200 dark:border-zinc-800 p-0.5 bg-zinc-50 dark:bg-zinc-900 text-[11px]">
              {[
                { label: "15m", value: 15 },
                { label: "1h", value: 60 },
                { label: "24h", value: 1440 },
                { label: "All", value: 0 },
              ].map((opt) => (
                <button
                  key={opt.label}
                  type="button"
                  onClick={() => setWindowMinutes(opt.value)}
                  className={`px-2 py-1 rounded-md font-mono transition-colors cursor-pointer ${
                    windowMinutes === opt.value
                      ? "bg-white dark:bg-zinc-800 text-zinc-900 dark:text-zinc-100 shadow-2xs"
                      : "text-zinc-500 hover:text-zinc-800 dark:hover:text-zinc-200"
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>

            {/* Auto-refresh interval */}
            <select
              aria-label="Auto refresh interval"
              value={refreshSeconds}
              onChange={(e) => setRefreshSeconds(Number(e.target.value))}
              className="h-8 rounded-lg border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-zinc-900 px-2 font-mono text-[11px] text-zinc-700 dark:text-zinc-300 cursor-pointer"
            >
              <option value={0}>Refresh: Off</option>
              <option value={5}>Every 5s</option>
              <option value={15}>Every 15s</option>
              <option value={30}>Every 30s</option>
            </select>

            <button
              type="button"
              onClick={() => void runLiveBurstTest()}
              disabled={burstRunning || (data?.corpus.completed_documents ?? 0) === 0}
              title="Fire 5 parallel queries against your documents to measure live concurrency"
              className="h-8 px-2.5 rounded-lg border border-zinc-900 dark:border-zinc-100 bg-zinc-900 dark:bg-zinc-100 text-white dark:text-zinc-900 hover:opacity-90 disabled:opacity-40 inline-flex items-center gap-1.5 text-[11px] font-medium cursor-pointer disabled:cursor-not-allowed"
            >
              <Zap className={`h-3 w-3 ${burstRunning ? "animate-pulse" : ""}`} />
              <span>{burstRunning ? "Running 5x Burst..." : "Run 5x Burst Test"}</span>
            </button>

            <button
              type="button"
              onClick={() => void fetchMetrics()}
              className="h-8 px-2.5 rounded-lg border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-zinc-900 hover:bg-zinc-100 dark:hover:bg-zinc-800 inline-flex items-center gap-1.5 text-[11px] font-medium cursor-pointer"
            >
              <RefreshCw className={`h-3 w-3 ${loading ? "animate-spin" : ""}`} />
              <span>Refresh</span>
            </button>
          </div>
        </div>

        {burstResult && (
          <div className="rounded-xl border border-emerald-200 dark:border-emerald-900 bg-emerald-50 dark:bg-emerald-950/40 p-3 text-xs text-emerald-800 dark:text-emerald-200 font-mono">
            {burstResult}
          </div>
        )}

        {error && (
          <div className="rounded-xl border border-rose-200 dark:border-rose-900 bg-rose-50 dark:bg-rose-950/40 p-3 text-xs text-rose-700 dark:text-rose-300">
            {error}
          </div>
        )}

        {data && (
          <>
            {/* KPI Summary Row */}
            <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
              <div className="rounded-xl border border-zinc-200/90 dark:border-zinc-800 bg-white dark:bg-zinc-950 p-4">
                <div className="flex items-center justify-between text-[11px] text-zinc-500">
                  <span>Total Queries</span>
                  <Layers className="h-3.5 w-3.5 text-zinc-400" />
                </div>
                <p className="mt-1.5 font-mono text-2xl font-semibold tabular-nums">
                  {data.summary.total_queries}
                </p>
                <p className="mt-1 font-mono text-[11px] text-zinc-500">
                  {data.summary.answered_queries} answered · {data.summary.refused_queries} refused
                </p>
              </div>

              <div className="rounded-xl border border-zinc-200/90 dark:border-zinc-800 bg-white dark:bg-zinc-950 p-4">
                <div className="flex items-center justify-between text-[11px] text-zinc-500">
                  <span>p95 Latency</span>
                  <Gauge className="h-3.5 w-3.5 text-zinc-400" />
                </div>
                <p className="mt-1.5 font-mono text-2xl font-semibold tabular-nums">
                  {data.summary.p95_ms.toFixed(1)} <span className="text-xs font-normal text-zinc-400">ms</span>
                </p>
                <p className="mt-1 font-mono text-[11px] text-zinc-500">
                  p50 {data.summary.p50_ms.toFixed(0)} ms · p99 {data.summary.p99_ms.toFixed(0)} ms
                </p>
              </div>

              <div className="rounded-xl border border-zinc-200/90 dark:border-zinc-800 bg-white dark:bg-zinc-950 p-4">
                <div className="flex items-center justify-between text-[11px] text-zinc-500">
                  <span>Throughput, Cost &amp; Cache</span>
                  <Zap className="h-3.5 w-3.5 text-zinc-400" />
                </div>
                <p className="mt-1.5 font-mono text-2xl font-semibold tabular-nums">
                  {data.summary.queries_per_minute} <span className="text-xs font-normal text-zinc-400">RPM</span>
                </p>
                <p className="mt-1 font-mono text-[11px] text-zinc-500">
                  ${data.summary.estimated_cost_usd.toFixed(4)} · emb cache {data.cache_stats.hit_rate_pct}% ({data.cache_stats.hits}/{data.cache_stats.hits + data.cache_stats.misses})
                </p>
              </div>

              <div className="rounded-xl border border-zinc-200/90 dark:border-zinc-800 bg-white dark:bg-zinc-950 p-4">
                <div className="flex items-center justify-between text-[11px] text-zinc-500">
                  <span>Corpus & Ingestion</span>
                  <Database className="h-3.5 w-3.5 text-zinc-400" />
                </div>
                <p className="mt-1.5 font-mono text-2xl font-semibold tabular-nums">
                  {data.corpus.total_chunks} <span className="text-xs font-normal text-zinc-400">chunks</span>
                </p>
                <p className="mt-1 font-mono text-[11px] text-zinc-500">
                  {data.corpus.completed_documents} PDFs · avg {data.corpus.avg_ingestion_ms.toFixed(0)} ms
                </p>
              </div>
            </div>

            {/* Automated Bottleneck & Latency Reduction Insights */}
            <div className="grid gap-2.5 md:grid-cols-2">
              {data.insights.map((insight, idx) => (
                <div
                  key={`${insight.title}-${idx}`}
                  className="rounded-xl border border-zinc-200/90 dark:border-zinc-800 bg-white dark:bg-zinc-950 p-3.5 flex items-start gap-3"
                >
                  <InsightBadge severity={insight.severity} />
                  <div className="min-w-0 flex-1 space-y-1">
                    <div className="flex items-center justify-between gap-2">
                      <h2 className="text-xs font-semibold text-zinc-900 dark:text-zinc-100">
                        {insight.title}
                      </h2>
                      <span className="font-mono text-[10px] px-1.5 py-0.5 rounded bg-zinc-100 dark:bg-zinc-900 text-zinc-600 dark:text-zinc-400 shrink-0">
                        {insight.estimated_impact}
                      </span>
                    </div>
                    <p className="text-[11px] leading-relaxed text-zinc-500 dark:text-zinc-400">
                      {insight.detail}
                    </p>
                  </div>
                </div>
              ))}
            </div>

            {/* Step Breakdown + Stacked Time-Series Chart */}
            <div className="grid gap-4 lg:grid-cols-12">
              {/* Step-by-Step Latency Share */}
              <section className="lg:col-span-5 rounded-xl border border-zinc-200/90 dark:border-zinc-800 bg-white dark:bg-zinc-950 p-4 space-y-3">
                <div className="flex items-center justify-between">
                  <h2 className="text-xs font-semibold">Step-by-Step Time Breakdown</h2>
                  <span className="font-mono text-[10px] text-zinc-400">avg / p95 / share</span>
                </div>

                <div className="space-y-2.5">
                  {data.steps.map((step) => {
                    const colorMeta = STEP_COLORS[step.step_key] ?? { bar: "bg-zinc-500" };
                    return (
                      <div key={step.step_key} className="space-y-1">
                        <div className="flex items-center justify-between text-[11px]">
                          <span className="font-medium text-zinc-700 dark:text-zinc-300 flex items-center gap-1.5">
                            <span className={`h-2 w-2 rounded-xs ${colorMeta.bar}`} />
                            {step.label}
                          </span>
                          <span className="font-mono text-zinc-500 tabular-nums">
                            {step.avg_ms.toFixed(1)} ms · p95 {step.p95_ms.toFixed(0)} ·{" "}
                            <strong className="text-zinc-900 dark:text-zinc-100">{step.share_pct}%</strong>
                          </span>
                        </div>
                        <div className="h-2 w-full rounded-full bg-zinc-100 dark:bg-zinc-900 overflow-hidden">
                          <div
                            className={`h-full rounded-full ${colorMeta.bar} transition-all`}
                            style={{ width: `${Math.max(step.avg_ms > 0 ? 2 : 0, step.share_pct)}%` }}
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>
              </section>

              {/* Stacked Latency Bar Chart */}
              <section className="lg:col-span-7 rounded-xl border border-zinc-200/90 dark:border-zinc-800 bg-white dark:bg-zinc-950 p-4 flex flex-col justify-between space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h2 className="text-xs font-semibold">
                    Per-Request Latency Timeline (click a bar to inspect waterfall)
                  </h2>
                  <div className="flex flex-wrap gap-2 text-[10px] font-mono text-zinc-500">
                    {WATERFALL_KEYS.map((key) => (
                      <span key={key} className="inline-flex items-center gap-1">
                        <span
                          className="h-2 w-2 rounded-xs"
                          style={{ backgroundColor: STEP_COLORS[key].hex }}
                        />
                        {STEP_COLORS[key].label}
                      </span>
                    ))}
                  </div>
                </div>

                {chartTraces.length === 0 ? (
                  <div className="h-44 flex items-center justify-center text-xs text-zinc-400">
                    No queries recorded in this time window yet.
                  </div>
                ) : (
                  <div className="h-48 flex items-end gap-1.5 pt-4 pb-1 px-1 border-b border-zinc-200/70 dark:border-zinc-800/70">
                    {chartTraces.map((trace) => {
                      const heightPct = Math.max(8, (trace.total_latency_ms / maxChartMs) * 100);
                      const isSelected = selectedTrace?.query_id === trace.query_id;
                      const sumSteps = Math.max(
                        0.01,
                        WATERFALL_KEYS.reduce((acc, k) => acc + Number(trace[k] ?? 0), 0),
                      );
                      return (
                        <button
                          key={trace.query_id}
                          type="button"
                          onClick={() => setSelectedTraceId(trace.query_id)}
                          title={`${trace.question}\nTotal: ${trace.total_latency_ms.toFixed(1)} ms`}
                          className={`flex-1 min-w-[10px] max-w-[28px] h-full flex flex-col justify-end group cursor-pointer focus:outline-none`}
                        >
                          <div
                            className={`w-full rounded-t-sm overflow-hidden flex flex-col-reverse transition-all ${
                              isSelected ? "ring-2 ring-zinc-900 dark:ring-zinc-100" : "opacity-85 group-hover:opacity-100"
                            }`}
                            style={{ height: `${heightPct}%` }}
                          >
                            {WATERFALL_KEYS.map((key) => {
                              const val = Number(trace[key] ?? 0);
                              const segPct = (val / sumSteps) * 100;
                              if (segPct <= 0.3) return null;
                              return (
                                <div
                                  key={key}
                                  style={{
                                    height: `${segPct}%`,
                                    backgroundColor: STEP_COLORS[key].hex,
                                  }}
                                />
                              );
                            })}
                          </div>
                        </button>
                      );
                    })}
                  </div>
                )}

                <div className="flex justify-between font-mono text-[10px] text-zinc-400">
                  <span>Older requests</span>
                  <span>Peak: {maxChartMs.toFixed(0)} ms</span>
                  <span>Latest</span>
                </div>
              </section>
            </div>

            {/* Request Waterfall Trace Inspector (Grafana Tempo Style) */}
            <section className="rounded-xl border border-zinc-200/90 dark:border-zinc-800 bg-white dark:bg-zinc-950 p-4 space-y-3">
              <div className="flex items-center justify-between">
                <h2 className="text-xs font-semibold">Request Step Waterfall Inspector</h2>
                {selectedTrace && (
                  <span className="font-mono text-[11px] text-zinc-500">
                    request_id={selectedTrace.request_id.slice(0, 12)} · {selectedTrace.total_latency_ms.toFixed(2)} ms ·{" "}
                    {selectedTrace.total_tokens} tokens
                  </span>
                )}
              </div>

              {data.traces.length === 0 ? (
                <p className="text-xs text-zinc-400 py-4">Ask a question in Workspace to inspect live request spans.</p>
              ) : (
                <div className="grid gap-4 lg:grid-cols-12">
                  <div className="lg:col-span-5 max-h-64 overflow-y-auto divide-y divide-zinc-100 dark:divide-zinc-900 border border-zinc-200/70 dark:border-zinc-800/70 rounded-lg">
                    {data.traces.map((trace) => {
                      const active = selectedTrace?.query_id === trace.query_id;
                      return (
                        <button
                          key={trace.query_id}
                          type="button"
                          onClick={() => setSelectedTraceId(trace.query_id)}
                          className={`w-full text-left px-3 py-2 text-xs flex items-center justify-between gap-2 transition-colors cursor-pointer ${
                            active
                              ? "bg-zinc-100 dark:bg-zinc-900 text-zinc-900 dark:text-zinc-100"
                              : "hover:bg-zinc-50 dark:hover:bg-zinc-900/50 text-zinc-600 dark:text-zinc-400"
                          }`}
                        >
                          <span className="truncate font-medium">{trace.question}</span>
                          <span className="font-mono text-[11px] shrink-0 tabular-nums">
                            {trace.total_latency_ms.toFixed(0)} ms
                          </span>
                        </button>
                      );
                    })}
                  </div>

                  {selectedTrace && (
                    <div className="lg:col-span-7 space-y-2">
                      {waterfallSpans.map((span) => {
                        const denom = Math.max(
                          1,
                          waterfallSpans.reduce((acc, item) => acc + item.duration, 0),
                        );
                        const leftPct = (span.start / denom) * 100;
                        const widthPct = Math.max(span.duration > 0 ? 1.5 : 0.4, (span.duration / denom) * 100);
                        return (
                          <div key={span.key} className="grid grid-cols-12 items-center gap-2 text-[11px]">
                            <span className="col-span-4 sm:col-span-3 truncate text-zinc-600 dark:text-zinc-400">
                              {span.label}
                            </span>
                            <div className="col-span-6 sm:col-span-7 h-5 rounded bg-zinc-100 dark:bg-zinc-900 relative overflow-hidden">
                              <div
                                className={`absolute top-1 bottom-1 rounded-xs ${span.color}`}
                                style={{ left: `${leftPct}%`, width: `${widthPct}%` }}
                              />
                            </div>
                            <span className="col-span-2 text-right font-mono text-zinc-700 dark:text-zinc-300 tabular-nums">
                              {span.duration.toFixed(1)} ms
                            </span>
                          </div>
                        );
                      })}
                    </div>
                  )}
                </div>
              )}
            </section>

            {/* Interactive Load & Concurrency Capacity Simulator */}
            <section className="rounded-xl border border-zinc-200/90 dark:border-zinc-800 bg-white dark:bg-zinc-950 p-4 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h2 className="text-xs font-semibold flex items-center gap-1.5">
                    <Server className="h-3.5 w-3.5 text-zinc-500" />
                    High-Load & Concurrency Simulator (&ldquo;What happens if traffic spikes?&rdquo;)
                  </h2>
                  <p className="text-[11px] text-zinc-500 mt-0.5">
                    Models M/M/c queueing &amp; worker saturation from your{" "}
                    {sim.usingMeasured ? "actual measured" : "baseline"} step timings.
                  </p>
                </div>

                <span
                  className={`font-mono text-[11px] px-2.5 py-1 rounded-full border ${
                    sim.saturated
                      ? "bg-rose-50 dark:bg-rose-950/50 text-rose-700 dark:text-rose-300 border-rose-200 dark:border-rose-900"
                      : sim.elevated
                        ? "bg-amber-50 dark:bg-amber-950/50 text-amber-700 dark:text-amber-300 border-amber-200 dark:border-amber-900"
                        : "bg-emerald-50 dark:bg-emerald-950/50 text-emerald-700 dark:text-emerald-300 border-emerald-200 dark:border-emerald-900"
                  }`}
                >
                  {sim.saturated
                    ? "SATURATED — Requests Queuing"
                    : sim.elevated
                      ? "ELEVATED — Approaching Saturation"
                      : "HEALTHY — Headroom Available"}
                </span>
              </div>

              <div className="grid gap-4 lg:grid-cols-12">
                <div className="lg:col-span-6 space-y-3">
                  <div>
                    <div className="flex justify-between text-xs mb-1">
                      <span className="text-zinc-600 dark:text-zinc-400">Incoming Request Rate</span>
                      <span className="font-mono font-semibold">{targetRpm} RPM</span>
                    </div>
                    <input
                      type="range"
                      min={5}
                      max={600}
                      step={5}
                      value={targetRpm}
                      onChange={(e) => setTargetRpm(Number(e.target.value))}
                      className="w-full accent-zinc-900 dark:accent-zinc-100 cursor-pointer"
                    />
                  </div>

                  <div>
                    <div className="flex justify-between text-xs mb-1">
                      <span className="text-zinc-600 dark:text-zinc-400">API Workers (Uvicorn / Replicas)</span>
                      <span className="font-mono font-semibold">{workers} worker{workers > 1 ? "s" : ""}</span>
                    </div>
                    <input
                      type="range"
                      min={1}
                      max={16}
                      step={1}
                      value={workers}
                      onChange={(e) => setWorkers(Number(e.target.value))}
                      className="w-full accent-zinc-900 dark:accent-zinc-100 cursor-pointer"
                    />
                  </div>

                  <div className="pt-1 flex flex-wrap gap-2">
                    {[
                      {
                        label: "Embedding Cache (-55% embed)",
                        checked: simEmbedCache,
                        toggle: () => setSimEmbedCache((v) => !v),
                      },
                      {
                        label: "Trim Context (-30% LLM)",
                        checked: simTrimContext,
                        toggle: () => setSimTrimContext((v) => !v),
                      },
                      {
                        label: "Skip Reranker",
                        checked: simDisableRerank,
                        toggle: () => setSimDisableRerank((v) => !v),
                      },
                      {
                        label: "SSE Streaming TTFT",
                        checked: simStreaming,
                        toggle: () => setSimStreaming((v) => !v),
                      },
                    ].map((opt) => (
                      <button
                        key={opt.label}
                        type="button"
                        onClick={opt.toggle}
                        className={`px-2.5 py-1 rounded-lg border text-[11px] font-medium transition-colors cursor-pointer ${
                          opt.checked
                            ? "bg-zinc-900 text-white border-zinc-900 dark:bg-zinc-100 dark:text-zinc-900 dark:border-zinc-100"
                            : "bg-zinc-50 dark:bg-zinc-900 border-zinc-200 dark:border-zinc-800 text-zinc-600 dark:text-zinc-400"
                        }`}
                      >
                        {opt.label}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="lg:col-span-6 grid grid-cols-2 gap-2.5">
                  <div className="rounded-lg border border-zinc-200/80 dark:border-zinc-800 p-3 bg-zinc-50/70 dark:bg-zinc-900/50">
                    <span className="text-[11px] text-zinc-500">Projected p95 Latency</span>
                    <p className="mt-1 font-mono text-lg font-semibold tabular-nums">
                      {sim.projectedP95Ms.toFixed(0)} ms
                    </p>
                    <p className="font-mono text-[10px] text-zinc-400">
                      Queue wait: {sim.queueWaitMs.toFixed(0)} ms
                    </p>
                  </div>

                  <div className="rounded-lg border border-zinc-200/80 dark:border-zinc-800 p-3 bg-zinc-50/70 dark:bg-zinc-900/50">
                    <span className="text-[11px] text-zinc-500">Perceived First Token</span>
                    <p className="mt-1 font-mono text-lg font-semibold tabular-nums">
                      {(sim.perceivedTtftMs + sim.queueWaitMs).toFixed(0)} ms
                    </p>
                    <p className="font-mono text-[10px] text-zinc-400">
                      Service time: {sim.serviceTimeMs.toFixed(0)} ms
                    </p>
                  </div>

                  <div className="rounded-lg border border-zinc-200/80 dark:border-zinc-800 p-3 bg-zinc-50/70 dark:bg-zinc-900/50">
                    <span className="text-[11px] text-zinc-500">Worker Utilization</span>
                    <p className="mt-1 font-mono text-lg font-semibold tabular-nums">
                      {sim.utilizationPct.toFixed(0)}%
                    </p>
                    <p className="font-mono text-[10px] text-zinc-400">
                      ~{sim.concurrentInFlight.toFixed(1)} concurrent reqs
                    </p>
                  </div>

                  <div className="rounded-lg border border-zinc-200/80 dark:border-zinc-800 p-3 bg-zinc-50/70 dark:bg-zinc-900/50">
                    <span className="text-[11px] text-zinc-500">Max Sustainable Load</span>
                    <p className="mt-1 font-mono text-lg font-semibold tabular-nums">
                      {sim.maxSustainableRpm} RPM
                    </p>
                    <p className="font-mono text-[10px] text-zinc-400">
                      With {workers} sync worker{workers > 1 ? "s" : ""}
                    </p>
                  </div>
                </div>
              </div>
            </section>

            {/* HTTP Endpoint Latency Table */}
            <section className="rounded-xl border border-zinc-200/90 dark:border-zinc-800 bg-white dark:bg-zinc-950 p-4 space-y-3">
              <div className="flex items-center justify-between">
                <h2 className="text-xs font-semibold flex items-center gap-1.5">
                  <Cpu className="h-3.5 w-3.5 text-zinc-500" />
                  Live HTTP Route Latency (In-Process Ring Buffer)
                </h2>
                <span className="font-mono text-[10px] text-zinc-400">
                  {data.endpoints.length} active endpoints
                </span>
              </div>

              {data.endpoints.length === 0 ? (
                <p className="text-xs text-zinc-400">No HTTP API traffic recorded yet in this worker process.</p>
              ) : (
                <div className="overflow-x-auto">
                  <table className="w-full text-left font-mono text-[11px]">
                    <thead className="border-b border-zinc-200/80 dark:border-zinc-800 text-zinc-400">
                      <tr>
                        <th className="py-2 pr-3 font-medium">Route</th>
                        <th className="py-2 px-3 font-medium text-right">Requests</th>
                        <th className="py-2 px-3 font-medium text-right">Errors</th>
                        <th className="py-2 px-3 font-medium text-right">Avg (ms)</th>
                        <th className="py-2 px-3 font-medium text-right">p95 (ms)</th>
                        <th className="py-2 pl-3 font-medium text-right">Max (ms)</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-zinc-100 dark:divide-zinc-900">
                      {data.endpoints.map((ep) => (
                        <tr key={`${ep.method}-${ep.path}`}>
                          <td className="py-2 pr-3 text-zinc-800 dark:text-zinc-200">
                            <span className="inline-block w-14 text-zinc-400">{ep.method}</span>
                            {ep.path}
                          </td>
                          <td className="py-2 px-3 text-right tabular-nums">{ep.count}</td>
                          <td className="py-2 px-3 text-right tabular-nums text-rose-500">
                            {ep.error_count}
                          </td>
                          <td className="py-2 px-3 text-right tabular-nums">{ep.avg_ms.toFixed(1)}</td>
                          <td className="py-2 px-3 text-right tabular-nums font-medium">
                            {ep.p95_ms.toFixed(1)}
                          </td>
                          <td className="py-2 pl-3 text-right tabular-nums text-zinc-500">
                            {ep.max_ms.toFixed(1)}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </section>

            {/* Reproducible 48-Question Evaluation Matrix */}
            {data.evaluation_benchmarks.length > 0 && (
              <section className="rounded-xl border border-zinc-200/90 dark:border-zinc-800 bg-white dark:bg-zinc-950 p-4 space-y-3">
                <div className="flex items-center justify-between">
                  <h2 className="text-xs font-semibold">
                    Offline RAG Evaluation Matrix (48-Question Benchmark A–D)
                  </h2>
                  <span className="font-mono text-[10px] text-zinc-400">
                    evaluation/results/experiment_results.json
                  </span>
                </div>
                <div className="overflow-x-auto">
                  <table className="w-full text-left font-mono text-[11px]">
                    <thead className="border-b border-zinc-200/80 dark:border-zinc-800 text-zinc-400">
                      <tr>
                        <th className="py-2 pr-3 font-medium">Exp</th>
                        <th className="py-2 px-3 font-medium">Chunk Size</th>
                        <th className="py-2 px-3 font-medium">Reranking</th>
                        <th className="py-2 px-3 font-medium text-right">Hit@5</th>
                        <th className="py-2 px-3 font-medium text-right">MRR</th>
                        <th className="py-2 px-3 font-medium text-right">Faithfulness</th>
                        <th className="py-2 px-3 font-medium text-right">Refusal Acc</th>
                        <th className="py-2 pl-3 font-medium text-right">Avg (ms)</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-zinc-100 dark:divide-zinc-900">
                      {data.evaluation_benchmarks.map((row) => (
                        <tr key={row.experiment}>
                          <td className="py-2 pr-3 font-semibold">{row.experiment}</td>
                          <td className="py-2 px-3 tabular-nums">{row.chunk_size}</td>
                          <td className="py-2 px-3">{row.rerank_enabled ? "Enabled" : "Disabled"}</td>
                          <td className="py-2 px-3 text-right tabular-nums">{row.hit_rate_at_k.toFixed(4)}</td>
                          <td className="py-2 px-3 text-right tabular-nums font-medium">{row.mrr.toFixed(4)}</td>
                          <td className="py-2 px-3 text-right tabular-nums">{row.faithfulness.toFixed(4)}</td>
                          <td className="py-2 px-3 text-right tabular-nums">{row.refusal_accuracy.toFixed(4)}</td>
                          <td className="py-2 pl-3 text-right tabular-nums text-zinc-500">
                            {row.avg_total_latency_ms.toFixed(2)}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </section>
            )}
          </>
        )}
      </div>
    </div>
  );
}
