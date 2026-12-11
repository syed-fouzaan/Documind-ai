import { useState } from "react";
import { AlertCircle, CheckCircle2, ChevronDown, ChevronUp, FileText } from "lucide-react";
import type { Citation, QueryResponse } from "../types/api";

export interface ConversationTurn {
  id: string;
  question: string;
  response: QueryResponse;
}

interface ChatMessageProps {
  turn: ConversationTurn;
  activeCitationKey: string | null;
  onSelectCitation: (citation: Citation) => void;
}

export function ChatMessage({ turn, activeCitationKey, onSelectCitation }: ChatMessageProps) {
  const [showScores, setShowScores] = useState(false);
  const { question, response } = turn;
  const isRefusal = response.status === "insufficient_context";

  return (
    <article className="space-y-4 py-6 border-b border-zinc-200/70 dark:border-zinc-800/70 last:border-b-0">
      {/* User Question */}
      <div className="flex justify-end">
        <div className="max-w-[82%] rounded-2xl rounded-br-sm bg-zinc-900 dark:bg-zinc-100 text-white dark:text-zinc-900 px-4 py-2.5 text-sm leading-relaxed">
          {question}
        </div>
      </div>

      {/* Assistant Grounded Answer */}
      <div className="space-y-3">
        <div className="flex items-center gap-2">
          {isRefusal ? (
            <span className="inline-flex items-center gap-1.5 text-[11px] font-medium px-2 py-0.5 rounded-full bg-amber-50 dark:bg-amber-950/50 text-amber-700 dark:text-amber-300 border border-amber-200/80 dark:border-amber-900/60">
              <AlertCircle className="h-3 w-3" />
              Insufficient context
            </span>
          ) : (
            <span className="inline-flex items-center gap-1.5 text-[11px] font-medium px-2 py-0.5 rounded-full bg-emerald-50 dark:bg-emerald-950/40 text-emerald-700 dark:text-emerald-300 border border-emerald-200/80 dark:border-emerald-900/60">
              <CheckCircle2 className="h-3 w-3" />
              Grounded answer
            </span>
          )}
        </div>

        <p className="text-[15px] leading-[1.7] text-zinc-800 dark:text-zinc-200 max-w-[68ch] whitespace-pre-wrap">
          {response.answer}
        </p>

        {/* Citations */}
        {response.citations.length > 0 && (
          <div className="pt-1 flex flex-wrap gap-2">
            {response.citations.map((citation, idx) => {
              const key = `${citation.chunk_id}-${idx}`;
              const isActive = activeCitationKey === citation.chunk_id;
              return (
                <button
                  key={key}
                  type="button"
                  onClick={() => onSelectCitation(citation)}
                  className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg border text-xs transition-all cursor-pointer ${
                    isActive
                      ? "bg-zinc-900 text-white border-zinc-900 dark:bg-zinc-100 dark:text-zinc-900 dark:border-zinc-100"
                      : "bg-white dark:bg-zinc-900 border-zinc-200 dark:border-zinc-800 text-zinc-700 dark:text-zinc-300 hover:border-zinc-400 dark:hover:border-zinc-600"
                  }`}
                >
                  <span className="font-mono text-[10px] opacity-70">[{idx + 1}]</span>
                  <FileText className="h-3 w-3 shrink-0 opacity-75" />
                  <span className="truncate max-w-[180px] font-medium">{citation.filename}</span>
                  <span className="font-mono text-[11px] opacity-70">p.{citation.page_number}</span>
                </button>
              );
            })}
          </div>
        )}

        {/* Telemetry & Retrieval Breakdown Toggle */}
        <div className="pt-1">
          <button
            type="button"
            onClick={() => setShowScores((prev) => !prev)}
            className="inline-flex items-center gap-1.5 font-mono text-[11px] text-zinc-400 dark:text-zinc-500 hover:text-zinc-700 dark:hover:text-zinc-300 transition-colors cursor-pointer"
          >
            <span>
              {response.total_latency_ms.toFixed(1)} ms total · {response.retrieval_latency_ms.toFixed(1)} ms retrieval
              {response.reranking_latency_ms > 0 ? ` · ${response.reranking_latency_ms.toFixed(1)} ms rerank` : ""}
            </span>
            {response.retrieval_details.length > 0 &&
              (showScores ? <ChevronUp className="h-3 w-3" /> : <ChevronDown className="h-3 w-3" />)}
          </button>

          {showScores && response.retrieval_details.length > 0 && (
            <div className="mt-2.5 overflow-x-auto rounded-xl border border-zinc-200/80 dark:border-zinc-800 bg-white dark:bg-zinc-950">
              <table className="w-full text-left font-mono text-[11px]">
                <thead className="border-b border-zinc-200/80 dark:border-zinc-800 text-zinc-400 dark:text-zinc-500">
                  <tr>
                    <th className="px-3 py-2 font-medium">Page</th>
                    <th className="px-3 py-2 font-medium">Vector</th>
                    <th className="px-3 py-2 font-medium">BM25</th>
                    <th className="px-3 py-2 font-medium">RRF</th>
                    <th className="px-3 py-2 font-medium">Rerank</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-zinc-100 dark:divide-zinc-900 text-zinc-700 dark:text-zinc-300">
                  {response.retrieval_details.map((row) => (
                    <tr key={row.chunk_id}>
                      <td className="px-3 py-1.5">p.{row.page_number}</td>
                      <td className="px-3 py-1.5">{row.vector_score !== null ? row.vector_score.toFixed(4) : "—"}</td>
                      <td className="px-3 py-1.5">{row.keyword_score !== null ? row.keyword_score.toFixed(4) : "—"}</td>
                      <td className="px-3 py-1.5">{row.rrf_score.toFixed(5)}</td>
                      <td className="px-3 py-1.5">{row.rerank_score !== null ? row.rerank_score.toFixed(4) : "—"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>
    </article>
  );
}
