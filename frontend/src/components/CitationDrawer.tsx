import { useEffect, useRef, useState } from "react";
import * as pdfjsLib from "pdfjs-dist";
import { FileText, Loader2, X } from "lucide-react";
import { api } from "../lib/api";
import type { BoundingBox, Citation, DocumentChunk } from "../types/api";

pdfjsLib.GlobalWorkerOptions.workerSrc = new URL(
  "pdfjs-dist/build/pdf.worker.min.mjs",
  import.meta.url,
).toString();

interface CitationDrawerProps {
  token: string;
  citation: Citation | null;
  onClose: () => void;
}

export function CitationDrawer({ token, citation, onClose }: CitationDrawerProps) {
  const [tab, setTab] = useState<"pdf" | "passage">("pdf");
  const [chunks, setChunks] = useState<DocumentChunk[]>([]);
  const [loadingChunks, setLoadingChunks] = useState(false);
  const [loadingPdf, setLoadingPdf] = useState(false);
  const [pageSize, setPageSize] = useState<{ width: number; height: number } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    if (!citation) return;
    let active = true;
    setError(null);
    setLoadingChunks(true);
    api
      .getDocumentChunks(token, citation.document_id)
      .then((res) => {
        if (active) setChunks(res.chunks);
      })
      .catch((err) => {
        if (active) setError(err instanceof Error ? err.message : "Unable to load source chunks.");
      })
      .finally(() => {
        if (active) setLoadingChunks(false);
      });

    return () => {
      active = false;
    };
  }, [token, citation]);

  useEffect(() => {
    if (!citation || tab !== "pdf") return;
    let active = true;
    setLoadingPdf(true);
    setError(null);
    setPageSize(null);

    api
      .fetchDocumentPdfBytes(token, citation.document_id)
      .then(async (buffer) => {
        if (!active) return;
        const loadingTask = pdfjsLib.getDocument({ data: new Uint8Array(buffer) });
        const pdf = await loadingTask.promise;
        if (!active) {
          await loadingTask.destroy();
          return;
        }
        const targetPageNum = Math.min(Math.max(1, citation.page_number), pdf.numPages);
        const page = await pdf.getPage(targetPageNum);
        const containerWidth = 368;
        const baseViewport = page.getViewport({ scale: 1 });
        const scale = containerWidth / baseViewport.width;
        const viewport = page.getViewport({ scale });

        const canvas = canvasRef.current;
        if (canvas && active) {
          const dpr = window.devicePixelRatio || 1;
          canvas.width = Math.floor(viewport.width * dpr);
          canvas.height = Math.floor(viewport.height * dpr);
          canvas.style.width = `${viewport.width}px`;
          canvas.style.height = `${viewport.height}px`;
          const ctx = canvas.getContext("2d");
          if (ctx) {
            ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
            await page.render({ canvasContext: ctx, canvas, viewport }).promise;
            if (active) {
              setPageSize({ width: viewport.width, height: viewport.height });
            }
          }
        }
        await loadingTask.destroy();
      })
      .catch((err) => {
        if (active) {
          setError(err instanceof Error ? err.message : "Unable to render PDF page.");
        }
      })
      .finally(() => {
        if (active) setLoadingPdf(false);
      });

    return () => {
      active = false;
    };
  }, [token, citation, tab]);

  if (!citation) return null;

  const citedChunk = chunks.find((c) => c.id === citation.chunk_id);
  const pageChunks = chunks.filter((c) => c.page_number === citation.page_number);
  const highlightBoxes: BoundingBox[] =
    citation.bboxes && citation.bboxes.length > 0
      ? citation.bboxes
      : citedChunk?.bboxes ?? [];

  return (
    <aside className="w-full sm:w-[416px] xl:w-[448px] h-full flex flex-col bg-white dark:bg-zinc-950 border-l border-zinc-200/80 dark:border-zinc-800/80 shrink-0">
      <div className="h-14 px-4 flex items-center justify-between border-b border-zinc-200/70 dark:border-zinc-800/70 shrink-0">
        <div className="min-w-0">
          <div className="flex items-center gap-2">
            <FileText className="h-3.5 w-3.5 text-zinc-500 shrink-0" />
            <h2 className="text-xs font-semibold truncate">{citation.filename}</h2>
          </div>
          <p className="font-mono text-[10px] text-zinc-400 mt-0.5">
            Page {citation.page_number} · chunk {citation.chunk_id.slice(0, 8)}
          </p>
        </div>

        <button
          type="button"
          onClick={onClose}
          aria-label="Close source inspector"
          className="h-8 w-8 rounded-md flex items-center justify-center text-zinc-500 hover:text-zinc-900 dark:hover:text-zinc-100 hover:bg-zinc-100 dark:hover:bg-zinc-900 cursor-pointer"
        >
          <X className="h-4 w-4" />
        </button>
      </div>

      {/* Mode Switch */}
      <div className="px-4 py-2.5 border-b border-zinc-200/70 dark:border-zinc-800/70 flex gap-1.5 shrink-0">
        <button
          type="button"
          onClick={() => setTab("pdf")}
          className={`px-3 py-1 rounded-md text-xs font-medium transition-colors cursor-pointer ${
            tab === "pdf"
              ? "bg-zinc-900 text-white dark:bg-zinc-100 dark:text-zinc-900"
              : "text-zinc-500 hover:bg-zinc-100 dark:hover:bg-zinc-900"
          }`}
        >
          Highlighted PDF
        </button>
        <button
          type="button"
          onClick={() => setTab("passage")}
          className={`px-3 py-1 rounded-md text-xs font-medium transition-colors cursor-pointer ${
            tab === "passage"
              ? "bg-zinc-900 text-white dark:bg-zinc-100 dark:text-zinc-900"
              : "text-zinc-500 hover:bg-zinc-100 dark:hover:bg-zinc-900"
          }`}
        >
          Extracted Passage
        </button>
      </div>

      {/* Body */}
      <div className="flex-1 overflow-y-auto p-4 space-y-4">
        {error && (
          <div className="rounded-lg border border-rose-200 dark:border-rose-900 bg-rose-50 dark:bg-rose-950/40 p-3 text-xs text-rose-700 dark:text-rose-300">
            {error}
          </div>
        )}

        <div className="rounded-xl border border-zinc-200 dark:border-zinc-800 bg-zinc-50/70 dark:bg-zinc-900/50 p-3.5">
          <p className="font-mono text-[10px] uppercase tracking-wider text-zinc-400 mb-1.5">
            Cited Evidence
          </p>
          <blockquote className="text-xs leading-relaxed text-zinc-800 dark:text-zinc-200 border-l-2 border-amber-500 pl-3">
            {citation.quoted_text}
          </blockquote>
        </div>

        {tab === "pdf" ? (
          <div className="space-y-2">
            {loadingPdf && (
              <div className="flex items-center gap-2 py-6 justify-center text-xs text-zinc-400">
                <Loader2 className="h-4 w-4 animate-spin" />
                <span>Rendering page {citation.page_number}...</span>
              </div>
            )}
            <div
              className="relative mx-auto rounded-lg overflow-hidden border border-zinc-200 dark:border-zinc-800 bg-white shadow-xs"
              style={pageSize ? { width: pageSize.width, height: pageSize.height } : undefined}
            >
              <canvas ref={canvasRef} className="block" />
              {pageSize &&
                highlightBoxes.map((box, idx) => (
                  <div
                    key={`${box.x0}-${box.y0}-${idx}`}
                    aria-hidden="true"
                    className="absolute bg-amber-300/35 ring-1 ring-amber-500/70 rounded-[2px] pointer-events-none"
                    style={{
                      left: `${box.x0 * 100}%`,
                      top: `${box.y0 * 100}%`,
                      width: `${Math.max(0.02, box.x1 - box.x0) * 100}%`,
                      height: `${Math.max(0.015, box.y1 - box.y0) * 100}%`,
                    }}
                  />
                ))}
            </div>
          </div>
        ) : loadingChunks ? (
          <div className="flex items-center gap-2 py-4 text-xs text-zinc-400">
            <Loader2 className="h-3.5 w-3.5 animate-spin" />
            <span>Loading source context...</span>
          </div>
        ) : (
          <div className="space-y-3">
            <p className="font-mono text-[10px] uppercase tracking-wider text-zinc-400">
              Page {citation.page_number} Context ({pageChunks.length} chunk{pageChunks.length === 1 ? "" : "s"})
            </p>
            {(pageChunks.length > 0 ? pageChunks : citedChunk ? [citedChunk] : []).map((chunk) => {
              const isTarget = chunk.id === citation.chunk_id;
              return (
                <div
                  key={chunk.id}
                  className={`rounded-xl border p-3.5 text-xs leading-relaxed whitespace-pre-wrap ${
                    isTarget
                      ? "border-zinc-400 dark:border-zinc-600 bg-white dark:bg-zinc-900 text-zinc-900 dark:text-zinc-100"
                      : "border-zinc-200/70 dark:border-zinc-800/70 bg-zinc-50/40 dark:bg-zinc-950 text-zinc-600 dark:text-zinc-400"
                  }`}
                >
                  <div className="flex items-center justify-between mb-1.5 font-mono text-[10px] text-zinc-400">
                    <span>Chunk #{chunk.chunk_index}</span>
                    {isTarget && <span className="text-amber-600 dark:text-amber-400">Matched</span>}
                  </div>
                  {chunk.content}
                </div>
              );
            })}
          </div>
        )}
      </div>
    </aside>
  );
}
