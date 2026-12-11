import { useRef, useState, type DragEvent } from "react";
import {
  Check,
  Clock,
  FileText,
  Loader2,
  LogOut,
  Moon,
  Plus,
  Sun,
  Trash2,
  Upload,
  X,
} from "lucide-react";
import type { DocumentItem, QueryLogItem, User } from "../types/api";

interface SidebarProps {
  user: User;
  documents: DocumentItem[];
  selectedDocIds: string[];
  recentQueries: QueryLogItem[];
  uploading: boolean;
  uploadError: string | null;
  darkMode: boolean;
  mobileOpen: boolean;
  onCloseMobile: () => void;
  onToggleDarkMode: () => void;
  onLogout: () => void;
  onUploadFile: (file: File) => Promise<void>;
  onToggleDocSelection: (docId: string) => void;
  onClearDocSelection: () => void;
  onDeleteDocument: (docId: string) => Promise<void>;
  onSelectHistoricalQuery: (item: QueryLogItem) => void;
  onNewChat: () => void;
}

function StatusBadge({ status }: { status: DocumentItem["status"] }) {
  if (status === "completed") {
    return <span className="h-1.5 w-1.5 rounded-full bg-emerald-500 shrink-0" title="Completed" />;
  }
  if (status === "failed") {
    return <span className="h-1.5 w-1.5 rounded-full bg-rose-500 shrink-0" title="Failed" />;
  }
  return <span className="h-1.5 w-1.5 rounded-full bg-amber-500 animate-pulse shrink-0" title={status} />;
}

export function Sidebar({
  user,
  documents,
  selectedDocIds,
  recentQueries,
  uploading,
  uploadError,
  darkMode,
  mobileOpen,
  onCloseMobile,
  onToggleDarkMode,
  onLogout,
  onUploadFile,
  onToggleDocSelection,
  onClearDocSelection,
  onDeleteDocument,
  onSelectHistoricalQuery,
  onNewChat,
}: SidebarProps) {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [deletingId, setDeletingId] = useState<string | null>(null);

  const handleFiles = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    await onUploadFile(files[0]);
    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  };

  const onDrop = async (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragging(false);
    await handleFiles(e.dataTransfer.files);
  };

  const handleConfirmDelete = async (docId: string) => {
    setDeletingId(docId);
    try {
      await onDeleteDocument(docId);
    } finally {
      setDeletingId(null);
      setConfirmDeleteId(null);
    }
  };

  const content = (
    <aside className="w-[280px] h-full flex flex-col bg-white dark:bg-zinc-950 border-r border-zinc-200/80 dark:border-zinc-800/80 select-none">
      {/* Top Bar */}
      <div className="h-14 px-4 flex items-center justify-between border-b border-zinc-200/70 dark:border-zinc-800/70 shrink-0">
        <div className="flex items-center gap-2.5">
          <div className="h-7 w-7 rounded-md bg-zinc-900 dark:bg-zinc-100 text-white dark:text-zinc-900 flex items-center justify-center">
            <FileText className="h-3.5 w-3.5" strokeWidth={2} />
          </div>
          <span className="text-sm font-semibold tracking-tight">DocuMind AI</span>
        </div>

        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={onNewChat}
            title="New conversation"
            aria-label="New conversation"
            className="h-8 w-8 rounded-md flex items-center justify-center text-zinc-500 hover:text-zinc-900 dark:hover:text-zinc-100 hover:bg-zinc-100 dark:hover:bg-zinc-900 transition-colors cursor-pointer"
          >
            <Plus className="h-4 w-4" />
          </button>
          <button
            type="button"
            onClick={onToggleDarkMode}
            title="Toggle theme"
            aria-label="Toggle theme"
            className="h-8 w-8 rounded-md flex items-center justify-center text-zinc-500 hover:text-zinc-900 dark:hover:text-zinc-100 hover:bg-zinc-100 dark:hover:bg-zinc-900 transition-colors cursor-pointer"
          >
            {darkMode ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
          </button>
          <button
            type="button"
            onClick={onCloseMobile}
            aria-label="Close sidebar"
            className="lg:hidden h-8 w-8 rounded-md flex items-center justify-center text-zinc-500 hover:text-zinc-900 dark:hover:text-zinc-100 cursor-pointer"
          >
            <X className="h-4 w-4" />
          </button>
        </div>
      </div>

      {/* Upload Dropzone */}
      <div className="p-3 border-b border-zinc-200/70 dark:border-zinc-800/70 shrink-0">
        <input
          ref={fileInputRef}
          type="file"
          accept=".pdf,application/pdf"
          className="hidden"
          onChange={(e) => void handleFiles(e.target.files)}
        />
        <div
          role="button"
          tabIndex={0}
          onClick={() => !uploading && fileInputRef.current?.click()}
          onKeyDown={(e) => {
            if ((e.key === "Enter" || e.key === " ") && !uploading) {
              fileInputRef.current?.click();
            }
          }}
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => void onDrop(e)}
          className={`rounded-xl border border-dashed px-3 py-3.5 text-center transition-all cursor-pointer ${
            dragging
              ? "border-zinc-900 dark:border-zinc-200 bg-zinc-100 dark:bg-zinc-900"
              : "border-zinc-300 dark:border-zinc-800 hover:border-zinc-400 dark:hover:border-zinc-700 bg-zinc-50/60 dark:bg-zinc-900/40"
          }`}
        >
          <div className="flex items-center justify-center gap-2 text-xs font-medium text-zinc-700 dark:text-zinc-300">
            {uploading ? (
              <>
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
                <span>Ingesting PDF...</span>
              </>
            ) : (
              <>
                <Upload className="h-3.5 w-3.5 text-zinc-500" />
                <span>Upload PDF</span>
              </>
            )}
          </div>
          <p className="mt-1 text-[11px] text-zinc-400 dark:text-zinc-500">
            Drop file or click · Max 20 MB
          </p>
        </div>

        {uploadError && (
          <p role="alert" className="mt-2 px-1 text-[11px] text-rose-600 dark:text-rose-400">
            {uploadError}
          </p>
        )}
      </div>

      {/* Scrollable Documents + History */}
      <div className="flex-1 overflow-y-auto px-3 py-3 space-y-5">
        {/* Documents */}
        <section>
          <div className="px-1.5 mb-2 flex items-center justify-between">
            <span className="text-[11px] font-medium uppercase tracking-wider text-zinc-400 dark:text-zinc-500">
              Documents ({documents.length})
            </span>
            {selectedDocIds.length > 0 && (
              <button
                type="button"
                onClick={onClearDocSelection}
                className="text-[11px] text-zinc-500 hover:text-zinc-900 dark:hover:text-zinc-200 cursor-pointer"
              >
                Query all
              </button>
            )}
          </div>

          {documents.length === 0 ? (
            <p className="px-2 py-3 text-xs text-zinc-400 dark:text-zinc-500">
              No PDFs uploaded yet.
            </p>
          ) : (
            <ul className="space-y-1">
              {documents.map((doc) => {
                const isSelected = selectedDocIds.includes(doc.id);
                const isConfirming = confirmDeleteId === doc.id;
                return (
                  <li
                    key={doc.id}
                    className={`group rounded-lg px-2 py-2 text-xs transition-colors ${
                      isSelected
                        ? "bg-zinc-100 dark:bg-zinc-900 text-zinc-900 dark:text-zinc-100"
                        : "hover:bg-zinc-50 dark:hover:bg-zinc-900/60 text-zinc-700 dark:text-zinc-300"
                    }`}
                  >
                    <div className="flex items-center gap-2">
                      <button
                        type="button"
                        disabled={doc.status !== "completed"}
                        onClick={() => onToggleDocSelection(doc.id)}
                        aria-label={`Select ${doc.filename} for querying`}
                        className={`h-4 w-4 rounded border flex items-center justify-center shrink-0 transition-colors cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed ${
                          isSelected
                            ? "bg-zinc-900 border-zinc-900 text-white dark:bg-zinc-100 dark:border-zinc-100 dark:text-zinc-900"
                            : "border-zinc-300 dark:border-zinc-700"
                        }`}
                      >
                        {isSelected && <Check className="h-2.5 w-2.5" strokeWidth={3} />}
                      </button>

                      <StatusBadge status={doc.status} />

                      <button
                        type="button"
                        disabled={doc.status !== "completed"}
                        onClick={() => onToggleDocSelection(doc.id)}
                        className="flex-1 text-left truncate font-medium cursor-pointer disabled:cursor-default"
                        title={doc.error_message ? `${doc.filename} (${doc.error_message})` : doc.filename}
                      >
                        {doc.filename}
                      </button>

                      {isConfirming ? (
                        <div className="flex items-center gap-1 shrink-0">
                          <button
                            type="button"
                            disabled={deletingId === doc.id}
                            onClick={() => void handleConfirmDelete(doc.id)}
                            className="px-1.5 py-0.5 rounded bg-rose-600 text-white text-[10px] font-medium hover:bg-rose-700 cursor-pointer"
                          >
                            {deletingId === doc.id ? "..." : "Delete"}
                          </button>
                          <button
                            type="button"
                            onClick={() => setConfirmDeleteId(null)}
                            className="px-1 py-0.5 text-[10px] text-zinc-500 hover:text-zinc-800 dark:hover:text-zinc-200 cursor-pointer"
                          >
                            Cancel
                          </button>
                        </div>
                      ) : (
                        <button
                          type="button"
                          onClick={() => setConfirmDeleteId(doc.id)}
                          aria-label={`Delete ${doc.filename}`}
                          className="opacity-0 group-hover:opacity-100 focus:opacity-100 p-1 rounded text-zinc-400 hover:text-rose-600 dark:hover:text-rose-400 transition-opacity cursor-pointer"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      )}
                    </div>

                    {doc.status === "failed" && doc.error_message && (
                      <p className="mt-1 pl-6 text-[10px] text-rose-500 truncate">
                        {doc.error_message}
                      </p>
                    )}
                  </li>
                );
              })}
            </ul>
          )}
        </section>

        {/* Recent Queries */}
        {recentQueries.length > 0 && (
          <section>
            <div className="px-1.5 mb-2 flex items-center gap-1.5">
              <Clock className="h-3 w-3 text-zinc-400" />
              <span className="text-[11px] font-medium uppercase tracking-wider text-zinc-400 dark:text-zinc-500">
                Recent
              </span>
            </div>
            <ul className="space-y-0.5">
              {recentQueries.slice(0, 10).map((item) => (
                <li key={item.id}>
                  <button
                    type="button"
                    onClick={() => {
                      onSelectHistoricalQuery(item);
                      onCloseMobile();
                    }}
                    className="w-full text-left px-2 py-1.5 rounded-lg text-xs text-zinc-600 dark:text-zinc-400 hover:bg-zinc-100 dark:hover:bg-zinc-900 hover:text-zinc-900 dark:hover:text-zinc-100 truncate transition-colors cursor-pointer"
                    title={item.question}
                  >
                    {item.question}
                  </button>
                </li>
              ))}
            </ul>
          </section>
        )}
      </div>

      {/* User Footer */}
      <div className="p-3 border-t border-zinc-200/70 dark:border-zinc-800/70 flex items-center justify-between gap-2 shrink-0">
        <span className="text-xs text-zinc-600 dark:text-zinc-400 truncate" title={user.email}>
          {user.email}
        </span>
        <button
          type="button"
          onClick={onLogout}
          title="Sign out"
          aria-label="Sign out"
          className="h-8 w-8 rounded-md flex items-center justify-center text-zinc-500 hover:text-zinc-900 dark:hover:text-zinc-100 hover:bg-zinc-100 dark:hover:bg-zinc-900 transition-colors shrink-0 cursor-pointer"
        >
          <LogOut className="h-3.5 w-3.5" />
        </button>
      </div>
    </aside>
  );

  return (
    <>
      {/* Desktop sidebar */}
      <div className="hidden lg:block h-full shrink-0">{content}</div>

      {/* Mobile overlay drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-40 lg:hidden flex">
          <div
            className="fixed inset-0 bg-black/30 backdrop-blur-[1px]"
            onClick={onCloseMobile}
            aria-hidden="true"
          />
          <div className="relative z-10 h-full">{content}</div>
        </div>
      )}
    </>
  );
}
