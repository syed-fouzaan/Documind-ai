import { useCallback, useEffect, useRef, useState, type FormEvent, type KeyboardEvent } from "react";
import { Activity, ArrowUp, Loader2, Menu, MessageSquare, SlidersHorizontal, Sparkles } from "lucide-react";
import { AuthView } from "./components/AuthView";
import { ChatMessage, type ConversationTurn } from "./components/ChatMessage";
import { CitationDrawer } from "./components/CitationDrawer";
import { Sidebar } from "./components/Sidebar";
import { TelemetryDashboard } from "./components/TelemetryDashboard";
import { api, setUnauthorizedHandler } from "./lib/api";
import type { Citation, DocumentItem, QueryLogItem, User } from "./types/api";

const TOKEN_STORAGE_KEY = "documind_access_token";
const THEME_STORAGE_KEY = "documind_theme";

const SAMPLE_PROMPTS = [
  "Summarize the key policies and requirements across my documents.",
  "What security or compliance thresholds are specified?",
  "List any numeric limits, SLAs, or deadlines mentioned.",
];

export function App() {
  const [token, setToken] = useState<string | null>(() => localStorage.getItem(TOKEN_STORAGE_KEY));
  const [user, setUser] = useState<User | null>(null);
  const [initializing, setInitializing] = useState<boolean>(() => Boolean(localStorage.getItem(TOKEN_STORAGE_KEY)));

  const [darkMode, setDarkMode] = useState<boolean>(() => localStorage.getItem(THEME_STORAGE_KEY) === "dark");
  const [activeView, setActiveView] = useState<"workspace" | "dashboard">("workspace");
  const [mobileSidebarOpen, setMobileSidebarOpen] = useState(false);

  const [documents, setDocuments] = useState<DocumentItem[]>([]);
  const [selectedDocIds, setSelectedDocIds] = useState<string[]>([]);
  const [recentQueries, setRecentQueries] = useState<QueryLogItem[]>([]);
  const [turns, setTurns] = useState<ConversationTurn[]>([]);
  const [activeCitation, setActiveCitation] = useState<Citation | null>(null);

  const [question, setQuestion] = useState("");
  const [rerankEnabled, setRerankEnabled] = useState(true);
  const [asking, setAsking] = useState(false);
  const [streamStage, setStreamStage] = useState<string | null>(null);
  const [streamingQuestion, setStreamingQuestion] = useState<string | null>(null);
  const [streamingAnswer, setStreamingAnswer] = useState("");
  const [queryError, setQueryError] = useState<string | null>(null);

  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);

  const threadEndRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const root = document.documentElement;
    if (darkMode) {
      root.classList.add("dark");
      localStorage.setItem(THEME_STORAGE_KEY, "dark");
    } else {
      root.classList.remove("dark");
      localStorage.setItem(THEME_STORAGE_KEY, "light");
    }
  }, [darkMode]);

  const handleLogout = useCallback(() => {
    localStorage.removeItem(TOKEN_STORAGE_KEY);
    setToken(null);
    setUser(null);
    setDocuments([]);
    setSelectedDocIds([]);
    setRecentQueries([]);
    setTurns([]);
    setActiveCitation(null);
  }, []);

  useEffect(() => {
    setUnauthorizedHandler(handleLogout);
  }, [handleLogout]);

  const loadWorkspaceData = useCallback(async (authToken: string) => {
    const [profile, docsRes, queriesRes] = await Promise.all([
      api.me(authToken),
      api.listDocuments(authToken),
      api.listQueries(authToken, 20),
    ]);
    setUser(profile);
    setDocuments(docsRes.documents);
    setRecentQueries(queriesRes.queries);
  }, []);

  useEffect(() => {
    if (!token) {
      setInitializing(false);
      return;
    }
    let active = true;
    setInitializing(true);
    loadWorkspaceData(token)
      .catch(() => {
        if (active) handleLogout();
      })
      .finally(() => {
        if (active) setInitializing(false);
      });

    return () => {
      active = false;
    };
  }, [token, loadWorkspaceData, handleLogout]);

  useEffect(() => {
    threadEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [turns, asking, streamingAnswer]);

  // Poll documents while any document is in background ingestion ("uploaded" | "processing").
  useEffect(() => {
    if (!token) return;
    const hasPending = documents.some((d) => d.status === "uploaded" || d.status === "processing");
    if (!hasPending) return;

    const timer = window.setInterval(() => {
      api
        .listDocuments(token)
        .then((res) => setDocuments(res.documents))
        .catch(() => {
          // Ignore transient poll errors
        });
    }, 750);

    return () => window.clearInterval(timer);
  }, [token, documents]);

  const handleLogin = async (email: string, password: string) => {
    const res = await api.login(email, password);
    localStorage.setItem(TOKEN_STORAGE_KEY, res.access_token);
    setToken(res.access_token);
  };

  const handleRegister = async (email: string, password: string) => {
    await api.register(email, password);
    await handleLogin(email, password);
  };

  const handleDemo = async () => {
    const res = await api.startDemoSession();
    localStorage.setItem(TOKEN_STORAGE_KEY, res.access_token);
    setToken(res.access_token);
  };

  const handleUploadFile = async (file: File) => {
    if (!token) return;
    setUploadError(null);

    if (!file.name.toLowerCase().endsWith(".pdf")) {
      setUploadError("Only PDF (.pdf) files are supported.");
      return;
    }
    if (file.size > 20 * 1024 * 1024) {
      setUploadError("File exceeds the 20 MB upload limit.");
      return;
    }

    setUploading(true);
    try {
      await api.uploadDocument(token, file, true);
      const docsRes = await api.listDocuments(token);
      setDocuments(docsRes.documents);
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : "Document upload failed.");
    } finally {
      setUploading(false);
    }
  };

  const handleDeleteDocument = async (docId: string) => {
    if (!token) return;
    await api.deleteDocument(token, docId);
    setDocuments((prev) => prev.filter((d) => d.id !== docId));
    setSelectedDocIds((prev) => prev.filter((id) => id !== docId));
    if (activeCitation?.document_id === docId) {
      setActiveCitation(null);
    }
  };

  const handleToggleDocSelection = (docId: string) => {
    setSelectedDocIds((prev) =>
      prev.includes(docId) ? prev.filter((id) => id !== docId) : [...prev, docId],
    );
  };

  const submitQuestion = async (rawQuestion: string) => {
    if (!token) return;
    const trimmed = rawQuestion.trim();
    if (!trimmed || asking) return;

    setQueryError(null);
    setAsking(true);
    setStreamStage("retrieving");
    setStreamingQuestion(trimmed);
    setStreamingAnswer("");
    setQuestion("");

    try {
      const completedResponse = await api.askQuestionStream(
        token,
        {
          question: trimmed,
          document_ids: selectedDocIds.length > 0 ? selectedDocIds : undefined,
          rerank: rerankEnabled,
        },
        {
          onStage: (stage) => setStreamStage(stage),
          onToken: (delta) => setStreamingAnswer((prev) => prev + delta),
        },
      );

      if (completedResponse) {
        setTurns((prev) => [
          ...prev,
          {
            id: completedResponse.query_id,
            question: trimmed,
            response: completedResponse,
          },
        ]);
      }
      const queriesRes = await api.listQueries(token, 20);
      setRecentQueries(queriesRes.queries);
    } catch (err) {
      setQueryError(err instanceof Error ? err.message : "Failed to run query.");
      setQuestion(trimmed);
    } finally {
      setAsking(false);
      setStreamStage(null);
      setStreamingQuestion(null);
      setStreamingAnswer("");
    }
  };

  const handleFormSubmit = (e: FormEvent) => {
    e.preventDefault();
    void submitQuestion(question);
  };

  const handleTextareaKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      void submitQuestion(question);
    }
  };

  const handleSelectHistoricalQuery = (item: QueryLogItem) => {
    const turn: ConversationTurn = {
      id: item.id,
      question: item.question,
      response: {
        query_id: item.id,
        answer: item.answer,
        citations: item.citations_json ?? [],
        status: item.status,
        retrieval_latency_ms: item.retrieval_latency_ms,
        reranking_latency_ms: item.reranking_latency_ms,
        generation_latency_ms: item.generation_latency_ms,
        total_latency_ms: item.total_latency_ms,
        retrieval_details: [],
      },
    };
    setTurns([turn]);
    setActiveCitation(null);
    setQueryError(null);
  };

  if (initializing) {
    return (
      <div className="min-h-dvh flex items-center justify-center text-zinc-500 gap-2 text-sm">
        <Loader2 className="h-4 w-4 animate-spin" />
        <span>Loading workspace...</span>
      </div>
    );
  }

  if (!token || !user) {
    return (
      <AuthView
        darkMode={darkMode}
        onToggleDarkMode={() => setDarkMode((d) => !d)}
        onLogin={handleLogin}
        onRegister={handleRegister}
        onDemo={handleDemo}
      />
    );
  }

  const completedCount = documents.filter((d) => d.status === "completed").length;
  const scopeLabel =
    selectedDocIds.length > 0
      ? `${selectedDocIds.length} document${selectedDocIds.length === 1 ? "" : "s"} selected`
      : completedCount > 0
        ? `All ${completedCount} document${completedCount === 1 ? "" : "s"}`
        : "No documents ready";

  return (
    <div className="h-dvh w-full flex overflow-hidden">
      <Sidebar
        user={user}
        documents={documents}
        selectedDocIds={selectedDocIds}
        recentQueries={recentQueries}
        uploading={uploading}
        uploadError={uploadError}
        darkMode={darkMode}
        mobileOpen={mobileSidebarOpen}
        onCloseMobile={() => setMobileSidebarOpen(false)}
        onToggleDarkMode={() => setDarkMode((d) => !d)}
        onLogout={handleLogout}
        onUploadFile={handleUploadFile}
        onToggleDocSelection={handleToggleDocSelection}
        onClearDocSelection={() => setSelectedDocIds([])}
        onDeleteDocument={handleDeleteDocument}
        onSelectHistoricalQuery={handleSelectHistoricalQuery}
        onNewChat={() => {
          setTurns([]);
          setActiveCitation(null);
          setQueryError(null);
        }}
      />

      {/* Main Q&A Column */}
      <div className="flex-1 min-w-0 flex flex-col h-full">
        {/* Minimalist Top Context Bar */}
        <header className="h-14 px-4 sm:px-6 border-b border-zinc-200/70 dark:border-zinc-800/70 flex items-center justify-between gap-3 bg-white/70 dark:bg-zinc-950/70 backdrop-blur-sm shrink-0">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              onClick={() => setMobileSidebarOpen(true)}
              aria-label="Open documents sidebar"
              className="lg:hidden h-8 w-8 rounded-md flex items-center justify-center text-zinc-600 dark:text-zinc-400 hover:bg-zinc-100 dark:hover:bg-zinc-900 cursor-pointer"
            >
              <Menu className="h-4 w-4" />
            </button>

            <div className="inline-flex rounded-lg border border-zinc-200 dark:border-zinc-800 p-0.5 bg-zinc-100/80 dark:bg-zinc-900">
              <button
                type="button"
                onClick={() => setActiveView("workspace")}
                className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md text-xs font-medium transition-colors cursor-pointer ${
                  activeView === "workspace"
                    ? "bg-white dark:bg-zinc-800 text-zinc-900 dark:text-zinc-100 shadow-2xs"
                    : "text-zinc-500 hover:text-zinc-800 dark:hover:text-zinc-200"
                }`}
              >
                <MessageSquare className="h-3.5 w-3.5" />
                <span>Workspace</span>
              </button>
              <button
                type="button"
                onClick={() => {
                  setActiveView("dashboard");
                  setActiveCitation(null);
                }}
                className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md text-xs font-medium transition-colors cursor-pointer ${
                  activeView === "dashboard"
                    ? "bg-white dark:bg-zinc-800 text-zinc-900 dark:text-zinc-100 shadow-2xs"
                    : "text-zinc-500 hover:text-zinc-800 dark:hover:text-zinc-200"
                }`}
              >
                <Activity className="h-3.5 w-3.5" />
                <span>Telemetry</span>
              </button>
            </div>

            <span className="hidden sm:inline text-xs font-medium text-zinc-600 dark:text-zinc-400 truncate">
              Scope: <span className="text-zinc-900 dark:text-zinc-100">{scopeLabel}</span>
            </span>
          </div>

          {activeView === "workspace" && (
            <button
              type="button"
              onClick={() => setRerankEnabled((prev) => !prev)}
              className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full border text-[11px] font-medium transition-colors cursor-pointer ${
                rerankEnabled
                  ? "border-zinc-900 dark:border-zinc-200 bg-zinc-900 dark:bg-zinc-100 text-white dark:text-zinc-900"
                  : "border-zinc-200 dark:border-zinc-800 text-zinc-500 hover:text-zinc-900 dark:hover:text-zinc-100"
              }`}
              title="Toggle cross-encoder / lexical reranking stage"
            >
              <SlidersHorizontal className="h-3 w-3" />
              <span>Rerank: {rerankEnabled ? "On" : "Off"}</span>
            </button>
          )}
        </header>

        {activeView === "dashboard" ? (
          <TelemetryDashboard token={token} />
        ) : (
          <>
            {/* Thread Area */}
        <main className="flex-1 overflow-y-auto px-4 sm:px-8">
          <div className="max-w-3xl mx-auto h-full flex flex-col">
            {turns.length === 0 && !asking ? (
              <div className="my-auto py-12 space-y-6">
                <div className="space-y-2">
                  <div className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full border border-zinc-200 dark:border-zinc-800 text-[11px] font-medium text-zinc-500 dark:text-zinc-400">
                    <Sparkles className="h-3 w-3" />
                    <span>Hybrid Retrieval · Verified Citations</span>
                  </div>
                  <h1 className="text-2xl font-semibold tracking-tight text-zinc-900 dark:text-zinc-50">
                    Ask your documents anything
                  </h1>
                  <p className="text-sm text-zinc-500 dark:text-zinc-400 max-w-lg">
                    {completedCount > 0
                      ? "Answers are strictly grounded in your uploaded PDFs with page-level citations and automatic refusal when evidence is missing."
                      : "Upload a PDF in the sidebar to start querying with hybrid vector + BM25 search."}
                  </p>
                </div>

                {completedCount > 0 && (
                  <div className="grid gap-2 sm:grid-cols-3">
                    {SAMPLE_PROMPTS.map((prompt) => (
                      <button
                        key={prompt}
                        type="button"
                        onClick={() => void submitQuestion(prompt)}
                        className="text-left p-3.5 rounded-xl border border-zinc-200/80 dark:border-zinc-800 bg-white dark:bg-zinc-950 hover:border-zinc-400 dark:hover:border-zinc-600 text-xs leading-relaxed text-zinc-600 dark:text-zinc-300 transition-colors cursor-pointer"
                      >
                        {prompt}
                      </button>
                    ))}
                  </div>
                )}
              </div>
            ) : (
              <div className="pb-6">
                {turns.map((turn) => (
                  <ChatMessage
                    key={turn.id}
                    turn={turn}
                    activeCitationKey={activeCitation?.chunk_id ?? null}
                    onSelectCitation={(c) => setActiveCitation(c)}
                  />
                ))}
                {asking && streamingQuestion && (
                  <article className="space-y-4 py-6">
                    <div className="flex justify-end">
                      <div className="max-w-[82%] rounded-2xl rounded-br-sm bg-zinc-900 dark:bg-zinc-100 text-white dark:text-zinc-900 px-4 py-2.5 text-sm leading-relaxed">
                        {streamingQuestion}
                      </div>
                    </div>
                    <div className="space-y-3">
                      <div className="inline-flex items-center gap-2 text-[11px] font-mono text-zinc-500">
                        <Loader2 className="h-3.5 w-3.5 animate-spin" />
                        <span>
                          {streamStage === "retrieving"
                            ? "Searching vector + BM25 indexes..."
                            : streamStage === "reranking"
                              ? "Reranking top candidates..."
                              : "Streaming grounded response..."}
                        </span>
                      </div>
                      {streamingAnswer && (
                        <p className="text-[15px] leading-[1.7] text-zinc-800 dark:text-zinc-200 max-w-[68ch] whitespace-pre-wrap">
                          {streamingAnswer}
                        </p>
                      )}
                    </div>
                  </article>
                )}
                <div ref={threadEndRef} />
              </div>
            )}
          </div>
        </main>

        {/* Bottom Composer */}
        <div className="px-4 sm:px-8 pb-5 pt-2 shrink-0">
          <div className="max-w-3xl mx-auto">
            {queryError && (
              <div
                role="alert"
                className="mb-2.5 rounded-lg border border-rose-200 dark:border-rose-900 bg-rose-50 dark:bg-rose-950/40 px-3 py-2 text-xs text-rose-700 dark:text-rose-300"
              >
                {queryError}
              </div>
            )}

            <form
              onSubmit={handleFormSubmit}
              className="flex items-end gap-2 rounded-2xl border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-zinc-950 px-3.5 py-2.5 shadow-xs focus-within:border-zinc-400 dark:focus-within:border-zinc-600 transition-colors"
            >
              <textarea
                rows={1}
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                onKeyDown={handleTextareaKeyDown}
                placeholder={
                  completedCount > 0
                    ? "Ask a question about your documents..."
                    : "Upload a PDF first to ask questions..."
                }
                disabled={asking}
                className="flex-1 resize-none bg-transparent text-sm text-zinc-900 dark:text-zinc-100 placeholder:text-zinc-400 focus:outline-none py-1.5 max-h-36"
              />
              <button
                type="submit"
                disabled={asking || !question.trim()}
                aria-label="Send question"
                className="h-8 w-8 rounded-xl bg-zinc-900 hover:bg-zinc-800 dark:bg-zinc-100 dark:hover:bg-zinc-200 text-white dark:text-zinc-900 flex items-center justify-center shrink-0 transition-colors disabled:opacity-30 cursor-pointer disabled:cursor-not-allowed"
              >
                {asking ? <Loader2 className="h-4 w-4 animate-spin" /> : <ArrowUp className="h-4 w-4" />}
              </button>
            </form>
            <p className="mt-2 text-center text-[11px] text-zinc-400 dark:text-zinc-600">
              Enter to send · Shift+Enter for new line · Click any citation to inspect source page
            </p>
          </div>
        </div>
          </>
        )}
      </div>

      {/* Right Citation Drawer */}
      <CitationDrawer token={token} citation={activeCitation} onClose={() => setActiveCitation(null)} />
    </div>
  );
}

export default App;
