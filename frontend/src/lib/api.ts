import type {
  AnalyticsOverviewResponse,
  DocumentChunksResponse,
  DocumentItem,
  DocumentListResponse,
  DocumentUploadResponse,
  QueryLogListResponse,
  QueryResponse,
  TokenResponse,
  User,
} from "../types/api";

const API_BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(/\/$/, "") ?? "";

export class ApiError extends Error {
  status: number;
  code: string;

  constructor(message: string, status: number, code = "api_error") {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
  }
}

let unauthorizedHandler: (() => void) | null = null;

export function setUnauthorizedHandler(handler: () => void): void {
  unauthorizedHandler = handler;
}

async function parseError(response: Response): Promise<ApiError> {
  const contentType = response.headers.get("content-type") ?? "";
  if (!contentType.includes("application/json")) {
    return new ApiError(
      `Backend API is not reachable at this URL (HTTP ${response.status}). Start the FastAPI backend locally or deploy it on Render/Railway and connect VITE_API_BASE_URL.`,
      response.status,
      "backend_unreachable",
    );
  }

  try {
    const data = (await response.json()) as {
      error?: { message?: string; code?: string };
      detail?: string | Array<{ msg?: string }>;
    };
    if (data?.error?.message) {
      return new ApiError(data.error.message, response.status, data.error.code ?? "api_error");
    }
    if (typeof data?.detail === "string") {
      return new ApiError(data.detail, response.status);
    }
    if (Array.isArray(data?.detail) && data.detail[0]?.msg) {
      return new ApiError(data.detail[0].msg, response.status, "validation_error");
    }
  } catch {
    // Ignore non-JSON error bodies
  }
  return new ApiError(`Request failed with status ${response.status}`, response.status);
}

async function request<T>(path: string, options: RequestInit = {}, token?: string | null): Promise<T> {
  const headers = new Headers(options.headers);
  if (token) {
    headers.set("Authorization", `Bearer ${token}`);
  }
  if (!(options.body instanceof FormData) && options.body && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }

  const response = await fetch(`${API_BASE}${path}`, {
    ...options,
    headers,
  });

  if (response.status === 401 && token && unauthorizedHandler) {
    unauthorizedHandler();
  }

  if (!response.ok) {
    throw await parseError(response);
  }

  if (response.status === 204) {
    return undefined as T;
  }

  const contentType = response.headers.get("content-type") ?? "";
  if (!contentType.includes("application/json")) {
    throw new ApiError(
      "Backend API is not connected yet. Deploy the FastAPI backend (Render/Railway) and configure VITE_API_BASE_URL or netlify.toml /api/* proxy.",
      503,
      "backend_unconfigured",
    );
  }

  return (await response.json()) as T;
}

export const api = {
  register(email: string, password: string): Promise<User> {
    return request<User>("/api/v1/auth/register", {
      method: "POST",
      body: JSON.stringify({ email, password }),
    });
  },

  login(email: string, password: string): Promise<TokenResponse> {
    return request<TokenResponse>("/api/v1/auth/login", {
      method: "POST",
      body: JSON.stringify({ email, password }),
    });
  },

  me(token: string): Promise<User> {
    return request<User>("/api/v1/auth/me", { method: "GET" }, token);
  },

  startDemoSession(): Promise<TokenResponse> {
    return request<TokenResponse>("/api/v1/auth/demo", { method: "POST" });
  },

  listDocuments(token: string): Promise<DocumentListResponse> {
    return request<DocumentListResponse>("/api/v1/documents", { method: "GET" }, token);
  },

  getDocument(token: string, documentId: string): Promise<DocumentItem> {
    return request<DocumentItem>(`/api/v1/documents/${documentId}`, { method: "GET" }, token);
  },

  uploadDocument(token: string, file: File, background = false): Promise<DocumentUploadResponse> {
    const formData = new FormData();
    formData.append("file", file);
    const suffix = background ? "?background=true" : "";
    return request<DocumentUploadResponse>(
      `/api/v1/documents/upload${suffix}`,
      {
        method: "POST",
        body: formData,
      },
      token,
    );
  },

  deleteDocument(token: string, documentId: string): Promise<void> {
    return request<void>(`/api/v1/documents/${documentId}`, { method: "DELETE" }, token);
  },

  getDocumentChunks(token: string, documentId: string): Promise<DocumentChunksResponse> {
    return request<DocumentChunksResponse>(`/api/v1/documents/${documentId}/chunks`, { method: "GET" }, token);
  },

  async fetchDocumentPdfBytes(token: string, documentId: string): Promise<ArrayBuffer> {
    const response = await fetch(`${API_BASE}/api/v1/documents/${documentId}/file`, {
      headers: { Authorization: `Bearer ${token}` },
    });
    if (!response.ok) {
      throw await parseError(response);
    }
    return response.arrayBuffer();
  },

  askQuestion(
    token: string,
    payload: { question: string; document_ids?: string[]; rerank?: boolean },
  ): Promise<QueryResponse> {
    return request<QueryResponse>(
      "/api/v1/query",
      {
        method: "POST",
        body: JSON.stringify(payload),
      },
      token,
    );
  },

  async askQuestionStream(
    token: string,
    payload: { question: string; document_ids?: string[]; rerank?: boolean },
    callbacks: {
      onStage?: (stage: string) => void;
      onToken?: (delta: string) => void;
    },
  ): Promise<QueryResponse | null> {
    const response = await fetch(`${API_BASE}/api/v1/query/stream`, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${token}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify(payload),
    });

    if (response.status === 401 && unauthorizedHandler) {
      unauthorizedHandler();
    }
    if (!response.ok || !response.body) {
      throw await parseError(response);
    }
    const contentType = response.headers.get("content-type") ?? "";
    if (!contentType.includes("text/event-stream")) {
      throw new ApiError(
        "Backend streaming API is not connected yet. Deploy the FastAPI backend and configure VITE_API_BASE_URL or netlify.toml /api/* proxy.",
        503,
        "backend_unconfigured",
      );
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let finalResponse: QueryResponse | null = null;

    const processEventBlock = (block: string) => {
      let eventName = "message";
      const dataLines: string[] = [];
      for (const line of block.split("\n")) {
        if (line.startsWith("event:")) {
          eventName = line.slice(6).trim();
        } else if (line.startsWith("data:")) {
          dataLines.push(line.slice(5).trim());
        }
      }
      if (dataLines.length === 0) return;
      const parsed = JSON.parse(dataLines.join("\n")) as Record<string, unknown>;
      if (eventName === "stage" && typeof parsed.stage === "string") {
        callbacks.onStage?.(parsed.stage);
      } else if (eventName === "token" && typeof parsed.delta === "string") {
        callbacks.onToken?.(parsed.delta);
      } else if (eventName === "complete") {
        finalResponse = parsed as unknown as QueryResponse;
      } else if (eventName === "error") {
        throw new ApiError(String(parsed.message ?? "Streaming error"), 502);
      }
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const blocks = buffer.split("\n\n");
      buffer = blocks.pop() ?? "";
      for (const block of blocks) {
        if (block.trim()) {
          processEventBlock(block);
        }
      }
    }
    if (buffer.trim()) {
      processEventBlock(buffer);
    }
    return finalResponse;
  },

  listQueries(token: string, limit = 25): Promise<QueryLogListResponse> {
    return request<QueryLogListResponse>(`/api/v1/queries?limit=${limit}`, { method: "GET" }, token);
  },

  getAnalyticsOverview(token: string, windowMinutes = 1440): Promise<AnalyticsOverviewResponse> {
    return request<AnalyticsOverviewResponse>(
      `/api/v1/analytics/overview?window_minutes=${windowMinutes}`,
      { method: "GET" },
      token,
    );
  },
};
