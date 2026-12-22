import type {
  ControlAction,
  ModelDetail,
  ModelInfo,
  RecordingEntry,
  SessionCreatePayload,
  SessionSnapshot,
  ValidationResponse,
  MetaPayload,
} from "../types";

export class ApiError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, { cache: "no-store", ...init });
  const contentType = response.headers.get("content-type") || "";
  let body: unknown = null;
  if (contentType.includes("application/json")) {
    body = await response.json().catch(() => null);
  } else {
    body = await response.text().catch(() => "");
  }
  if (!response.ok) {
    const detail =
      body && typeof body === "object" && "detail" in (body as Record<string, unknown>)
        ? String((body as Record<string, unknown>).detail)
        : typeof body === "string" && body
          ? body
          : `HTTP ${response.status}`;
    throw new ApiError(detail, response.status);
  }
  return body as T;
}

export const api = {
  health: () => request<{ status: string; version: string }>("/api/health"),
  meta: () => request<MetaPayload>("/api/meta"),
  models: () => request<{ models: ModelInfo[]; errors: Record<string, string> }>("/api/models"),
  modelDetail: (id: string) => request<ModelDetail>(`/api/models/${encodeURIComponent(id)}`),
  validation: () => request<ValidationResponse>("/api/validation"),
  recordings: () => request<{ recordings: RecordingEntry[] }>("/api/recordings"),
  uploadRecording: async (file: File): Promise<{ recording: RecordingEntry; recordings: RecordingEntry[] }> => {
    const form = new FormData();
    form.append("file", file, file.name);
    return request("/api/recordings", { method: "POST", body: form });
  },
  createSession: (payload: SessionCreatePayload) =>
    request<SessionSnapshot>("/api/sessions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  sessions: () => request<{ sessions: unknown[] }>("/api/sessions"),
  session: (id: string) => request<SessionSnapshot>(`/api/sessions/${id}`),
  control: (id: string, action: ControlAction, extra?: { tick?: number; t_s?: number; speed?: number }) =>
    request<SessionSnapshot>(`/api/sessions/${id}/control`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action, ...extra }),
    }),
  deleteSession: (id: string) => request<{ deleted: boolean }>(`/api/sessions/${id}`, { method: "DELETE" }),
};
