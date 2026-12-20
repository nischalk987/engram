import type {
  CreateMemoryInput,
  Memory,
  MemoryListResponse,
  Relationship,
  RelationshipListResponse,
  UpdateMemoryInput,
} from "../types";

const configuredBaseUrl = import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000";
export const API_BASE_URL = configuredBaseUrl.replace(/\/+$/, "");

type ApiOptions = Omit<RequestInit, "body"> & { body?: unknown };

function errorMessage(payload: unknown, fallback: string): string {
  if (payload && typeof payload === "object" && "detail" in payload) {
    const detail = (payload as { detail: unknown }).detail;
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail)) {
      return detail
        .map((item) => {
          if (!item || typeof item !== "object") return String(item);
          const entry = item as { loc?: unknown[]; msg?: string };
          return `${entry.loc?.join(".") ?? "Request"}: ${entry.msg ?? "Invalid value"}`;
        })
        .join("; ");
    }
  }
  return fallback;
}

async function request<T>(path: string, options: ApiOptions = {}): Promise<T> {
  const headers = new Headers(options.headers);
  headers.set("Accept", "application/json");
  const apiKey = import.meta.env.VITE_ENGRAM_API_KEY;
  if (apiKey) headers.set("Authorization", `Bearer ${apiKey}`);

  let body: BodyInit | undefined;
  if (options.body !== undefined) {
    headers.set("Content-Type", "application/json");
    body = JSON.stringify(options.body);
  }

  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, {
      ...options,
      headers,
      body,
    });
  } catch {
    throw new Error(`Unable to reach ENGRAM API at ${API_BASE_URL}. Check that the backend is running and the API URL is correct.`);
  }

  if (!response.ok) {
    let payload: unknown;
    try {
      payload = await response.json();
    } catch {
      payload = null;
    }
    throw new Error(errorMessage(payload, `ENGRAM API request failed (${response.status} ${response.statusText}).`));
  }

  if (response.status === 204) return undefined as T;
  return (await response.json()) as T;
}

export const memoryApi = {
  list: (params: { limit?: number; offset?: number; tag?: string } = {}) => {
    const query = new URLSearchParams();
    if (params.limit !== undefined) query.set("limit", String(params.limit));
    if (params.offset !== undefined) query.set("offset", String(params.offset));
    if (params.tag) query.set("tag", params.tag);
    const suffix = query.size ? `?${query.toString()}` : "";
    return request<MemoryListResponse>(`/memories${suffix}`);
  },

  search: (query: string, params: { limit?: number; offset?: number; tag?: string } = {}) => {
    const search = new URLSearchParams({ q: query });
    if (params.limit !== undefined) search.set("limit", String(params.limit));
    if (params.offset !== undefined) search.set("offset", String(params.offset));
    if (params.tag) search.set("tag", params.tag);
    return request<MemoryListResponse>(`/memories/search?${search.toString()}`);
  },

  create: (input: CreateMemoryInput) =>
    request<Memory>("/memories", { method: "POST", body: input }),

  update: (id: number, input: UpdateMemoryInput) =>
    request<Memory>(`/memories/${id}`, { method: "PUT", body: input }),

  forget: (id: number) =>
    request<{ memory_id: number; forgotten: boolean }>(`/memories/${id}`, { method: "DELETE" }),

  listRelationships: (memoryId?: number) => {
    const suffix = memoryId === undefined ? "" : `?memory_id=${memoryId}`;
    return request<RelationshipListResponse>(`/memories/relationships${suffix}`);
  },

  createRelationship: (input: {
    source_memory_id: number;
    target_memory_id: number;
    relationship_type: Relationship["relationship_type"];
  }) =>
    request<Relationship>("/memories/relationships", { method: "POST", body: input }),

  deleteRelationship: (id: number) =>
    request<{ relationship_id: number; deleted: boolean }>(
      `/memories/relationships/${id}`,
      { method: "DELETE" },
    ),
};
