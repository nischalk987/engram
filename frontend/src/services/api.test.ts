import { afterEach, describe, expect, it, vi } from "vitest";
import { memoryApi } from "./api";

const memoryResponse = {
  memory_id: 7,
  text: "A saved memory",
  metadata: {},
  tags: ["work"],
  expires_at: null,
  created_at: 100,
  last_accessed_at: null,
  access_count: 0,
  importance: 0.5,
};

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllEnvs();
});

describe("memoryApi", () => {
  it("lists memories with encoded pagination and tag filters", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(JSON.stringify({ items: [memoryResponse], total: 1, limit: 20, offset: 0 }), { status: 200 }),
    );
    await memoryApi.list({ limit: 20, offset: 0, tag: "work & study" });
    expect(fetchMock).toHaveBeenCalledWith(
      expect.stringContaining("/memories?limit=20&offset=0&tag=work+%26+study"),
      expect.objectContaining({ headers: expect.any(Headers) }),
    );
  });

  it("sends bearer authentication when configured", async () => {
    vi.stubEnv("VITE_ENGRAM_API_KEY", "test-api-key");
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(JSON.stringify({ items: [], total: 0, limit: 20, offset: 0 }), { status: 200 }),
    );
    await memoryApi.list();
    const options = fetchMock.mock.calls[0]?.[1] as RequestInit;
    expect(new Headers(options.headers).get("Authorization")).toBe("Bearer test-api-key");
  });

  it("converts backend validation payloads to readable errors", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(JSON.stringify({ detail: [{ loc: ["body", "text"], msg: "Field required" }] }), { status: 422 }),
    );
    await expect(memoryApi.list()).rejects.toThrow("body.text: Field required");
  });

  it("creates, updates, and forgets memories through the API", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(new Response(JSON.stringify(memoryResponse), { status: 201 }))
      .mockResolvedValueOnce(new Response(JSON.stringify(memoryResponse), { status: 200 }))
      .mockResolvedValueOnce(new Response(JSON.stringify({ memory_id: 7, forgotten: true }), { status: 200 }));
    await memoryApi.create({ text: "A saved memory" });
    await memoryApi.update(7, { text: "Updated memory" });
    await memoryApi.forget(7);
    expect(fetchMock.mock.calls.map(([url, options]) => [url, options?.method ?? "GET"])).toEqual([
      [expect.stringContaining("/memories"), "POST"],
      [expect.stringContaining("/memories/7"), "PUT"],
      [expect.stringContaining("/memories/7"), "DELETE"],
    ]);
  });

  it("creates and deletes directed typed relationships", async () => {
    const edge = { relationship_id: 9, source_memory_id: 7, target_memory_id: 8, relationship_type: "supports", created_at: 101 };
    const fetchMock = vi.spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(new Response(JSON.stringify(edge), { status: 201 }))
      .mockResolvedValueOnce(new Response(JSON.stringify({ relationship_id: 9, deleted: true }), { status: 200 }));
    await memoryApi.createRelationship({ source_memory_id: 7, target_memory_id: 8, relationship_type: "supports" });
    await memoryApi.deleteRelationship(9);
    expect(fetchMock.mock.calls[0]?.[0]).toContain("/memories/relationships");
    expect(fetchMock.mock.calls[1]?.[0]).toContain("/memories/relationships/9");
  });

  it("reports a useful message when the backend cannot be reached", async () => {
    vi.spyOn(globalThis, "fetch").mockRejectedValue(new TypeError("offline"));
    await expect(memoryApi.list()).rejects.toThrow("Unable to reach ENGRAM API");
  });
});
