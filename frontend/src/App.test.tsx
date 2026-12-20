import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App";

vi.mock("./services/api", () => ({
  API_BASE_URL: "http://127.0.0.1:8000",
  memoryApi: {
    list: vi.fn(),
    search: vi.fn(),
    create: vi.fn(),
    update: vi.fn(),
    forget: vi.fn(),
    listRelationships: vi.fn(),
    createRelationship: vi.fn(),
    deleteRelationship: vi.fn(),
  },
}));

import { memoryApi } from "./services/api";

const memory = {
  memory_id: 1,
  text: "ENGRAM stores useful knowledge",
  metadata: { source: "test" },
  tags: ["project"],
  expires_at: null,
  created_at: 1_700_000_000,
  last_accessed_at: null,
  access_count: 2,
  importance: 0.8,
};
const edge = {
  relationship_id: 4,
  source_memory_id: 1,
  target_memory_id: 2,
  relationship_type: "supports",
  created_at: 1_700_000_100,
};

beforeEach(() => {
  vi.clearAllMocks();
  vi.mocked(memoryApi.list).mockResolvedValue({ items: [memory], total: 1, limit: 20, offset: 0 });
  vi.mocked(memoryApi.search).mockResolvedValue({ items: [memory], total: 1, limit: 20, offset: 0 });
  vi.mocked(memoryApi.listRelationships).mockResolvedValue({ items: [edge], total: 1 });
  vi.mocked(memoryApi.create).mockResolvedValue(memory);
  vi.mocked(memoryApi.update).mockResolvedValue(memory);
  vi.mocked(memoryApi.forget).mockResolvedValue({ memory_id: 1, forgotten: true });
  vi.mocked(memoryApi.createRelationship).mockResolvedValue(edge);
  vi.mocked(memoryApi.deleteRelationship).mockResolvedValue({ relationship_id: 4, deleted: true });
  vi.stubGlobal("confirm", vi.fn(() => true));
});

describe("ENGRAM workspace", () => {
  it("loads and displays memories and directed relationship counts", async () => {
    render(<App />);
    expect(await screen.findByText("ENGRAM stores useful knowledge")).toBeInTheDocument();
    expect(screen.getByText("1 out · 0 in")).toBeInTheDocument();
  });

  it("creates a memory from the form", async () => {
    render(<App />);
    await screen.findAllByText("ENGRAM stores useful knowledge");
    fireEvent.change(screen.getByLabelText("Memory content"), { target: { value: "A new idea" } });
    fireEvent.click(screen.getByRole("button", { name: "＋ Save memory" }));
    await waitFor(() => expect(memoryApi.create).toHaveBeenCalledWith({
      text: "A new idea",
      metadata: {},
      tags: [],
      importance: 0.5,
    }));
  });

  it("updates a selected memory", async () => {
    render(<App />);
    await screen.findAllByText("ENGRAM stores useful knowledge");
    fireEvent.click(screen.getByRole("button", { name: "Edit" }));
    fireEvent.change(screen.getByLabelText("Memory content"), { target: { value: "Edited knowledge" } });
    fireEvent.click(screen.getByRole("button", { name: "Save changes" }));
    await waitFor(() => expect(memoryApi.update).toHaveBeenCalledWith(1, expect.objectContaining({ text: "Edited knowledge" })));
  });

  it("searches memories through the search endpoint", async () => {
    render(<App />);
    await screen.findAllByText("ENGRAM stores useful knowledge");
    fireEvent.change(screen.getByRole("textbox", { name: "Search memories" }), { target: { value: "knowledge" } });
    await waitFor(() => expect(memoryApi.search).toHaveBeenCalledWith("knowledge", { limit: 20, offset: 0 }));
  });

  it("forgets a memory after confirmation", async () => {
    render(<App />);
    await screen.findAllByText("ENGRAM stores useful knowledge");
    fireEvent.click(screen.getByRole("button", { name: "Forget" }));
    await waitFor(() => expect(memoryApi.forget).toHaveBeenCalledWith(1));
    expect(window.confirm).toHaveBeenCalledWith(
      "Permanently forget memory #1? This cannot be undone.",
    );
  });

  it("shows relationship direction and type and allows creating/removing links", async () => {
    render(<App />);
    await screen.findAllByText("ENGRAM stores useful knowledge");
    // loadData fetches memories and relationships together; wait for the tab
    // count to update before switching to the relationship panel.
    await waitFor(() =>
      expect(screen.getByRole("button", { name: /Relationships/ })).toHaveTextContent("1"),
    );
    fireEvent.click(screen.getByRole("button", { name: /Relationships/ }));

    // Confirm the relationship view is active and its loading state has ended
    // before asserting against the asynchronously rendered edge.
    expect(await screen.findByRole("heading", { name: /Memory connections/ })).toBeInTheDocument();
    await waitFor(() =>
      expect(screen.queryByText("Loading relationships…")).not.toBeInTheDocument(),
    );
    expect(memoryApi.listRelationships).toHaveBeenCalled();
    expect(screen.getByText("supports")).toBeInTheDocument();
    expect(screen.getByText("source")).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText("Source memory ID"), { target: { value: "1" } });
    fireEvent.change(screen.getByLabelText("Target memory ID"), { target: { value: "2" } });
    fireEvent.click(screen.getByRole("button", { name: "＋ Create directed link" }));
    await waitFor(() => expect(memoryApi.createRelationship).toHaveBeenCalledWith({
      source_memory_id: 1,
      target_memory_id: 2,
      relationship_type: "related_to",
    }));
    fireEvent.click(screen.getByRole("button", { name: "Remove link" }));
    await waitFor(() => expect(memoryApi.deleteRelationship).toHaveBeenCalledWith(4));
  });

  it("renders backend errors without crashing", async () => {
    vi.mocked(memoryApi.list).mockRejectedValueOnce(new Error("Backend unavailable"));
    render(<App />);
    expect(await screen.findByRole("alert")).toHaveTextContent("Backend unavailable");
  });
});
