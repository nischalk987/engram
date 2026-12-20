import { useCallback, useEffect, useMemo, useState } from "react";
import type { FormEvent } from "react";
import { API_BASE_URL, memoryApi } from "./services/api";
import type { Memory, Relationship } from "./types";

const PAGE_SIZE = 20;
const RELATIONSHIP_TYPES: Relationship["relationship_type"][] = [
  "related_to",
  "supports",
  "contradicts",
];

function formatDate(timestamp: number | null): string {
  if (!timestamp) return "Never";
  return new Date(timestamp * 1000).toLocaleString();
}

function parseMetadata(value: string): Record<string, unknown> | null {
  if (!value.trim()) return {};
  try {
    const parsed: unknown = JSON.parse(value);
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return null;
    return parsed as Record<string, unknown>;
  } catch {
    return null;
  }
}

export default function App() {
  const [memories, setMemories] = useState<Memory[]>([]);
  const [relationships, setRelationships] = useState<Relationship[]>([]);
  const [total, setTotal] = useState(0);
  const [offset, setOffset] = useState(0);
  const [query, setQuery] = useState("");
  const [tag, setTag] = useState("");
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [activeTab, setActiveTab] = useState<"memories" | "relationships">("memories");
  const [editingId, setEditingId] = useState<number | null>(null);
  const [memoryText, setMemoryText] = useState("");
  const [memoryTags, setMemoryTags] = useState("");
  const [metadataText, setMetadataText] = useState("{}");
  const [importance, setImportance] = useState("0.5");
  const [sourceId, setSourceId] = useState("");
  const [targetId, setTargetId] = useState("");
  const [relationshipType, setRelationshipType] =
    useState<Relationship["relationship_type"]>("related_to");

  const loadData = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const filters = { limit: PAGE_SIZE, offset, ...(tag.trim() ? { tag: tag.trim() } : {}) };
      const memoryResult = query.trim()
        ? await memoryApi.search(query.trim(), filters)
        : await memoryApi.list(filters);
      setMemories(memoryResult.items);
      setTotal(memoryResult.total);
      const relationshipResult = await memoryApi.listRelationships();
      setRelationships(relationshipResult.items);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Unable to load ENGRAM data.");
    } finally {
      setLoading(false);
    }
  }, [offset, query, tag]);

  useEffect(() => {
    void loadData();
  }, [loadData]);

  const memoryById = useMemo(
    () => new Map(memories.map((memory) => [memory.memory_id, memory])),
    [memories],
  );

  function resetForm() {
    setEditingId(null);
    setMemoryText("");
    setMemoryTags("");
    setMetadataText("{}");
    setImportance("0.5");
  }

  function startEdit(memory: Memory) {
    setEditingId(memory.memory_id);
    setMemoryText(memory.text);
    setMemoryTags(memory.tags.join(", "));
    setMetadataText(JSON.stringify(memory.metadata ?? {}, null, 2));
    setImportance(String(memory.importance ?? 0.5));
    setNotice("");
    setError("");
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  async function submitMemory(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const normalizedText = memoryText.trim();
    if (!normalizedText) {
      setError("Memory text is required.");
      return;
    }
    const metadata = parseMetadata(metadataText);
    if (!metadata) {
      setError("Metadata must be a valid JSON object.");
      return;
    }
    const parsedImportance = Number(importance);
    if (!Number.isFinite(parsedImportance) || parsedImportance < 0 || parsedImportance > 1) {
      setError("Importance must be a number from 0 to 1.");
      return;
    }

    setSaving(true);
    setError("");
    setNotice("");
    try {
      const input = {
        text: normalizedText,
        metadata,
        tags: memoryTags.split(",").map((item) => item.trim()).filter(Boolean),
        importance: parsedImportance,
      };
      if (editingId === null) {
        await memoryApi.create(input);
        setNotice("Memory created successfully.");
      } else {
        await memoryApi.update(editingId, input);
        setNotice(`Memory #${editingId} updated successfully.`);
      }
      resetForm();
      setOffset(0);
      await loadData();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Unable to save memory.");
    } finally {
      setSaving(false);
    }
  }

  async function forgetMemory(memory: Memory) {
    if (!window.confirm(`Permanently forget memory #${memory.memory_id}? This cannot be undone.`)) return;
    setError("");
    setNotice("");
    try {
      await memoryApi.forget(memory.memory_id);
      setNotice(`Memory #${memory.memory_id} forgotten.`);
      if (editingId === memory.memory_id) resetForm();
      await loadData();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Unable to forget memory.");
    }
  }

  async function submitRelationship(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const source = Number(sourceId);
    const target = Number(targetId);
    if (!Number.isInteger(source) || source <= 0 || !Number.isInteger(target) || target <= 0) {
      setError("Enter valid positive memory IDs for both ends of the relationship.");
      return;
    }
    if (source === target) {
      setError("A memory cannot be linked to itself.");
      return;
    }
    setSaving(true);
    setError("");
    setNotice("");
    try {
      await memoryApi.createRelationship({
        source_memory_id: source,
        target_memory_id: target,
        relationship_type: relationshipType,
      });
      setNotice(`Created directed link: #${source} → #${target} (${relationshipType}).`);
      setSourceId("");
      setTargetId("");
      await loadData();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Unable to create relationship.");
    } finally {
      setSaving(false);
    }
  }

  async function removeRelationship(relationship: Relationship) {
    if (!window.confirm(`Remove link #${relationship.relationship_id}?`)) return;
    setError("");
    setNotice("");
    try {
      await memoryApi.deleteRelationship(relationship.relationship_id);
      setNotice("Relationship removed.");
      await loadData();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Unable to remove relationship.");
    }
  }

  const outgoing = (id: number) =>
    relationships.filter((edge) => edge.source_memory_id === id).length;
  const incoming = (id: number) =>
    relationships.filter((edge) => edge.target_memory_id === id).length;

  return (
    <main className="app-shell">
      <header className="topbar">
        <a className="brand" href="/" aria-label="ENGRAM home">
          <span className="brand-mark">E</span>
          <span>ENGRAM</span>
        </a>
        <div className="connection"><span className="connection-dot" /> API <code>{API_BASE_URL}</code></div>
      </header>

      <section className="hero">
        <div>
          <p className="eyebrow">YOUR PERSONAL KNOWLEDGE GRAPH</p>
          <h1>Memory workspace<span>.</span></h1>
          <p className="hero-copy">Capture what matters. Find connections. Keep your knowledge alive.</p>
        </div>
        <div className="hero-stat"><strong>{total}</strong><span>memories in view</span></div>
      </section>

      <nav className="tabs" aria-label="Workspace sections">
        <button className={activeTab === "memories" ? "tab active" : "tab"} onClick={() => setActiveTab("memories")}>
          <span>◈</span> Memories <span className="tab-count">{total}</span>
        </button>
        <button aria-label="Relationships" className={activeTab === "relationships" ? "tab active" : "tab"} onClick={() => setActiveTab("relationships")}>
          <span>⌘</span> Relationships <span className="tab-count">{relationships.length}</span>
        </button>
      </nav>

      {error && <div className="alert alert-error" role="alert"><strong>Something went wrong</strong><span>{error}</span><button onClick={() => setError("")} aria-label="Dismiss error">×</button></div>}
      {notice && <div className="alert alert-success" role="status"><span>{notice}</span><button onClick={() => setNotice("")} aria-label="Dismiss notice">×</button></div>}

      {activeTab === "memories" ? (
        <section className="workspace-grid">
          <aside className="panel editor-panel">
            <div className="panel-heading">
              <div><p className="eyebrow">{editingId === null ? "NEW ENTRY" : `EDITING #${editingId}`}</p><h2>{editingId === null ? "Create a memory" : "Update memory"}</h2></div>
              {editingId !== null && <button className="icon-button" onClick={resetForm} aria-label="Cancel editing">×</button>}
            </div>
            <form onSubmit={submitMemory} className="memory-form">
              <label htmlFor="memory-text">Memory content</label>
              <textarea id="memory-text" rows={5} placeholder="What do you want ENGRAM to remember?" value={memoryText} onChange={(event) => setMemoryText(event.target.value)} required maxLength={100000} />
              <label htmlFor="memory-tags">Tags <span className="optional">· comma separated</span></label>
              <input id="memory-tags" value={memoryTags} onChange={(event) => setMemoryTags(event.target.value)} placeholder="work, ideas, personal" />
              <label htmlFor="memory-metadata">Metadata <span className="optional">· JSON object</span></label>
              <textarea id="memory-metadata" className="code-input" rows={3} value={metadataText} onChange={(event) => setMetadataText(event.target.value)} spellCheck={false} />
              <div className="form-row">
                <label htmlFor="memory-importance">Importance</label>
                <input id="memory-importance" className="importance-input" type="number" min="0" max="1" step="0.05" value={importance} onChange={(event) => setImportance(event.target.value)} />
              </div>
              <button className="primary-button" type="submit" disabled={saving}>{saving ? "Saving…" : editingId === null ? "＋ Save memory" : "Save changes"}</button>
            </form>
            <p className="form-footnote">Memories are stored in your configured ENGRAM backend.</p>
          </aside>

          <section className="panel list-panel">
            <div className="panel-heading list-heading">
              <div><p className="eyebrow">MEMORY INDEX</p><h2>Your memories <span className="subtle-count">({total})</span></h2></div>
              <button className="secondary-button" onClick={() => void loadData()} disabled={loading}>↻ Refresh</button>
            </div>
            <div className="search-row">
              <div className="search-input"><span>⌕</span><input aria-label="Search memories" placeholder="Search your memories…" value={query} onChange={(event) => { setOffset(0); setQuery(event.target.value); }} /></div>
              <input className="tag-filter" aria-label="Filter by tag" placeholder="Filter tag" value={tag} onChange={(event) => { setOffset(0); setTag(event.target.value); }} />
            </div>
            {loading ? <div className="state-message"><span className="spinner" /> Loading memories…</div> : memories.length === 0 ? (
              <div className="empty-state"><div className="empty-icon">◈</div><h3>{query || tag ? "No matching memories" : "Your memory is a blank canvas"}</h3><p>{query || tag ? "Try another search term or remove the tag filter." : "Save your first memory to start building your personal knowledge graph."}</p></div>
            ) : (
              <div className="memory-list">
                {memories.map((memory) => (
                  <article className="memory-card" key={memory.memory_id}>
                    <div className="memory-card-top"><span className="memory-id">MEMORY / {String(memory.memory_id).padStart(4, "0")}</span><span className="importance">IMP {(memory.importance ?? 0.5).toFixed(2)}</span></div>
                    <p className="memory-content">{memory.text}</p>
                    {memory.tags.length > 0 && <div className="tag-list">{memory.tags.map((item) => <span className="tag" key={item}>{item}</span>)}</div>}
                    <div className="memory-meta"><span>Created {formatDate(memory.created_at)}</span><span>{memory.access_count} accesses</span><span>{outgoing(memory.memory_id)} out · {incoming(memory.memory_id)} in</span></div>
                    <div className="memory-actions"><button className="text-button" onClick={() => startEdit(memory)}>Edit</button><button className="danger-button" onClick={() => void forgetMemory(memory)}>Forget</button></div>
                  </article>
                ))}
              </div>
            )}
            {!loading && total > PAGE_SIZE && <div className="pagination"><button className="secondary-button" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))}>← Previous</button><span>{offset + 1}–{Math.min(offset + PAGE_SIZE, total)} of {total}</span><button className="secondary-button" disabled={offset + PAGE_SIZE >= total} onClick={() => setOffset(offset + PAGE_SIZE)}>Next →</button></div>}
          </section>
        </section>
      ) : (
        <section className="relationship-layout">
          <section className="panel relationship-editor">
            <div className="panel-heading"><div><p className="eyebrow">GRAPH BUILDER</p><h2>Connect memories</h2></div></div>
            <p className="muted-copy">Relationships are directed. The arrow shows the source → target direction.</p>
            <form onSubmit={submitRelationship} className="relationship-form">
              <label htmlFor="source-id">Source memory ID</label>
              <input id="source-id" type="number" min="1" value={sourceId} onChange={(event) => setSourceId(event.target.value)} placeholder="e.g. 12" required />
              <div className="direction-arrow">↓ connects to</div>
              <label htmlFor="target-id">Target memory ID</label>
              <input id="target-id" type="number" min="1" value={targetId} onChange={(event) => setTargetId(event.target.value)} placeholder="e.g. 18" required />
              <label htmlFor="relationship-type">Relationship type</label>
              <select id="relationship-type" value={relationshipType} onChange={(event) => setRelationshipType(event.target.value)}>
                {RELATIONSHIP_TYPES.map((type) => <option key={type} value={type}>{type}</option>)}
              </select>
              <button className="primary-button" type="submit" disabled={saving}>＋ Create directed link</button>
            </form>
            <p className="form-footnote">Both memories must exist and be unexpired. Self-links are not allowed.</p>
          </section>

          <section className="panel list-panel">
            <div className="panel-heading"><div><p className="eyebrow">RELATIONSHIP MAP</p><h2>Memory connections <span className="subtle-count">({relationships.length})</span></h2></div><button className="secondary-button" onClick={() => void loadData()} disabled={loading}>↻ Refresh</button></div>
            {loading && relationships.length === 0 ? <div className="state-message"><span className="spinner" /> Loading relationships…</div> : relationships.length === 0 ? (
              <div className="empty-state"><div className="empty-icon">⌘</div><h3>No connections yet</h3><p>Connect two memory IDs to begin exploring how your knowledge relates.</p></div>
            ) : (
              <div className="edge-list">
                {relationships.map((edge) => (
                  <article className="edge-card" key={edge.relationship_id}>
                    <div className="edge-id">EDGE / {String(edge.relationship_id).padStart(4, "0")}</div>
                    <div className="edge-visual"><span className="node-chip">#{edge.source_memory_id}<small>source</small></span><span className="edge-line"><span>{edge.relationship_type}</span><b>→</b></span><span className="node-chip">#{edge.target_memory_id}<small>target</small></span></div>
                    <div className="edge-bottom"><span>{formatDate(edge.created_at)}</span><button className="danger-button" onClick={() => void removeRelationship(edge)}>Remove link</button></div>
                  </article>
                ))}
              </div>
            )}
          </section>
        </section>
      )}

      <footer className="footer"><span>ENGRAM · MEMORY SYSTEM</span><span>Persistent by design. Private by default.</span></footer>
    </main>
  );
}
