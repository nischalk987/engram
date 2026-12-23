"""Typed entity-aware knowledge graph layered over ENGRAM's memory graph.

The graph ledger is persisted in the same SQLite metadata store as memories.
Memory-to-memory relationships remain authoritative and are included in bounded
traversal; entity edges add typed context without replacing those APIs.
"""
from __future__ import annotations

import json
import math
import threading
import time
from collections import deque
from typing import Any, Callable

from ..storage.sqlite_store import SQLiteMemoryStore, SQLiteStoreError


ENTITY_TYPES = {"person", "project", "event", "concept", "organization", "place", "other"}
ENTITY_RELATIONSHIP_TYPES = {
    "works_on", "happened_at", "depends_on", "part_of", "owned_by",
    "created_by", "located_in", "related_to", "participates_in",
    "uses", "caused_by", "member_of",
}
MEMORY_LINK_TYPES = {"mentions", "describes", "about", "evidence_for", "evidence_against"}


class KnowledgeGraphError(ValueError):
    """Raised when a typed knowledge graph operation is invalid."""


def _json_object(value: Any, name: str) -> dict:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise KnowledgeGraphError(f"{name} must be a JSON object")
    try:
        return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise KnowledgeGraphError(f"{name} must contain finite JSON values") from exc


def _timestamp(value: float | None, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise KnowledgeGraphError(f"{name} must be a finite Unix timestamp or null")
    return float(value)


class KnowledgeGraph:
    """Entity nodes and typed edges with provenance-preserving bounded traversal."""

    def __init__(self, store: SQLiteMemoryStore | None, memory_exists: Callable[[int], bool],
                 memory_metadata: Callable[[int], dict], clock: Callable[[], float] | None = None):
        self._store = store
        self._memory_exists = memory_exists
        self._memory_metadata = memory_metadata
        self._clock = clock or time.time
        self._lock = threading.RLock()
        self._state = {"entities": [], "memory_links": [], "entity_relationships": [],
                       "next_entity_id": 1, "next_memory_link_id": 1,
                       "next_entity_relationship_id": 1}
        if store is not None:
            try:
                loaded = store.load_knowledge_graph()
                for key in self._state:
                    if key in loaded:
                        self._state[key] = loaded[key]
                self._validate_state()
            except (SQLiteStoreError, TypeError, KeyError) as exc:
                raise KnowledgeGraphError(str(exc)) from exc

    def _validate_state(self):
        if any(not isinstance(self._state[k], list) for k in ("entities", "memory_links", "entity_relationships")):
            raise KnowledgeGraphError("persisted graph collections must be lists")
        ids = [item["entity_id"] for item in self._state["entities"]]
        if len(ids) != len(set(ids)) or any(type(i) is not int or i <= 0 for i in ids):
            raise KnowledgeGraphError("persisted entity IDs are invalid or duplicated")
        known = set(ids)
        for link in self._state["memory_links"]:
            if link["entity_id"] not in known or type(link["memory_id"]) is not int:
                raise KnowledgeGraphError("persisted memory link references an unknown entity or memory ID")
        for edge in self._state["entity_relationships"]:
            if edge["source_entity_id"] not in known or edge["target_entity_id"] not in known:
                raise KnowledgeGraphError("persisted entity relationship references an unknown entity")
            if edge["source_entity_id"] == edge["target_entity_id"]:
                raise KnowledgeGraphError("persisted entity relationship cannot be a self-edge")

    def _save(self):
        if self._store is not None:
            try:
                self._store.save_knowledge_graph(self._state)
            except SQLiteStoreError as exc:
                raise KnowledgeGraphError(str(exc)) from exc

    def _entity(self, entity_id: int) -> dict:
        for entity in self._state["entities"]:
            if entity["entity_id"] == entity_id:
                return entity
        raise KnowledgeGraphError(f"unknown entity_id: {entity_id}")

    def create_entity(self, name: str, entity_type: str, *, properties: dict | None = None) -> dict:
        if not isinstance(name, str) or not name.strip() or len(name.strip()) > 300:
            raise KnowledgeGraphError("name must be non-empty text of at most 300 characters")
        if not isinstance(entity_type, str) or entity_type.strip().lower() not in ENTITY_TYPES:
            raise KnowledgeGraphError("entity_type must be one of: " + ", ".join(sorted(ENTITY_TYPES)))
        name = name.strip()
        kind = entity_type.strip().lower()
        props = _json_object(properties, "properties")
        key = " ".join(name.casefold().split())
        with self._lock:
            for entity in self._state["entities"]:
                if entity["canonical_key"] == key and entity["entity_type"] == kind:
                    return dict(entity)
            now = float(self._clock())
            entity = {"entity_id": self._state["next_entity_id"], "name": name,
                      "entity_type": kind, "canonical_key": key, "properties": props,
                      "created_at": now, "updated_at": now}
            self._state["next_entity_id"] += 1
            self._state["entities"].append(entity)
            self._save()
            return dict(entity)

    def list_entities(self, *, entity_type: str | None = None, limit: int = 100, offset: int = 0) -> list[dict]:
        if entity_type is not None and entity_type not in ENTITY_TYPES:
            raise KnowledgeGraphError("invalid entity_type")
        if not 1 <= limit <= 500 or offset < 0:
            raise KnowledgeGraphError("limit must be 1..500 and offset must be non-negative")
        with self._lock:
            items = [dict(x) for x in self._state["entities"] if entity_type is None or x["entity_type"] == entity_type]
            return sorted(items, key=lambda x: x["entity_id"])[offset:offset + limit]

    def link_memory(self, memory_id: int, entity_id: int, relationship_type: str = "mentions",
                    *, provenance: dict | None = None, valid_from: float | None = None,
                    valid_until: float | None = None) -> dict:
        if type(memory_id) is not int or memory_id <= 0 or not self._memory_exists(memory_id):
            raise KnowledgeGraphError(f"unknown memory_id: {memory_id}")
        if not isinstance(relationship_type, str) or relationship_type.strip().lower() not in MEMORY_LINK_TYPES:
            raise KnowledgeGraphError("unsupported memory-entity relationship_type")
        start, end = _timestamp(valid_from, "valid_from"), _timestamp(valid_until, "valid_until")
        if start is not None and end is not None and start > end:
            raise KnowledgeGraphError("valid_from cannot be after valid_until")
        self._entity(entity_id)
        with self._lock:
            kind = relationship_type.strip().lower()
            for item in self._state["memory_links"]:
                if (item["memory_id"], item["entity_id"], item["relationship_type"]) == (memory_id, entity_id, kind):
                    return dict(item)
            item = {"link_id": self._state["next_memory_link_id"], "memory_id": memory_id,
                    "entity_id": entity_id, "relationship_type": kind,
                    "provenance": _json_object(provenance, "provenance"),
                    "valid_from": start, "valid_until": end,
                    "contradiction_metadata": self._memory_metadata(memory_id).get("_engram_contradictions", {}),
                    "created_at": float(self._clock())}
            self._state["next_memory_link_id"] += 1
            self._state["memory_links"].append(item)
            self._save()
            return dict(item)

    def create_relationship(self, source_entity_id: int, target_entity_id: int,
                            relationship_type: str, *, metadata: dict | None = None,
                            valid_from: float | None = None, valid_until: float | None = None) -> dict:
        if type(source_entity_id) is not int or type(target_entity_id) is not int:
            raise KnowledgeGraphError("entity IDs must be integers")
        if source_entity_id == target_entity_id:
            raise KnowledgeGraphError("entity relationship cannot connect an entity to itself")
        self._entity(source_entity_id)
        self._entity(target_entity_id)
        if not isinstance(relationship_type, str) or relationship_type.strip().lower() not in ENTITY_RELATIONSHIP_TYPES:
            raise KnowledgeGraphError("unsupported entity relationship_type")
        start, end = _timestamp(valid_from, "valid_from"), _timestamp(valid_until, "valid_until")
        if start is not None and end is not None and start > end:
            raise KnowledgeGraphError("valid_from cannot be after valid_until")
        kind = relationship_type.strip().lower()
        with self._lock:
            for edge in self._state["entity_relationships"]:
                if (edge["source_entity_id"], edge["target_entity_id"], edge["relationship_type"]) == (source_entity_id, target_entity_id, kind):
                    return dict(edge)
            edge = {"relationship_id": self._state["next_entity_relationship_id"],
                    "source_entity_id": source_entity_id, "target_entity_id": target_entity_id,
                    "relationship_type": kind, "metadata": _json_object(metadata, "metadata"),
                    "valid_from": start, "valid_until": end, "created_at": float(self._clock())}
            self._state["next_entity_relationship_id"] += 1
            self._state["entity_relationships"].append(edge)
            self._save()
            return dict(edge)

    def traverse(self, start_entity_id: int, *, max_depth: int = 2, limit: int = 100,
                 include_memories: bool = True, as_of: float | None = None) -> dict:
        if type(max_depth) is not int or not 1 <= max_depth <= 5:
            raise KnowledgeGraphError("max_depth must be between 1 and 5")
        if type(limit) is not int or not 1 <= limit <= 500:
            raise KnowledgeGraphError("limit must be between 1 and 500")
        self._entity(start_entity_id)
        point = float(self._clock()) if as_of is None else _timestamp(as_of, "as_of")
        with self._lock:
            entities = {x["entity_id"]: x for x in self._state["entities"]}
            adjacency: dict[int, list[tuple[int, dict]]] = {}
            for edge in self._state["entity_relationships"]:
                if edge["valid_from"] is not None and edge["valid_from"] > point: continue
                if edge["valid_until"] is not None and edge["valid_until"] < point: continue
                adjacency.setdefault(edge["source_entity_id"], []).append((edge["target_entity_id"], edge))
            queue = deque([(start_entity_id, 0)])
            visited = {start_entity_id}
            nodes, edges, memories = [], [], []
            while queue and len(nodes) + len(edges) + len(memories) < limit:
                current, depth = queue.popleft()
                if depth:
                    nodes.append({"entity": dict(entities[current]), "depth": depth})
                if include_memories:
                    for link in sorted((x for x in self._state["memory_links"] if x["entity_id"] == current),
                                       key=lambda x: (x["memory_id"], x["link_id"])):
                        if link["valid_from"] is not None and link["valid_from"] > point: continue
                        if link["valid_until"] is not None and link["valid_until"] < point: continue
                        if self._memory_exists(link["memory_id"]):
                            memories.append({**dict(link), "memory": {"memory_id": link["memory_id"]},
                                             "depth": depth})
                if depth >= max_depth: continue
                for target, edge in sorted(adjacency.get(current, []), key=lambda item: (item[0], item[1]["relationship_id"])):
                    edges.append({**dict(edge), "depth": depth + 1})
                    if target not in visited:
                        visited.add(target)
                        queue.append((target, depth + 1))
            return {"start_entity_id": start_entity_id, "max_depth": max_depth,
                    "as_of": point, "entities": nodes[:limit], "relationships": edges[:limit],
                    "memory_links": memories[:limit]}

    def merge_entities(self, source_entity_id: int, target_entity_id: int) -> dict:
        if source_entity_id == target_entity_id:
            raise KnowledgeGraphError("cannot merge an entity into itself")
        with self._lock:
            source, target = self._entity(source_entity_id), self._entity(target_entity_id)
            backup = json.loads(json.dumps(self._state))
            try:
                for link in self._state["memory_links"]:
                    if link["entity_id"] == source_entity_id:
                        link["entity_id"] = target_entity_id
                unique_links = {}
                for link in self._state["memory_links"]:
                    key = (link["memory_id"], link["entity_id"], link["relationship_type"])
                    if key not in unique_links: unique_links[key] = link
                    else:
                        unique_links[key]["provenance"] = {"merged": [unique_links[key]["provenance"], link["provenance"]]}
                self._state["memory_links"] = list(unique_links.values())
                for edge in self._state["entity_relationships"]:
                    if edge["source_entity_id"] == source_entity_id: edge["source_entity_id"] = target_entity_id
                    if edge["target_entity_id"] == source_entity_id: edge["target_entity_id"] = target_entity_id
                self._state["entity_relationships"] = [e for e in self._state["entity_relationships"]
                    if e["source_entity_id"] != e["target_entity_id"]]
                unique_edges = {}
                for edge in self._state["entity_relationships"]:
                    key = (edge["source_entity_id"], edge["target_entity_id"], edge["relationship_type"])
                    if key not in unique_edges: unique_edges[key] = edge
                    else: unique_edges[key]["metadata"] = {"merged": [unique_edges[key]["metadata"], edge["metadata"]]}
                self._state["entity_relationships"] = list(unique_edges.values())
                self._state["entities"] = [e for e in self._state["entities"] if e["entity_id"] != source_entity_id]
                target["properties"] = {**source["properties"], **target["properties"]}
                target["updated_at"] = float(self._clock())
                self._save()
                return {"source_entity_id": source_entity_id, "target_entity_id": target_entity_id,
                        "merged": True, "memory_links_preserved": sum(1 for x in self._state["memory_links"] if x["entity_id"] == target_entity_id),
                        "relationships_preserved": len(self._state["entity_relationships"])}
            except Exception:
                self._state = backup
                raise

    def forget_memory(self, memory_id: int) -> int:
        with self._lock:
            before = len(self._state["memory_links"])
            self._state["memory_links"] = [x for x in self._state["memory_links"] if x["memory_id"] != memory_id]
            removed = before - len(self._state["memory_links"])
            if removed: self._save()
            return removed

    def graph_snapshot(self) -> dict:
        with self._lock:
            return json.loads(json.dumps(self._state))
