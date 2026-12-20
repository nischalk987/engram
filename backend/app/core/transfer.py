"""Portable, versioned JSON export and import for ENGRAM memory data."""
from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .memory_system import (
    MemoryRelationship,
    MemorySystem,
    MemorySystemError,
    _normalize_expiration,
    _normalize_metadata,
    _normalize_tags,
    _normalize_importance,
)

FORMAT_NAME = "engram-memory-export"
FORMAT_VERSION = 1
_RELATIONSHIP_TYPES = {"related_to", "supports", "contradicts"}


class MemoryTransferError(ValueError):
    """Raised when an export document is malformed or cannot be imported."""


@dataclass(frozen=True)
class ImportResult:
    """Summary of a validated import operation."""

    imported_memories: int
    imported_relationships: int
    skipped_memories: int
    skipped_relationships: int
    remapped_memory_ids: dict[int, int]
    remapped_relationship_ids: dict[int, int]
    dry_run: bool


def export_memory_data(memory: MemorySystem) -> dict[str, Any]:
    """Return a portable document without SQLite schema or implementation data."""
    if not isinstance(memory, MemorySystem):
        raise MemoryTransferError("memory must be a MemorySystem")
    memories = []
    for record in memory._all_records():
        (memory_id, text, _pattern, metadata, tags, expires_at,
         created_at, last_accessed_at, access_count, importance) = record
        memories.append({
            "memory_id": memory_id,
            "text": text,
            "metadata": json.loads(json.dumps(metadata, ensure_ascii=False, allow_nan=False)),
            "tags": list(tags),
            "expires_at": expires_at,
            "created_at": created_at,
            "last_accessed_at": last_accessed_at,
            "access_count": access_count,
            "importance": importance,
        })
    relationships = [
        {
            "relationship_id": relationship_id,
            "source_memory_id": source,
            "target_memory_id": target,
            "relationship_type": kind,
            "created_at": created_at,
        }
        for relationship_id, source, target, kind, created_at
        in memory._all_relationship_records()
    ]
    return {
        "format": FORMAT_NAME,
        "format_version": FORMAT_VERSION,
        "memories": memories,
        "relationships": relationships,
    }


def export_memory_json(memory: MemorySystem, *, indent: int = 2) -> str:
    """Serialize all memories and relationships as UTF-8-compatible JSON text."""
    if isinstance(indent, bool) or not isinstance(indent, int) or indent < 0:
        raise MemoryTransferError("indent must be a non-negative integer")
    try:
        return json.dumps(
            export_memory_data(memory), ensure_ascii=False, allow_nan=False, indent=indent
        )
    except (TypeError, ValueError) as exc:
        raise MemoryTransferError(f"could not serialize memory data: {exc}") from exc


def _positive_id(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise MemoryTransferError(f"{field} must be a positive integer")
    return value


def _timestamp(value: Any, field: str, *, nullable: bool = False) -> float | None:
    if value is None and nullable:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MemoryTransferError(f"{field} must be a finite positive timestamp")
    try:
        number = float(value)
    except (OverflowError, ValueError) as exc:
        raise MemoryTransferError(f"{field} must be a finite timestamp") from exc
    if not math.isfinite(number):
        raise MemoryTransferError(f"{field} must be a finite timestamp")
    return number


def _validate_document(document: str | Mapping[str, Any], memory: MemorySystem):
    if isinstance(document, str):
        try:
            document = json.loads(document)
        except (json.JSONDecodeError, TypeError) as exc:
            raise MemoryTransferError(f"invalid JSON document: {exc}") from exc
    if not isinstance(document, Mapping):
        raise MemoryTransferError("import document must be a JSON object")
    if document.get("format") != FORMAT_NAME:
        raise MemoryTransferError("unsupported or missing export format")
    version = document.get("format_version")
    if type(version) is not int or version != FORMAT_VERSION:
        raise MemoryTransferError(f"unsupported format_version: {version!r}")
    raw_memories = document.get("memories")
    raw_relationships = document.get("relationships")
    if not isinstance(raw_memories, list) or not isinstance(raw_relationships, list):
        raise MemoryTransferError("memories and relationships must be arrays")

    memories = []
    seen_memory_ids = set()
    for index, raw in enumerate(raw_memories):
        field = f"memories[{index}]"
        if not isinstance(raw, Mapping):
            raise MemoryTransferError(f"{field} must be an object")
        memory_id = _positive_id(raw.get("memory_id"), f"{field}.memory_id")
        if memory_id in seen_memory_ids:
            raise MemoryTransferError(f"duplicate memory_id: {memory_id}")
        seen_memory_ids.add(memory_id)
        text = raw.get("text")
        if not isinstance(text, str) or not text.strip():
            raise MemoryTransferError(f"{field}.text must be a non-empty string")
        try:
            normalized_text = text.strip()
            pattern = memory._encode_text(normalized_text)
            metadata = _normalize_metadata(raw.get("metadata"))
            tags = _normalize_tags(raw.get("tags"))
            expires_at = _normalize_expiration(raw.get("expires_at"))
        except (MemorySystemError, TypeError) as exc:
            raise MemoryTransferError(f"invalid {field}: {exc}") from exc
        created_at = _timestamp(raw.get("created_at"), f"{field}.created_at")
        last_accessed_at = _timestamp(
            raw.get("last_accessed_at"), f"{field}.last_accessed_at", nullable=True
        )
        access_count = raw.get("access_count")
        if isinstance(access_count, bool) or not isinstance(access_count, int) or access_count < 0:
            raise MemoryTransferError(f"{field}.access_count must be a non-negative integer")
        try:
            importance = _normalize_importance(raw.get("importance", 0.5))
        except (MemorySystemError, TypeError) as exc:
            raise MemoryTransferError(f"invalid {field}.importance: {exc}") from exc
        memories.append((memory_id, normalized_text, pattern, metadata, tags, expires_at,
                         created_at, last_accessed_at, access_count, importance))

    relationships = []
    seen_relationship_ids = set()
    seen_edges = set()
    for index, raw in enumerate(raw_relationships):
        field = f"relationships[{index}]"
        if not isinstance(raw, Mapping):
            raise MemoryTransferError(f"{field} must be an object")
        relationship_id = _positive_id(
            raw.get("relationship_id"), f"{field}.relationship_id"
        )
        if relationship_id in seen_relationship_ids:
            raise MemoryTransferError(f"duplicate relationship_id: {relationship_id}")
        seen_relationship_ids.add(relationship_id)
        source = _positive_id(raw.get("source_memory_id"), f"{field}.source_memory_id")
        target = _positive_id(raw.get("target_memory_id"), f"{field}.target_memory_id")
        kind = raw.get("relationship_type")
        if source == target or source not in seen_memory_ids or target not in seen_memory_ids:
            raise MemoryTransferError(f"{field} references an invalid memory endpoint")
        if not isinstance(kind, str) or kind not in _RELATIONSHIP_TYPES:
            raise MemoryTransferError(f"{field}.relationship_type is unsupported")
        edge_key = (source, target, kind)
        if edge_key in seen_edges:
            raise MemoryTransferError(f"duplicate relationship: {edge_key}")
        seen_edges.add(edge_key)
        created_at = _timestamp(raw.get("created_at"), f"{field}.created_at")
        relationships.append((relationship_id, source, target, kind, created_at))
    return memories, relationships


def import_memory_data(
    memory: MemorySystem,
    document: str | Mapping[str, Any],
    *,
    on_conflict: str = "error",
    dry_run: bool = False,
) -> ImportResult:
    """Validate then atomically import records; conflicts are error, skip, or remap."""
    if not isinstance(memory, MemorySystem):
        raise MemoryTransferError("memory must be a MemorySystem")
    if not isinstance(on_conflict, str) or on_conflict not in {"error", "skip", "remap"}:
        raise MemoryTransferError("on_conflict must be 'error', 'skip', or 'remap'")
    if not isinstance(dry_run, bool):
        raise MemoryTransferError("dry_run must be a boolean")

    records, edges = _validate_document(document, memory)
    existing_memory_ids = set(memory._patterns)
    existing_relationship_ids = set(memory._relationships)
    incoming_memory_ids = {record[0] for record in records}
    incoming_relationship_ids = {edge[0] for edge in edges}
    memory_collisions = incoming_memory_ids & existing_memory_ids
    relationship_collisions = incoming_relationship_ids & existing_relationship_ids
    if on_conflict == "error" and (memory_collisions or relationship_collisions):
        raise MemoryTransferError(
            "ID conflict: "
            f"memory IDs {sorted(memory_collisions)}, "
            f"relationship IDs {sorted(relationship_collisions)}"
        )

    memory_id_map: dict[int, int] = {}
    skipped_memory_ids: set[int] = set()
    next_memory_id = memory._next_memory_id
    planned_records = []
    for record in records:
        source_id = record[0]
        if source_id in memory_collisions and on_conflict == "skip":
            skipped_memory_ids.add(source_id)
            continue
        target_id = source_id
        if source_id in memory_collisions and on_conflict == "remap":
            while next_memory_id in existing_memory_ids or next_memory_id in incoming_memory_ids or next_memory_id in memory_id_map.values():
                next_memory_id += 1
            target_id = next_memory_id
            next_memory_id += 1
        else:
            next_memory_id = max(next_memory_id, target_id + 1)
        memory_id_map[source_id] = target_id
        planned_records.append((target_id, *record[1:]))

    next_relationship_id = memory._next_relationship_id
    planned_edges = []
    existing_edge_keys = {(edge.source_memory_id, edge.target_memory_id, edge.relationship_type) for edge in memory._relationships.values()}
    skipped_relationships = 0
    remapped_relationship_ids: dict[int, int] = {}
    for relationship_id, source, target, kind, created_at in edges:
        if source in skipped_memory_ids or target in skipped_memory_ids:
            skipped_relationships += 1
            continue
        if relationship_id in relationship_collisions and on_conflict == "skip":
            skipped_relationships += 1
            continue
        mapped_edge_key = (memory_id_map[source], memory_id_map[target], kind)
        if mapped_edge_key in existing_edge_keys:
            skipped_relationships += 1
            continue
        target_relationship_id = relationship_id
        if relationship_id in relationship_collisions and on_conflict == "remap":
            while next_relationship_id in existing_relationship_ids or next_relationship_id in incoming_relationship_ids or next_relationship_id in remapped_relationship_ids.values():
                next_relationship_id += 1
            target_relationship_id = next_relationship_id
            next_relationship_id += 1
            remapped_relationship_ids[relationship_id] = target_relationship_id
        else:
            next_relationship_id = max(next_relationship_id, target_relationship_id + 1)
        planned_edges.append((
            target_relationship_id, memory_id_map[source], memory_id_map[target], kind, created_at
        ))
        existing_edge_keys.add(mapped_edge_key)

    result = ImportResult(
        imported_memories=len(planned_records),
        imported_relationships=len(planned_edges),
        skipped_memories=len(skipped_memory_ids),
        skipped_relationships=skipped_relationships,
        remapped_memory_ids={
            source: target for source, target in memory_id_map.items() if source != target
        },
        remapped_relationship_ids=remapped_relationship_ids,
        dry_run=dry_run,
    )
    if dry_run:
        return result

    old = (
        dict(memory._patterns), dict(memory._texts), dict(memory._metadata),
        dict(memory._tags), dict(memory._expires_at), dict(memory._created_at),
        dict(memory._last_accessed_at), dict(memory._access_count),
        dict(memory._importance), dict(memory._relationships), memory._next_memory_id, memory._next_relationship_id,
    )
    try:
        for record in planned_records:
            (memory_id, text, pattern, metadata, tags, expires_at,
             created_at, last_accessed_at, access_count, importance) = record
            memory._patterns[memory_id] = pattern
            memory._texts[memory_id] = text
            memory._metadata[memory_id] = metadata
            memory._tags[memory_id] = tags
            memory._expires_at[memory_id] = expires_at
            memory._created_at[memory_id] = created_at
            memory._last_accessed_at[memory_id] = last_accessed_at
            memory._access_count[memory_id] = access_count
            memory._importance[memory_id] = importance
        for relationship_id, source, target, kind, created_at in planned_edges:
            memory._relationships[relationship_id] = MemoryRelationship(
                relationship_id, source, target, kind, created_at
            )
        memory._next_memory_id = max(memory._next_memory_id, next_memory_id)
        memory._next_relationship_id = max(memory._next_relationship_id, next_relationship_id)
        memory._refresh_active_memories()
        memory._persist()
    except Exception as exc:
        (memory._patterns, memory._texts, memory._metadata, memory._tags,
         memory._expires_at, memory._created_at, memory._last_accessed_at,
         memory._access_count, memory._importance, memory._relationships, memory._next_memory_id,
         memory._next_relationship_id) = old
        memory._refresh_active_memories()
        if isinstance(exc, MemoryTransferError):
            raise
        raise MemoryTransferError(f"import failed; no records were committed: {exc}") from exc
    return result
