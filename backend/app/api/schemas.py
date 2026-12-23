"""Validated request and response models for the ENGRAM HTTP API."""
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator, model_validator


class StoreMemoryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=100_000)
    metadata: dict[str, Any] = Field(default_factory=dict)
    tags: list[str] = Field(default_factory=list)
    ttl_seconds: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    expires_at: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    importance: float = Field(default=0.5, ge=0, le=1, allow_inf_nan=False, strict=True)
    user_confidence: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False, strict=True)
    system_confidence: float = Field(default=0.5, ge=0, le=1, allow_inf_nan=False, strict=True)
    valid_from: float | str | None = None
    valid_until: float | str | None = None
    recorded_at: float | str | None = None

    @model_validator(mode="after")
    def validate_expiration_options(self):
        if self.ttl_seconds is not None and self.expires_at is not None:
            raise ValueError("provide either ttl_seconds or expires_at, not both")
        return self

    @field_validator("text")
    @classmethod
    def reject_whitespace_only(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text must not be empty or whitespace-only")
        return value

    @field_validator("tags")
    @classmethod
    def validate_tags(cls, value: list[str]) -> list[str]:
        if any(not isinstance(tag, str) or not tag.strip() for tag in value):
            raise ValueError("tags must contain non-empty strings")
        result, seen = [], set()
        for tag in value:
            normalized = tag.strip()
            if normalized.casefold() not in seen:
                result.append(normalized)
                seen.add(normalized.casefold())
        return result


class UpdateMemoryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=100_000)
    metadata: dict[str, Any] | None = None
    tags: list[str] | None = None
    expires_at: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    importance: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False, strict=True)

    @field_validator("expires_at", mode="before")
    @classmethod
    def allow_null_expiration(cls, value):
        return value

    @field_validator("text")
    @classmethod
    def reject_whitespace_only(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text must not be empty or whitespace-only")
        return value

    @field_validator("tags")
    @classmethod
    def validate_tags(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        if any(not isinstance(tag, str) or not tag.strip() for tag in value):
            raise ValueError("tags must contain non-empty strings")
        result, seen = [], set()
        for tag in value:
            normalized = tag.strip()
            if normalized.casefold() not in seen:
                result.append(normalized)
                seen.add(normalized.casefold())
        return result


class RetrieveMemoryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=100_000)
    max_iterations: int = Field(default=20, ge=1, le=10_000)

    @field_validator("text")
    @classmethod
    def reject_whitespace_only(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text must not be empty or whitespace-only")
        return value


class SupersedeMemoryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=100_000)
    valid_from: float | str | None = None
    valid_until: float | str | None = None
    recorded_at: float | str | None = None
    reason: str = Field(default="fact superseded", min_length=1, max_length=500)
    metadata: dict[str, Any] | None = None
    tags: list[str] | None = None
    importance: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False, strict=True)

    @field_validator("text")
    @classmethod
    def reject_whitespace_only(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text must not be empty or whitespace-only")
        return value

    @field_validator("reason")
    @classmethod
    def normalize_reason(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("reason must not be empty or whitespace-only")
        return value.strip()


class ConsolidateMemoriesRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_memory_ids: list[int] = Field(min_length=2, max_length=100)
    text: str = Field(min_length=1, max_length=100_000)
    metadata: dict[str, Any] = Field(default_factory=dict)
    tags: list[str] | None = None
    importance: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False, strict=True)
    source_lifecycle: str = Field(default="retain", pattern="^(retain|archive)$")
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=200)
    required_facts: list[str] | None = Field(default=None, max_length=500)
    required_attributes: dict[str, Any] | None = None

    @field_validator("required_facts")
    @classmethod
    def validate_required_facts(cls, value):
        if value is not None and any(not isinstance(item, str) or not item.strip() for item in value):
            raise ValueError("required_facts must contain non-empty strings")
        return value

    @field_validator("source_memory_ids")
    @classmethod
    def validate_source_ids(cls, value: list[int]) -> list[int]:
        if any(isinstance(item, bool) or not isinstance(item, int) or item <= 0 for item in value):
            raise ValueError("source_memory_ids must contain positive integers")
        if len(value) != len(set(value)):
            raise ValueError("source_memory_ids must not contain duplicates")
        return value

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text must not be empty or whitespace-only")
        return value

    @field_validator("tags")
    @classmethod
    def validate_tags(cls, value):
        if value is not None and any(not isinstance(tag, str) or not tag.strip() for tag in value):
            raise ValueError("tags must contain non-empty strings")
        return value


class ConsolidationResponse(BaseModel):
    memory: "MemoryResponse"
    source_memory_ids: list[int]
    consolidated_at: float
    replayed: bool = False



class CreateConsolidationReviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_memory_ids: list[StrictInt] = Field(min_length=2, max_length=100)
    proposed_text: str = Field(min_length=1, max_length=100_000)
    metadata: dict[str, Any] = Field(default_factory=dict)
    tags: list[str] | None = None
    importance: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False, strict=True)
    source_lifecycle: str = Field(default="retain", pattern="^(retain|archive)$")
    reasons: list[str] = Field(default_factory=list, max_length=20)
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=200)

    @field_validator("source_memory_ids")
    @classmethod
    def validate_unique_ids(cls, value):
        if any(isinstance(item, bool) or item <= 0 for item in value):
            raise ValueError("source_memory_ids must contain positive integers")
        if len(value) != len(set(value)):
            raise ValueError("source_memory_ids must not contain duplicates")
        return value

    @field_validator("proposed_text")
    @classmethod
    def validate_proposed_text(cls, value):
        if not value.strip():
            raise ValueError("proposed_text must not be empty or whitespace-only")
        return value

    @field_validator("tags")
    @classmethod
    def validate_review_tags(cls, value):
        if value is not None and any(not isinstance(tag, str) or not tag.strip() for tag in value):
            raise ValueError("tags must contain non-empty strings")
        return value

    @field_validator("reasons")
    @classmethod
    def validate_reasons(cls, value):
        if any(not isinstance(reason, str) or not reason.strip() for reason in value):
            raise ValueError("reasons must contain non-empty strings")
        return [reason.strip() for reason in value]


class DecideConsolidationReviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    decision: str = Field(pattern="^(approve|reject)$")
    reviewer: str = Field(min_length=1, max_length=200)
    expected_fingerprint: str = Field(min_length=1, max_length=128)
    proposed_text: str | None = Field(default=None, max_length=100_000)
    source_lifecycle: str | None = Field(default=None, pattern="^(retain|archive)$")
    confirm_conflicts: bool = False
    confirm_destructive: bool = False

    @field_validator("reviewer")
    @classmethod
    def validate_reviewer(cls, value):
        if not value.strip():
            raise ValueError("reviewer must not be empty or whitespace-only")
        return value.strip()

    @field_validator("proposed_text")
    @classmethod
    def validate_edited_text(cls, value):
        if value is not None and not value.strip():
            raise ValueError("proposed_text must not be empty or whitespace-only")
        return value


class ConsolidationReviewListResponse(BaseModel):
    items: list[dict[str, Any]]
    total: int


class TemporalResolveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    as_of: float | str | None = None


class HybridRetrieveMemoryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=100_000)
    top_k: int = Field(default=10, ge=1, le=1000)
    semantic_weight: float = Field(default=0.4, ge=0, le=1, allow_inf_nan=False)
    associative_weight: float = Field(default=0.3, ge=0, le=1, allow_inf_nan=False)
    importance_weight: float = Field(default=0.1, ge=0, le=1, allow_inf_nan=False)
    recency_weight: float = Field(default=0.1, ge=0, le=1, allow_inf_nan=False)
    frequency_weight: float = Field(default=0.1, ge=0, le=1, allow_inf_nan=False)
    max_iterations: int = Field(default=20, ge=1, le=10_000)
    explain: bool = False
    tag: str | None = Field(default=None, min_length=1, max_length=100)
    min_importance: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    lifecycle_states: list[str] = Field(default_factory=lambda: ["active"])
    created_after: float | None = None
    created_before: float | None = None
    memory_type: str | None = Field(default=None, min_length=1, max_length=100)
    metadata_filters: dict[str, Any] = Field(default_factory=dict)

    @field_validator("tag", "memory_type")
    @classmethod
    def normalize_optional_text(cls, value):
        return value.strip() if value is not None else None

    @field_validator("text")
    @classmethod
    def reject_whitespace_only(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text must not be empty or whitespace-only")
        return value

    @field_validator("lifecycle_states")
    @classmethod
    def validate_lifecycle_states(cls, value):
        allowed = {"active", "archived", "expired"}
        if not value or any(item not in allowed for item in value):
            raise ValueError("lifecycle_states may contain only active, archived, expired")
        return list(dict.fromkeys(value))

    @model_validator(mode="after")
    def validate_weights_and_time_range(self):
        weights = (self.semantic_weight, self.associative_weight, self.importance_weight,
                   self.recency_weight, self.frequency_weight)
        if abs(sum(weights) - 1.0) > 1e-9:
            raise ValueError("all ranking weights must sum to 1")
        if self.created_after is not None and self.created_before is not None and self.created_after > self.created_before:
            raise ValueError("created_after cannot be after created_before")
        return self


class RetrievalSignalExplanation(BaseModel):
    value: Any = None
    weight: float | None = None
    contribution: float | None = None
    status: str


class RetrievalExplanation(BaseModel):
    ranking_method: str
    score_formula: str
    signals: dict[str, RetrievalSignalExplanation]
    score_contributions: dict[str, float]
    filters: dict[str, Any]
    supporting_source_memory_ids: list[int]
    relationship_paths: list[dict[str, Any]]
    tie_break: list[str]


class HybridRetrievalItem(BaseModel):
    memory_id: int
    text: str
    semantic_score: float
    associative_score: float
    combined_score: float
    explanation: RetrievalExplanation | None = None


class HybridRetrieveMemoryResponse(BaseModel):
    items: list[HybridRetrievalItem]
    total: int
    top_k: int
    semantic_weight: float
    associative_weight: float
    importance_weight: float
    recency_weight: float
    frequency_weight: float
    filters: dict[str, Any] = Field(default_factory=dict)


class MemoryResponse(BaseModel):
    memory_id: int
    text: str
    pattern: list[int]
    metadata: dict[str, Any] = Field(default_factory=dict)
    tags: list[str] = Field(default_factory=list)
    expires_at: float | None = None
    created_at: float
    last_accessed_at: float | None = None
    access_count: int = 0
    importance: float = 0.5


class MemoryListItem(BaseModel):
    memory_id: int
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    tags: list[str] = Field(default_factory=list)
    expires_at: float | None = None
    created_at: float
    last_accessed_at: float | None = None
    access_count: int = 0
    importance: float = 0.5


class TemporalVersionItem(BaseModel):
    memory_id: int
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: float
    valid_from: float
    valid_until: float | None = None
    recorded_at: float | None = None
    previous_version_id: int | None = None
    reason: str | None = None


class TemporalResolveResponse(BaseModel):
    status: str
    as_of: float
    selected: TemporalVersionItem | None = None
    candidates: list[TemporalVersionItem] = Field(default_factory=list)


class MemoryListResponse(BaseModel):
    items: list[MemoryListItem]
    total: int
    limit: int
    offset: int


class RetrieveMemoryResponse(BaseModel):
    pattern: list[int]
    matching_memory_ids: list[int]
    iterations: int
    converged: bool


class ForgetMemoryResponse(BaseModel):
    memory_id: int
    forgotten: bool


class HealthResponse(BaseModel):
    status: str
    memory_count: int
    vector_size: int
    storage: str
    components: dict[str, str] = Field(default_factory=dict)


class CreateRelationshipRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_memory_id: int = Field(gt=0, strict=True)
    target_memory_id: int = Field(gt=0, strict=True)
    relationship_type: str = Field(default="related_to", min_length=1, max_length=32)

    @field_validator("relationship_type")
    @classmethod
    def validate_relationship_type(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized not in {"related_to", "supports", "contradicts"}:
            raise ValueError("relationship_type must be one of: related_to, supports, contradicts")
        return normalized


class MemoryRelationshipResponse(BaseModel):
    relationship_id: int
    source_memory_id: int
    target_memory_id: int
    relationship_type: str
    created_at: float


class MemoryRelationshipListResponse(BaseModel):
    items: list[MemoryRelationshipResponse]
    total: int


class DeleteRelationshipResponse(BaseModel):
    relationship_id: int
    deleted: bool


class MemoryTraversalItem(BaseModel):
    memory_id: int
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    tags: list[str] = Field(default_factory=list)
    expires_at: float | None = None
    created_at: float
    last_accessed_at: float | None = None
    access_count: int = 0
    importance: float = 0.5
    depth: int = Field(ge=1)


class MemoryTraversalResponse(BaseModel):
    start_memory_id: int
    direction: str = Field(pattern="^(outgoing|incoming|both)$")
    max_depth: int
    items: list[MemoryTraversalItem]
    total: int


class AddEvidenceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: str = Field(pattern="^(supports|contradicts)$")
    source_memory_id: int | None = Field(default=None, gt=0, strict=True)
    source_type: str = Field(default="unspecified", min_length=1, max_length=100)
    provenance: str = Field(default="", max_length=2000)
    strength: float = Field(default=1.0, ge=0, le=1, allow_inf_nan=False, strict=True)


class SetConfidenceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    user_confidence: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False, strict=True)


class MemoryConfidenceResponse(BaseModel):
    memory_id: int
    user_confidence: float | None
    system_confidence: float
    evidence_strength: float
    evidence_count: int
    supporting_count: int
    conflicting_count: int
    needs_review: bool
    evidence: list[dict[str, Any]]



class DetectContradictionsResponse(BaseModel):
    items: list[dict[str, Any]]
    total: int


class UpdateContradictionStatusRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: str = Field(pattern="^(unresolved|confirmed|resolved|dismissed)$")


class ContradictionListResponse(BaseModel):
    items: list[dict[str, Any]]
    total: int


class ConsolidationDryRunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dry_run: bool


class ConsolidationControlRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reason: str = Field(default="operator", min_length=1, max_length=200)

    @field_validator("reason")
    @classmethod
    def validate_reason(cls, value):
        if not value.strip():
            raise ValueError("reason must be non-empty")
        return value.strip()


class CreateEntityRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=300)
    entity_type: str = Field(min_length=1, max_length=32)
    properties: dict[str, Any] = Field(default_factory=dict)


class EntityResponse(BaseModel):
    entity_id: int
    name: str
    entity_type: str
    canonical_key: str
    properties: dict[str, Any]
    created_at: float
    updated_at: float


class LinkMemoryEntityRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    memory_id: int = Field(gt=0, strict=True)
    entity_id: int = Field(gt=0, strict=True)
    relationship_type: str = Field(default="mentions", min_length=1, max_length=32)
    provenance: dict[str, Any] = Field(default_factory=dict)
    valid_from: float | None = None
    valid_until: float | None = None


class CreateEntityRelationshipRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_entity_id: int = Field(gt=0, strict=True)
    target_entity_id: int = Field(gt=0, strict=True)
    relationship_type: str = Field(min_length=1, max_length=32)
    metadata: dict[str, Any] = Field(default_factory=dict)
    valid_from: float | None = None
    valid_until: float | None = None


class MergeEntitiesRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_entity_id: int = Field(gt=0, strict=True)
    target_entity_id: int = Field(gt=0, strict=True)


class KnowledgeGraphTraversalResponse(BaseModel):
    start_entity_id: int
    max_depth: int
    as_of: float
    entities: list[dict[str, Any]]
    relationships: list[dict[str, Any]]
    memory_links: list[dict[str, Any]]
