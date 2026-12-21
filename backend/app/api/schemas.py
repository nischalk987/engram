"""Validated request and response models for the ENGRAM HTTP API."""
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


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


class HybridRetrieveMemoryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=100_000)
    top_k: int = Field(default=10, ge=1, le=1000)
    semantic_weight: float = Field(default=0.5, ge=0, le=1, allow_inf_nan=False)
    associative_weight: float = Field(default=0.5, ge=0, le=1, allow_inf_nan=False)
    max_iterations: int = Field(default=20, ge=1, le=10_000)
    explain: bool = False
    tag: str | None = Field(default=None, min_length=1, max_length=100)
    min_importance: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)

    @field_validator("tag")
    @classmethod
    def normalize_tag(cls, value: str | None) -> str | None:
        return value.strip() if value is not None else None

    @field_validator("text")
    @classmethod
    def reject_whitespace_only(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text must not be empty or whitespace-only")
        return value

    @model_validator(mode="after")
    def validate_weights(self):
        if abs(self.semantic_weight + self.associative_weight - 1.0) > 1e-9:
            raise ValueError("semantic_weight and associative_weight must sum to 1")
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
