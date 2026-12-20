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


class MemoryListItem(BaseModel):
    memory_id: int
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    tags: list[str] = Field(default_factory=list)
    expires_at: float | None = None
    created_at: float
    last_accessed_at: float | None = None
    access_count: int = 0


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
    depth: int = Field(ge=1)


class MemoryTraversalResponse(BaseModel):
    start_memory_id: int
    direction: str = Field(pattern="^(outgoing|incoming|both)$")
    max_depth: int
    items: list[MemoryTraversalItem]
    total: int
