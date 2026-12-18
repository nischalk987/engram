"""Validated request and response models for the ENGRAM HTTP API."""
from pydantic import BaseModel, ConfigDict, Field


class StoreMemoryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=100_000)


class RetrieveMemoryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=100_000)
    max_iterations: int = Field(default=20, ge=1, le=10_000)


class MemoryResponse(BaseModel):
    memory_id: int
    text: str
    pattern: list[int]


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
