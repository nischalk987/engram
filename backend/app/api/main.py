"""FastAPI application exposing ENGRAM's persistent MemorySystem."""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Query, Request, status
from fastapi.responses import JSONResponse

from app.core import MemorySystem, MemorySystemError

from .schemas import (
    ForgetMemoryResponse,
    HealthResponse,
    MemoryListItem,
    MemoryListResponse,
    MemoryResponse,
    RetrieveMemoryRequest,
    RetrieveMemoryResponse,
    StoreMemoryRequest,
    UpdateMemoryRequest,
)


def _default_database_path() -> Path:
    return Path(os.getenv("ENGRAM_DATABASE_PATH", "data/engram.sqlite3")).expanduser()


def create_app(*, database_path: str | Path | None = None, vector_size: int | None = None) -> FastAPI:
    """Create an API app; tests may inject an isolated SQLite database."""
    resolved_path = Path(database_path).expanduser() if database_path is not None else _default_database_path()
    configured_size = vector_size if vector_size is not None else int(os.getenv("ENGRAM_VECTOR_SIZE", "256"))
    if isinstance(configured_size, bool) or not isinstance(configured_size, int) or configured_size <= 0:
        raise ValueError("vector_size must be a positive integer")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        resolved_path.parent.mkdir(parents=True, exist_ok=True)
        memory = MemorySystem(vector_size=configured_size, database_path=resolved_path)
        app.state.memory_system = memory
        try:
            yield
        finally:
            memory.close()

    app = FastAPI(
        title="ENGRAM API",
        description="HTTP interface for ENGRAM's persistent associative memory system.",
        version="0.1.0",
        lifespan=lifespan,
    )

    def get_memory_system(request: Request) -> MemorySystem:
        memory = getattr(request.app.state, "memory_system", None)
        if memory is None:
            raise HTTPException(status_code=503, detail="memory system is not initialized")
        return memory

    @app.exception_handler(MemorySystemError)
    async def memory_system_error_handler(request: Request, exc: MemorySystemError):
        message = str(exc)
        code = status.HTTP_404_NOT_FOUND if message.startswith("unknown memory_id:") else status.HTTP_400_BAD_REQUEST
        return JSONResponse(status_code=code, content={"detail": message})

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health(memory: MemorySystem = Depends(get_memory_system)) -> HealthResponse:
        return HealthResponse(
            status="ok",
            memory_count=memory.memory_count,
            vector_size=memory.vector_size,
            storage="sqlite",
        )

    @app.post("/memories", response_model=MemoryResponse, status_code=201, tags=["memories"])
    def store_memory(
        payload: StoreMemoryRequest,
        memory: MemorySystem = Depends(get_memory_system),
    ) -> MemoryResponse:
        stored = memory.store(payload.text)
        return MemoryResponse(memory_id=stored.memory_id, text=stored.text, pattern=list(stored.pattern))

    @app.get("/memories", response_model=MemoryListResponse, tags=["memories"])
    def list_memories(
        limit: int = Query(default=20, ge=1, le=100),
        offset: int = Query(default=0, ge=0),
        memory: MemorySystem = Depends(get_memory_system),
    ) -> MemoryListResponse:
        records = memory.list_memories()
        page = records[offset : offset + limit]
        return MemoryListResponse(
            items=[MemoryListItem(memory_id=item.memory_id, text=item.text) for item in page],
            total=len(records),
            limit=limit,
            offset=offset,
        )

    @app.get("/memories/search", response_model=MemoryListResponse, tags=["memories"])
    def search_memories(
        q: str = Query(min_length=1, max_length=1000),
        limit: int = Query(default=20, ge=1, le=100),
        offset: int = Query(default=0, ge=0),
        memory: MemorySystem = Depends(get_memory_system),
    ) -> MemoryListResponse:
        """Find a case-insensitive substring in stored text, then paginate matches."""
        if not q.strip():
            raise HTTPException(status_code=422, detail="q must not be empty or whitespace-only")
        records = memory.search_memories(q)
        page = records[offset : offset + limit]
        return MemoryListResponse(
            items=[MemoryListItem(memory_id=item.memory_id, text=item.text) for item in page],
            total=len(records),
            limit=limit,
            offset=offset,
        )

    @app.put("/memories/{memory_id}", response_model=MemoryResponse, tags=["memories"])
    def update_memory(
        memory_id: int,
        payload: UpdateMemoryRequest,
        memory: MemorySystem = Depends(get_memory_system),
    ) -> MemoryResponse:
        updated = memory.update(memory_id, payload.text)
        return MemoryResponse(
            memory_id=updated.memory_id,
            text=updated.text,
            pattern=list(updated.pattern),
        )

    @app.post("/memories/retrieve", response_model=RetrieveMemoryResponse, tags=["memories"])
    def retrieve_memory(
        payload: RetrieveMemoryRequest,
        memory: MemorySystem = Depends(get_memory_system),
    ) -> RetrieveMemoryResponse:
        result = memory.retrieve_text(payload.text, max_iterations=payload.max_iterations)
        return RetrieveMemoryResponse(
            pattern=list(result.retrieval.pattern),
            matching_memory_ids=list(result.matching_memory_ids),
            iterations=result.retrieval.iterations,
            converged=result.retrieval.converged,
        )

    @app.delete("/memories/{memory_id}", response_model=ForgetMemoryResponse, tags=["memories"])
    def forget_memory(
        memory_id: int,
        memory: MemorySystem = Depends(get_memory_system),
    ) -> ForgetMemoryResponse:
        memory.forget(memory_id)
        return ForgetMemoryResponse(memory_id=memory_id, forgotten=True)

    return app


app = create_app()
