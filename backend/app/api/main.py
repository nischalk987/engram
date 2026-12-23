"""FastAPI application exposing ENGRAM's persistent MemorySystem."""
from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Query, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from app.observability import OperationalMetrics, configure_logging, request_id_or_new

from app.core import (EmbeddingProvider, EmbeddingProviderError, MemorySystem, MemorySystemError,
                      create_embedding_provider)
from app.core.contradictions import ContradictionComparator
from app.core.knowledge_graph import KnowledgeGraphError
from app.core.consolidation_jobs import (
    ConsolidationAuditSink, ConsolidationBuilder, ConsolidationJobConfig,
    ConsolidationJobWorker, SimilarityProvider,
)

from .schemas import (
    ConsolidateMemoriesRequest, ConsolidationResponse,
    ForgetMemoryResponse, HealthResponse, MemoryListItem, MemoryListResponse,
    MemoryResponse, RetrieveMemoryRequest, RetrieveMemoryResponse,
    StoreMemoryRequest, UpdateMemoryRequest, CreateRelationshipRequest,
    SupersedeMemoryRequest, TemporalResolveRequest, TemporalResolveResponse, TemporalVersionItem,
    MemoryRelationshipResponse, MemoryRelationshipListResponse, DeleteRelationshipResponse,
    MemoryTraversalResponse, HybridRetrieveMemoryRequest, HybridRetrieveMemoryResponse,
    AddEvidenceRequest, SetConfidenceRequest, MemoryConfidenceResponse,
    DetectContradictionsResponse, ContradictionListResponse, UpdateContradictionStatusRequest,
    CreateConsolidationReviewRequest, DecideConsolidationReviewRequest,
    ConsolidationReviewListResponse, ConsolidationDryRunRequest, ConsolidationControlRequest,
    CreateEntityRequest, EntityResponse, LinkMemoryEntityRequest,
    CreateEntityRelationshipRequest, MergeEntitiesRequest, KnowledgeGraphTraversalResponse,
)


def _default_database_path() -> Path:
    return Path(os.getenv("ENGRAM_DATABASE_PATH", "data/engram.sqlite3")).expanduser()


def create_app(
    *,
    database_path: str | Path | None = None,
    vector_size: int | None = None,
    embedding_provider: EmbeddingProvider | None = None,
    api_key: str | None = None,
    protect_health: bool | None = None,
    contradiction_comparator: ContradictionComparator | None = None,
    contradiction_threshold: float = 0.7,
    max_request_bytes: int | None = None,
    consolidation_similarity_provider: SimilarityProvider | None = None,
    consolidation_builder: ConsolidationBuilder | None = None,
    consolidation_job_config: ConsolidationJobConfig | None = None,
    consolidation_audit_sink: ConsolidationAuditSink | None = None,
) -> FastAPI:
    configured_api_key = api_key if api_key is not None else os.getenv("ENGRAM_API_KEY")
    if configured_api_key is not None and not configured_api_key.strip():
        raise ValueError("ENGRAM_API_KEY must not be empty when configured")
    health_requires_auth = (
        protect_health if protect_health is not None
        else os.getenv("ENGRAM_HEALTH_PUBLIC", "true").strip().lower() not in {"1", "true", "yes", "on"}
    )
    resolved_path = Path(database_path).expanduser() if database_path is not None else _default_database_path()
    if max_request_bytes is None:
        try:
            max_request_bytes = int(os.getenv("ENGRAM_MAX_REQUEST_BYTES", str(1024 * 1024)))
        except ValueError as exc:
            raise ValueError("ENGRAM_MAX_REQUEST_BYTES must be a positive integer") from exc
    if isinstance(max_request_bytes, bool) or not isinstance(max_request_bytes, int) or max_request_bytes <= 0:
        raise ValueError("ENGRAM_MAX_REQUEST_BYTES must be a positive integer")
    try:
        if embedding_provider is None:
            provider_name = os.getenv("ENGRAM_EMBEDDING_PROVIDER", "hash")
            if provider_name.strip().lower() in {"hash", "deterministic"}:
                configured_size = vector_size if vector_size is not None else int(
                    os.getenv("ENGRAM_VECTOR_SIZE", "256")
                )
                embedding_provider = create_embedding_provider(
                    provider_name, dimension=configured_size
                )
            else:
                embedding_provider = create_embedding_provider(
                    provider_name,
                    model_name=os.getenv(
                        "ENGRAM_EMBEDDING_MODEL",
                        "sentence-transformers/all-MiniLM-L6-v2",
                    ),
                )
                configured_size = embedding_provider.dimension
                configured_override = vector_size
                env_size = os.getenv("ENGRAM_VECTOR_SIZE")
                if configured_override is None and env_size is not None:
                    configured_override = int(env_size)
                if configured_override is not None and configured_override != configured_size:
                    raise ValueError(
                        f"ENGRAM_VECTOR_SIZE {configured_override} does not match "
                        f"embedding provider dimension {configured_size}"
                    )
        else:
            configured_size = embedding_provider.dimension
            if vector_size is not None and vector_size != configured_size:
                raise ValueError(
                    f"vector_size {vector_size} does not match embedding provider dimension "
                    f"{configured_size}"
                )
    except (EmbeddingProviderError, TypeError, ValueError) as exc:
        raise ValueError(str(exc)) from exc
    if isinstance(configured_size, bool) or not isinstance(configured_size, int) or configured_size <= 0:
        raise ValueError("vector_size must be a positive integer")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        resolved_path.parent.mkdir(parents=True, exist_ok=True)
        memory = MemorySystem(vector_size=configured_size, database_path=resolved_path,
                              embedding_provider=embedding_provider,
                              contradiction_comparator=contradiction_comparator,
                              contradiction_threshold=contradiction_threshold)
        app.state.memory_system = memory
        worker = None
        if consolidation_similarity_provider is not None:
            worker = ConsolidationJobWorker(
                memory, consolidation_similarity_provider,
                config=consolidation_job_config, builder=consolidation_builder,
                audit_sink=consolidation_audit_sink,
            )
            memory._consolidation_worker = worker
        app.state.consolidation_worker = worker
        try:
            yield
        finally:
            if worker is not None:
                worker.shutdown()
            memory.close()

    app = FastAPI(
        title="ENGRAM API",
        description="HTTP interface for ENGRAM's persistent memory system with pluggable embedding providers.",
        version="0.1.0",
        lifespan=lifespan,
    )
    # Allow the local Vite development frontend to call this API from its own origin.
    metrics_enabled = os.getenv("ENGRAM_METRICS_ENABLED", "true").strip().lower() not in {"0", "false", "no", "off"}
    app.state.metrics = OperationalMetrics(enabled=metrics_enabled)
    logger = configure_logging()

    @app.middleware("http")
    async def enforce_request_size(request: Request, call_next):
        content_length = request.headers.get("content-length")
        if content_length is not None:
            try:
                declared_length = int(content_length)
            except ValueError:
                return JSONResponse(status_code=400, content={"detail": "Invalid Content-Length header"})
            if declared_length < 0 or declared_length > max_request_bytes:
                return JSONResponse(status_code=413, content={"detail": "Request body too large"})

        return await call_next(request)

    @app.middleware("http")
    async def observe_request(request: Request, call_next):
        request_id = request_id_or_new(request.headers.get("X-Request-ID"))
        request.state.request_id = request_id
        started = time.perf_counter()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
            response.headers["X-Request-ID"] = request_id
            return response
        except Exception as exc:
            logger.error("http_request_failed", extra={"event_data": {
                "request_id": request_id, "method": request.method,
                "path": request.url.path, "status_code": 500,
                "error_type": type(exc).__name__,
            }})
            raise
        finally:
            duration_ms = (time.perf_counter() - started) * 1000
            path = request.url.path
            if path.startswith("/memories/retrieve") or path == "/memories/search" or (path == "/memories" and request.method == "GET"):
                operation = "retrieval"
            elif path.startswith("/memories") and request.method in {"POST", "PUT", "DELETE"}:
                operation = "storage"
            else:
                operation = "other"
            request.app.state.metrics.record(status_code=status_code, duration_ms=duration_ms, operation=operation)
            logger.info("http_request", extra={"event_data": {
                "request_id": request_id, "method": request.method,
                "path": path, "status_code": status_code,
                "duration_ms": round(duration_ms, 3),
            }})

    configured_origins = os.getenv(
        "ENGRAM_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
    )
    cors_origins = [origin.strip() for origin in configured_origins.split(",") if origin.strip()]
    if "*" in cors_origins:
        raise ValueError(
            "ENGRAM_CORS_ORIGINS must contain explicit origins; wildcard origins are not allowed"
        )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def get_memory_system(request: Request) -> MemorySystem:
        memory = getattr(request.app.state, "memory_system", None)
        if memory is None:
            raise HTTPException(status_code=503, detail="memory system is not initialized")
        return memory

    bearer_scheme = HTTPBearer(auto_error=False)

    def validate_api_key(
        credentials: HTTPAuthorizationCredentials | None,
    ) -> None:
        if configured_api_key is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="API authentication is not configured",
            )

        import hmac

        if (
            credentials is None
            or credentials.scheme.lower() != "bearer"
            or not hmac.compare_digest(credentials.credentials, configured_api_key)
        ):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing API credentials",
                headers={"WWW-Authenticate": "Bearer"},
            )

    def require_api_key(
        credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    ) -> None:
        validate_api_key(credentials)

    def require_health_access(
        credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    ) -> None:
        if health_requires_auth:
            validate_api_key(credentials)

    memory_auth = [Depends(require_api_key)]

    @app.exception_handler(MemorySystemError)
    async def memory_system_error_handler(request: Request, exc: MemorySystemError):
        message = str(exc)
        if request.url.path == "/memories/relationships" and message.startswith("unknown memory_id:"):
            code = status.HTTP_400_BAD_REQUEST
        else:
            code = status.HTTP_404_NOT_FOUND if message.startswith(
                ("unknown memory_id:", "unknown relationship_id:")
            ) else status.HTTP_400_BAD_REQUEST
        return JSONResponse(status_code=code, content={"detail": message})

    @app.exception_handler(RequestValidationError)
    async def request_validation_error_handler(request: Request, exc: RequestValidationError):
        def json_safe(value):
            """Convert Pydantic error details into values accepted by JSONResponse."""
            import math

            if value is None or isinstance(value, (str, int, bool)):
                return value
            if isinstance(value, float):
                return value if math.isfinite(value) else repr(value)
            if isinstance(value, BaseException):
                return str(value)
            if isinstance(value, dict):
                return {str(key): json_safe(item) for key, item in value.items()}
            if isinstance(value, (list, tuple, set)):
                return [json_safe(item) for item in value]
            return repr(value)

        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={"detail": json_safe(exc.errors())},
        )

    def list_response(records, limit: int, offset: int) -> MemoryListResponse:
        page = records[offset:offset + limit]
        return MemoryListResponse(
            items=[MemoryListItem(
                memory_id=item.memory_id, text=item.text, metadata=item.metadata or {},
                tags=list(item.tags), expires_at=item.expires_at,
                created_at=item.created_at, last_accessed_at=item.last_accessed_at,
                access_count=item.access_count, importance=item.importance
            ) for item in page],
            total=len(records), limit=limit, offset=offset,
        )

    @app.get("/health", response_model=HealthResponse, tags=["system"], dependencies=[Depends(require_health_access)])
    def health(memory: MemorySystem = Depends(get_memory_system)) -> HealthResponse:
        storage_ready = False
        try:
            if memory._store is not None:
                memory._store._connection.execute("SELECT 1").fetchone()
                storage_ready = True
        except Exception:
            storage_ready = False
        provider_ready = (
            memory._embedding_provider is not None
            and isinstance(getattr(memory._embedding_provider, "dimension", None), int)
            and memory._embedding_provider.dimension == memory.vector_size
        )
        components = {
            "storage": "ready" if storage_ready else "degraded",
            "embedding_provider": "ready" if provider_ready else "degraded",
        }
        ready = all(value == "ready" for value in components.values())
        return HealthResponse(
            status="ready" if ready else "degraded",
            memory_count=memory.memory_count,
            vector_size=memory.vector_size,
            storage="sqlite",
            components=components,
        )

    @app.get("/metrics", tags=["system"], dependencies=memory_auth)
    def metrics(request: Request) -> dict:
        """Return process-local operational counters; never includes memory data."""
        return request.app.state.metrics.snapshot()

    @app.post("/memories", response_model=MemoryResponse, status_code=201, tags=["memories"], dependencies=memory_auth)
    def store_memory(payload: StoreMemoryRequest, memory: MemorySystem = Depends(get_memory_system)) -> MemoryResponse:
        stored = memory.store(
            payload.text, metadata=payload.metadata, tags=payload.tags,
            ttl_seconds=payload.ttl_seconds, expires_at=payload.expires_at,
            importance=payload.importance, user_confidence=payload.user_confidence,
            system_confidence=payload.system_confidence, valid_from=payload.valid_from,
            valid_until=payload.valid_until, recorded_at=payload.recorded_at,
        )
        return MemoryResponse(memory_id=stored.memory_id, text=stored.text,
                              pattern=list(stored.pattern), metadata=stored.metadata or {},
                              tags=list(stored.tags), expires_at=stored.expires_at,
                              created_at=stored.created_at, last_accessed_at=stored.last_accessed_at,
                              access_count=stored.access_count, importance=stored.importance)

    def temporal_version_item(memory: MemorySystem, item) -> TemporalVersionItem:
        payload = memory._temporal_payload(item.memory_id)
        return TemporalVersionItem(
            memory_id=item.memory_id, text=item.text, metadata=item.metadata or {},
            created_at=item.created_at,
            valid_from=float(payload.get("valid_from", item.created_at)),
            valid_until=payload.get("valid_until"),
            recorded_at=payload.get("recorded_at"),
            previous_version_id=payload.get("previous_version_id"),
            reason=payload.get("reason"),
        )

    @app.post("/memories/consolidate", response_model=ConsolidationResponse,
              status_code=201, tags=["consolidation"], dependencies=memory_auth)
    def consolidate_memories(
        payload: ConsolidateMemoriesRequest,
        memory: MemorySystem = Depends(get_memory_system),
    ) -> ConsolidationResponse:
        try:
            result, replayed = memory.consolidate_memories(
                payload.source_memory_ids, payload.text, metadata=payload.metadata,
                tags=payload.tags, importance=payload.importance,
                source_lifecycle=payload.source_lifecycle,
                idempotency_key=payload.idempotency_key,
                required_facts=payload.required_facts,
                required_attributes=payload.required_attributes,
            )
        except MemorySystemError as exc:
            message = str(exc)
            if message.startswith("consolidation conflict:"):
                raise HTTPException(status_code=409, detail=message) from exc
            if message.startswith("unknown source memory IDs:"):
                raise HTTPException(status_code=404, detail=message) from exc
            if message.startswith("inactive source memory IDs:"):
                raise HTTPException(status_code=409, detail=message) from exc
            raise HTTPException(status_code=400, detail=message) from exc
        provenance = (result.metadata or {}).get("_engram_consolidation", {})
        return ConsolidationResponse(
            memory=MemoryResponse(
                memory_id=result.memory_id, text=result.text, pattern=list(result.pattern),
                metadata=result.metadata or {}, tags=list(result.tags),
                expires_at=result.expires_at, created_at=result.created_at,
                last_accessed_at=result.last_accessed_at, access_count=result.access_count,
                importance=result.importance,
            ),
            source_memory_ids=list(provenance.get("source_memory_ids", [])),
            consolidated_at=float(provenance.get("created_at", result.created_at)),
            replayed=replayed,
        )

    @app.post("/memories/{memory_id}/supersede", response_model=MemoryResponse,
              status_code=201, tags=["memories"], dependencies=memory_auth)
    def supersede_memory(
        memory_id: int, payload: SupersedeMemoryRequest,
        memory: MemorySystem = Depends(get_memory_system),
    ) -> MemoryResponse:
        updated = memory.supersede(
            memory_id, payload.text, valid_from=payload.valid_from,
            valid_until=payload.valid_until, recorded_at=payload.recorded_at,
            reason=payload.reason, metadata=payload.metadata, tags=payload.tags,
            importance=payload.importance,
        )
        return MemoryResponse(
            memory_id=updated.memory_id, text=updated.text, pattern=list(updated.pattern),
            metadata=updated.metadata or {}, tags=list(updated.tags),
            expires_at=updated.expires_at, created_at=updated.created_at,
            last_accessed_at=updated.last_accessed_at, access_count=updated.access_count,
            importance=updated.importance,
        )

    @app.post("/memories/{memory_id}/resolve", response_model=TemporalResolveResponse,
              tags=["memories"], dependencies=memory_auth)
    def resolve_memory_version(
        memory_id: int, payload: TemporalResolveRequest,
        memory: MemorySystem = Depends(get_memory_system),
    ) -> TemporalResolveResponse:
        result = memory.resolve_temporal_fact(memory_id, as_of=payload.as_of)
        selected = None if result.selected is None else temporal_version_item(memory, result.selected)
        candidates = [temporal_version_item(memory, item) for item in result.candidates]
        return TemporalResolveResponse(
            status=result.status, as_of=result.as_of, selected=selected, candidates=candidates
        )

    @app.get("/memories/{memory_id}/versions", tags=["memories"], dependencies=memory_auth)
    def get_memory_versions(
        memory_id: int, memory: MemorySystem = Depends(get_memory_system),
    ) -> dict:
        versions = memory.get_temporal_history(memory_id)
        return {"items": [temporal_version_item(memory, item) for item in versions], "total": len(versions)}

    @app.post("/memories/{memory_id}/contradictions/detect",
              response_model=DetectContradictionsResponse, tags=["contradictions"], dependencies=memory_auth)
    def detect_memory_contradictions(
        memory_id: int, memory: MemorySystem = Depends(get_memory_system)
    ) -> DetectContradictionsResponse:
        items = memory.detect_contradictions(memory_id)
        return DetectContradictionsResponse(items=list(items), total=len(items))

    @app.get("/memories/contradictions", response_model=ContradictionListResponse,
             tags=["contradictions"], dependencies=memory_auth)
    def list_memory_contradictions(
        status_filter: str | None = Query(default=None, alias="status",
            pattern="^(unresolved|confirmed|resolved|dismissed)$"),
        memory: MemorySystem = Depends(get_memory_system),
    ) -> ContradictionListResponse:
        items = memory.list_contradictions(status=status_filter)
        return ContradictionListResponse(items=list(items), total=len(items))

    @app.patch("/memories/contradictions/{conflict_id}",
               response_model=dict, tags=["contradictions"], dependencies=memory_auth)
    def update_memory_contradiction(
        conflict_id: str, payload: UpdateContradictionStatusRequest,
        memory: MemorySystem = Depends(get_memory_system),
    ) -> dict:
        return memory.update_contradiction_status(conflict_id, payload.status)



    def get_consolidation_worker(request: Request):
        worker = getattr(request.app.state, "consolidation_worker", None)
        if worker is None:
            raise HTTPException(status_code=503, detail="consolidation worker is not configured")
        return worker

    @app.get("/consolidation/operations/metrics", tags=["consolidation operations"], dependencies=memory_auth)
    def consolidation_operation_metrics(request: Request) -> dict:
        worker = getattr(request.app.state, "consolidation_worker", None)
        if worker is None:
            return {"schema_version": "1.0", "configured": False}
        return {"configured": True, **worker.metrics()}

    @app.get("/consolidation/operations/audit", tags=["consolidation operations"], dependencies=memory_auth)
    def consolidation_operation_audit(request: Request, limit: int = Query(default=100, ge=1, le=1000)) -> dict:
        worker = getattr(request.app.state, "consolidation_worker", None)
        if worker is None:
            return {"schema_version": "1.0", "items": [], "total": 0}
        events = list(worker.audit_events)[-limit:]
        return {"schema_version": "1.0", "items": events, "total": len(events)}


    @app.post("/consolidation/operations/run", tags=["consolidation operations"], dependencies=memory_auth)
    def run_consolidation_worker(request: Request) -> dict:
        worker = get_consolidation_worker(request)
        try:
            return worker.run_once().to_dict()
        except Exception as exc:
            if type(exc).__name__ == "ConsolidationJobAlreadyRunning":
                raise HTTPException(status_code=409, detail="a consolidation run is already active") from exc
            if type(exc).__name__ == "ConsolidationJobError":
                raise HTTPException(status_code=409, detail="consolidation worker is paused or misconfigured") from exc
            raise HTTPException(status_code=500, detail="consolidation run failed") from exc

    @app.post("/consolidation/operations/pause", tags=["consolidation operations"], dependencies=memory_auth)
    def pause_consolidation_worker(payload: ConsolidationControlRequest, request: Request) -> dict:
        return get_consolidation_worker(request).pause(reason=payload.reason)

    @app.post("/consolidation/operations/resume", tags=["consolidation operations"], dependencies=memory_auth)
    def resume_consolidation_worker(payload: ConsolidationControlRequest, request: Request) -> dict:
        return get_consolidation_worker(request).resume(reason=payload.reason)

    @app.put("/consolidation/operations/dry-run", tags=["consolidation operations"], dependencies=memory_auth)
    def set_consolidation_dry_run(payload: ConsolidationDryRunRequest, request: Request) -> dict:
        worker = get_consolidation_worker(request)
        try:
            return worker.set_dry_run(payload.dry_run)
        except Exception as exc:
            if type(exc).__name__ == "ConsolidationJobAlreadyRunning":
                raise HTTPException(status_code=409, detail="cannot change dry-run while a run is active") from exc
            raise HTTPException(status_code=400, detail="invalid consolidation control request") from exc

    @app.post("/memories/consolidation-reviews", response_model=dict, status_code=201,
              tags=["consolidation review"], dependencies=memory_auth)
    def create_consolidation_review(
        payload: CreateConsolidationReviewRequest,
        memory: MemorySystem = Depends(get_memory_system),
    ) -> dict:
        try:
            review = memory.create_consolidation_review(
                payload.source_memory_ids, payload.proposed_text,
                metadata=payload.metadata, tags=payload.tags,
                importance=payload.importance, source_lifecycle=payload.source_lifecycle,
                reasons=payload.reasons, idempotency_key=payload.idempotency_key,
            )
            worker = getattr(memory, "_consolidation_worker", None)
            if worker is not None:
                worker.audit_event("proposal_created", review_id=review["review_id"],
                                   source_memory_ids=review["source_memory_ids"])
            return review
        except MemorySystemError as exc:
            message = str(exc)
            code = status.HTTP_404_NOT_FOUND if message.startswith("unknown source memory ID:") else (
                status.HTTP_409_CONFLICT if message.startswith(("inactive source memory ID:", "idempotency_key")) else status.HTTP_400_BAD_REQUEST
            )
            raise HTTPException(status_code=code, detail=message) from exc

    @app.get("/memories/consolidation-reviews", response_model=ConsolidationReviewListResponse,
             tags=["consolidation review"], dependencies=memory_auth)
    def list_consolidation_reviews(
        status_filter: str | None = Query(default=None, alias="status",
            pattern="^(pending|approved|rejected)$"),
        memory: MemorySystem = Depends(get_memory_system),
    ) -> ConsolidationReviewListResponse:
        items = memory.list_consolidation_reviews(status=status_filter)
        return ConsolidationReviewListResponse(items=list(items), total=len(items))

    @app.get("/memories/consolidation-reviews/{review_id}", response_model=dict,
             tags=["consolidation review"], dependencies=memory_auth)
    def get_consolidation_review(
        review_id: str, memory: MemorySystem = Depends(get_memory_system),
    ) -> dict:
        try:
            return memory.get_consolidation_review(review_id)
        except MemorySystemError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/memories/consolidation-reviews/{review_id}/decision", response_model=dict,
              tags=["consolidation review"], dependencies=memory_auth)
    def decide_consolidation_review(
        review_id: str, payload: DecideConsolidationReviewRequest,
        memory: MemorySystem = Depends(get_memory_system),
    ) -> dict:
        try:
            result = memory.decide_consolidation_review(
                review_id, payload.decision, reviewer=payload.reviewer,
                expected_fingerprint=payload.expected_fingerprint,
                proposed_text=payload.proposed_text, source_lifecycle=payload.source_lifecycle,
                confirm_conflicts=payload.confirm_conflicts,
                confirm_destructive=payload.confirm_destructive,
            )
            worker = getattr(memory, "_consolidation_worker", None)
            if worker is not None and result.get("decision") in {"approve", "reject"}:
                worker.audit_event("proposal_approved" if result["decision"] == "approve" else "proposal_rejected",
                                   review_id=review_id,
                                   source_memory_ids=result.get("source_memory_ids", []))
            return result
        except MemorySystemError as exc:
            message = str(exc)
            if message.startswith("unknown consolidation review:"):
                code = status.HTTP_404_NOT_FOUND
            elif message.startswith(("stale consolidation proposal:", "consolidation review has already", "consolidation conflict:", "inactive source memory IDs:")):
                code = status.HTTP_409_CONFLICT
            else:
                code = status.HTTP_400_BAD_REQUEST
            raise HTTPException(status_code=code, detail=message) from exc

    @app.get("/memories", response_model=MemoryListResponse, tags=["memories"], dependencies=memory_auth)
    def list_memories(
        limit: int = Query(default=20, ge=1, le=100),
        offset: int = Query(default=0, ge=0),
        tag: str | None = Query(default=None, min_length=1, max_length=100),
        sort_by: str | None = Query(default=None, pattern="^importance$"),
        order: str = Query(default="desc", pattern="^(asc|desc)$"),
        memory: MemorySystem = Depends(get_memory_system),
    ) -> MemoryListResponse:
        return list_response(memory.list_memories(tag=tag, sort_by=sort_by, order=order), limit, offset)

    @app.get("/memories/search", response_model=MemoryListResponse, tags=["memories"], dependencies=memory_auth)
    def search_memories(
        q: str = Query(min_length=1, max_length=1000),
        limit: int = Query(default=20, ge=1, le=100),
        offset: int = Query(default=0, ge=0),
        tag: str | None = Query(default=None, min_length=1, max_length=100),
        memory: MemorySystem = Depends(get_memory_system),
    ) -> MemoryListResponse:
        if not q.strip():
            raise HTTPException(status_code=422, detail="q must not be empty or whitespace-only")
        return list_response(memory.search_memories(q, tag=tag), limit, offset)

    @app.put("/memories/{memory_id}", response_model=MemoryResponse, tags=["memories"], dependencies=memory_auth)
    def update_memory(memory_id: int, payload: UpdateMemoryRequest,
                      memory: MemorySystem = Depends(get_memory_system)) -> MemoryResponse:
        updated = memory.update(memory_id, payload.text, metadata=payload.metadata, tags=payload.tags, expires_at=payload.expires_at, preserve_expiration='expires_at' not in payload.model_fields_set, importance=payload.importance)
        return MemoryResponse(memory_id=updated.memory_id, text=updated.text,
                              pattern=list(updated.pattern), metadata=updated.metadata or {},
                              tags=list(updated.tags), expires_at=updated.expires_at,
                              created_at=updated.created_at, last_accessed_at=updated.last_accessed_at,
                              access_count=updated.access_count, importance=updated.importance)


    @app.get("/memories/{memory_id}/confidence", response_model=MemoryConfidenceResponse,
             tags=["confidence"], dependencies=memory_auth)
    def get_memory_confidence(memory_id: int,
                              memory: MemorySystem = Depends(get_memory_system)) -> MemoryConfidenceResponse:
        return MemoryConfidenceResponse(**memory.get_confidence(memory_id).__dict__)

    @app.post("/memories/{memory_id}/evidence", response_model=MemoryConfidenceResponse,
              tags=["confidence"], dependencies=memory_auth)
    def add_memory_evidence(memory_id: int, payload: AddEvidenceRequest,
                            memory: MemorySystem = Depends(get_memory_system)) -> MemoryConfidenceResponse:
        result = memory.add_evidence(
            memory_id, kind=payload.kind, source_memory_id=payload.source_memory_id,
            source_type=payload.source_type, provenance=payload.provenance,
            strength=payload.strength,
        )
        return MemoryConfidenceResponse(**result.__dict__)

    @app.put("/memories/{memory_id}/confidence", response_model=MemoryConfidenceResponse,
             tags=["confidence"], dependencies=memory_auth)
    def set_memory_confidence(memory_id: int, payload: SetConfidenceRequest,
                              memory: MemorySystem = Depends(get_memory_system)) -> MemoryConfidenceResponse:
        result = memory.set_user_confidence(memory_id, payload.user_confidence)
        return MemoryConfidenceResponse(**result.__dict__)

    @app.post("/memories/retrieve", response_model=RetrieveMemoryResponse, tags=["memories"], dependencies=memory_auth)
    def retrieve_memory(payload: RetrieveMemoryRequest,
                        memory: MemorySystem = Depends(get_memory_system)) -> RetrieveMemoryResponse:
        result = memory.retrieve_text(payload.text, max_iterations=payload.max_iterations)
        return RetrieveMemoryResponse(pattern=list(result.retrieval.pattern),
                                       matching_memory_ids=list(result.matching_memory_ids),
                                       iterations=result.retrieval.iterations,
                                       converged=result.retrieval.converged)

    @app.post("/memories/retrieve/hybrid", response_model=HybridRetrieveMemoryResponse,
              tags=["memories"], dependencies=memory_auth)
    def hybrid_retrieve_memory(
        payload: HybridRetrieveMemoryRequest,
        memory: MemorySystem = Depends(get_memory_system),
    ) -> HybridRetrieveMemoryResponse:
        results = memory.hybrid_retrieve_text(
            payload.text,
            top_k=payload.top_k,
            semantic_weight=payload.semantic_weight,
            associative_weight=payload.associative_weight,
            importance_weight=payload.importance_weight,
            recency_weight=payload.recency_weight,
            frequency_weight=payload.frequency_weight,
            max_iterations=payload.max_iterations,
            explain=payload.explain,
            tag=payload.tag,
            min_importance=payload.min_importance,
            lifecycle_states=payload.lifecycle_states,
            created_after=payload.created_after,
            created_before=payload.created_before,
            memory_type=payload.memory_type,
            metadata_filters=payload.metadata_filters,
        )
        return HybridRetrieveMemoryResponse(
            items=[
                {
                    "memory_id": item.memory.memory_id,
                    "text": item.memory.text,
                    "semantic_score": item.semantic_score,
                    "associative_score": item.associative_score,
                    "combined_score": item.combined_score,
                    "explanation": item.explanation,
                }
                for item in results
            ],
            total=len(results),
            top_k=payload.top_k,
            semantic_weight=payload.semantic_weight,
            associative_weight=payload.associative_weight,
            importance_weight=payload.importance_weight,
            recency_weight=payload.recency_weight,
            frequency_weight=payload.frequency_weight,
            filters={
                "lifecycle_states": payload.lifecycle_states,
                "created_after": payload.created_after,
                "created_before": payload.created_before,
                "memory_type": payload.memory_type,
                "metadata_filters": payload.metadata_filters,
                "tag": payload.tag,
                "min_importance": payload.min_importance,
            },
        )

    @app.post("/memories/relationships", response_model=MemoryRelationshipResponse,
              status_code=201, tags=["relationships"], dependencies=memory_auth)
    def create_relationship(payload: CreateRelationshipRequest,
                            memory: MemorySystem = Depends(get_memory_system)) -> MemoryRelationshipResponse:
        edge = memory.create_relationship(payload.source_memory_id, payload.target_memory_id,
                                          payload.relationship_type)
        return MemoryRelationshipResponse(**edge.__dict__)

    @app.get("/memories/relationships", response_model=MemoryRelationshipListResponse,
             tags=["relationships"], dependencies=memory_auth)
    def list_relationships(
        memory_id: int | None = Query(default=None, gt=0),
        memory: MemorySystem = Depends(get_memory_system),
    ) -> MemoryRelationshipListResponse:
        edges = memory.list_relationships(memory_id)
        return MemoryRelationshipListResponse(
            items=[MemoryRelationshipResponse(**edge.__dict__) for edge in edges],
            total=len(edges),
        )


    @app.get("/memories/{memory_id}/relationships/traverse",
             response_model=MemoryTraversalResponse, tags=["relationships"], dependencies=memory_auth)
    def traverse_relationships(
        memory_id: int,
        direction: str = Query(default="outgoing", pattern="^(outgoing|incoming|both)$"),
        max_depth: int = Query(default=1, ge=1, le=10),
        limit: int = Query(default=100, ge=1, le=1000),
        relationship_type: list[str] | None = Query(default=None),
        memory: MemorySystem = Depends(get_memory_system),
    ) -> MemoryTraversalResponse:
        if relationship_type is not None:
            supported_types = {"related_to", "supports", "contradicts"}
            normalized_types = [item.strip().lower() for item in relationship_type]
            if any(item not in supported_types for item in normalized_types):
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail="relationship_type must contain only: related_to, supports, contradicts",
                )
            relationship_type = normalized_types

        results = memory.traverse_relationships(
            memory_id,
            direction=direction,
            max_depth=max_depth,
            limit=limit,
            relationship_types=relationship_type,
        )
        return MemoryTraversalResponse(
            start_memory_id=memory_id,
            direction=direction,
            max_depth=max_depth,
            items=[
                {
                    "memory_id": item.memory_id,
                    "text": item.text,
                    "metadata": item.metadata or {},
                    "tags": list(item.tags),
                    "expires_at": item.expires_at,
                    "created_at": item.created_at,
                    "last_accessed_at": item.last_accessed_at,
                    "access_count": item.access_count,
                    "importance": item.importance,
                    "depth": depth,
                }
                for item, depth in results
            ],
            total=len(results),
        )

    @app.delete("/memories/relationships/{relationship_id}",
                response_model=DeleteRelationshipResponse, tags=["relationships"], dependencies=memory_auth)
    def delete_relationship(relationship_id: int,
                            memory: MemorySystem = Depends(get_memory_system)) -> DeleteRelationshipResponse:
        memory.delete_relationship(relationship_id)
        return DeleteRelationshipResponse(relationship_id=relationship_id, deleted=True)


    @app.post("/knowledge-graph/entities", response_model=EntityResponse, status_code=201,
              tags=["knowledge graph"], dependencies=memory_auth)
    def create_graph_entity(payload: CreateEntityRequest,
                            memory: MemorySystem = Depends(get_memory_system)) -> EntityResponse:
        try:
            return EntityResponse(**memory.knowledge_graph.create_entity(
                payload.name, payload.entity_type, properties=payload.properties))
        except KnowledgeGraphError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/knowledge-graph/entities", response_model=list[EntityResponse],
             tags=["knowledge graph"], dependencies=memory_auth)
    def list_graph_entities(
        entity_type: str | None = Query(default=None),
        limit: int = Query(default=100, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
        memory: MemorySystem = Depends(get_memory_system),
    ) -> list[EntityResponse]:
        try:
            return [EntityResponse(**item) for item in memory.knowledge_graph.list_entities(
                entity_type=entity_type, limit=limit, offset=offset)]
        except KnowledgeGraphError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/knowledge-graph/memory-links", status_code=201,
              tags=["knowledge graph"], dependencies=memory_auth)
    def link_graph_memory(payload: LinkMemoryEntityRequest,
                          memory: MemorySystem = Depends(get_memory_system)) -> dict:
        try:
            return memory.knowledge_graph.link_memory(
                payload.memory_id, payload.entity_id, payload.relationship_type,
                provenance=payload.provenance, valid_from=payload.valid_from,
                valid_until=payload.valid_until)
        except KnowledgeGraphError as exc:
            code = 404 if str(exc).startswith("unknown memory_id:") or str(exc).startswith("unknown entity_id:") else 400
            raise HTTPException(status_code=code, detail=str(exc)) from exc

    @app.post("/knowledge-graph/relationships", status_code=201,
              tags=["knowledge graph"], dependencies=memory_auth)
    def create_graph_relationship(payload: CreateEntityRelationshipRequest,
                                  memory: MemorySystem = Depends(get_memory_system)) -> dict:
        try:
            return memory.knowledge_graph.create_relationship(
                payload.source_entity_id, payload.target_entity_id, payload.relationship_type,
                metadata=payload.metadata, valid_from=payload.valid_from,
                valid_until=payload.valid_until)
        except KnowledgeGraphError as exc:
            code = 404 if str(exc).startswith("unknown entity_id:") else 400
            raise HTTPException(status_code=code, detail=str(exc)) from exc

    @app.get("/knowledge-graph/entities/{entity_id}/traverse",
             response_model=KnowledgeGraphTraversalResponse,
             tags=["knowledge graph"], dependencies=memory_auth)
    def traverse_knowledge_graph(
        entity_id: int,
        max_depth: int = Query(default=2, ge=1, le=5),
        limit: int = Query(default=100, ge=1, le=500),
        include_memories: bool = Query(default=True),
        as_of: float | None = Query(default=None),
        memory: MemorySystem = Depends(get_memory_system),
    ) -> KnowledgeGraphTraversalResponse:
        try:
            return KnowledgeGraphTraversalResponse(**memory.knowledge_graph.traverse(
                entity_id, max_depth=max_depth, limit=limit,
                include_memories=include_memories, as_of=as_of))
        except KnowledgeGraphError as exc:
            code = 404 if str(exc).startswith("unknown entity_id:") else 400
            raise HTTPException(status_code=code, detail=str(exc)) from exc

    @app.post("/knowledge-graph/entities/merge", tags=["knowledge graph"],
              dependencies=memory_auth)
    def merge_graph_entities(payload: MergeEntitiesRequest,
                             memory: MemorySystem = Depends(get_memory_system)) -> dict:
        try:
            return memory.knowledge_graph.merge_entities(
                payload.source_entity_id, payload.target_entity_id)
        except KnowledgeGraphError as exc:
            code = 404 if str(exc).startswith("unknown entity_id:") else 400
            raise HTTPException(status_code=code, detail=str(exc)) from exc

    @app.get("/knowledge-graph", tags=["knowledge graph"], dependencies=memory_auth)
    def knowledge_graph_snapshot(memory: MemorySystem = Depends(get_memory_system)) -> dict:
        return memory.knowledge_graph.graph_snapshot()

    @app.delete("/memories/{memory_id}", response_model=ForgetMemoryResponse, tags=["memories"], dependencies=memory_auth)
    def forget_memory(memory_id: int, memory: MemorySystem = Depends(get_memory_system)) -> ForgetMemoryResponse:
        memory.forget(memory_id)
        return ForgetMemoryResponse(memory_id=memory_id, forgotten=True)

    return app


app = create_app()
