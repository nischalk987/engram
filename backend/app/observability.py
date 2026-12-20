"""Safe structured logging and in-process operational metrics for ENGRAM."""
from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from collections import Counter
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_SENSITIVE_KEYS = {
    "text", "memory", "memory_text", "content", "prompt", "metadata",
    "password", "token", "access_token", "refresh_token", "api_key", "authorization", "secret", "email",
    "phone", "address", "credential", "credentials",
}
_BEARER = re.compile(r"(?i)bearer\s+[A-Za-z0-9._~+/-]+=*")
_KEY_VALUE_SECRET = re.compile(
    r"(?i)\b(api[_-]?key|access[_-]?token|password|secret)\s*[:=]\s*[^\s,;]+"
)


def request_id_or_new(value: str | None) -> str:
    """Accept a safe caller correlation ID or generate a UUID."""
    if value and _REQUEST_ID.fullmatch(value):
        return value
    return str(uuid4())


def redact_data(value: Any, *, key: str | None = None) -> Any:
    """Recursively redact sensitive fields before they reach a log sink."""
    if key is not None and key.casefold().replace("-", "_") in _SENSITIVE_KEYS:
        return "[REDACTED]"
    if isinstance(value, dict):
        return {str(k): redact_data(v, key=str(k)) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact_data(item) for item in value]
    if isinstance(value, str):
        value = _BEARER.sub("Bearer [REDACTED]", value)
        return _KEY_VALUE_SECRET.sub(lambda match: f"{match.group(1)}=[REDACTED]", value)
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return "[UNSERIALIZABLE]"


class JsonLogFormatter(logging.Formatter):
    """Emit a stable JSON record and never serialize arbitrary LogRecord fields."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": datetime.fromtimestamp(record.created, timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "event": str(record.msg),
        }
        event_data = getattr(record, "event_data", None)
        if isinstance(event_data, dict):
            payload.update(redact_data(event_data))
        return json.dumps(payload, separators=(",", ":"), sort_keys=True)


def configure_logging() -> logging.Logger:
    """Configure the ENGRAM application logger once; no third-party loggers touched."""
    logger = logging.getLogger("engram")
    if not getattr(logger, "_engram_configured", False):
        handler = logging.StreamHandler()
        handler.setFormatter(JsonLogFormatter())
        logger.addHandler(handler)
        logger.propagate = False
        logger._engram_configured = True  # type: ignore[attr-defined]
    level_name = os.getenv("ENGRAM_LOG_LEVEL", "INFO").upper()
    logger.setLevel(getattr(logging, level_name, logging.INFO))
    return logger


class OperationalMetrics:
    """Thread-safe process-local counters and latency aggregates (no user data)."""

    def __init__(self, *, enabled: bool = True) -> None:
        self.enabled = enabled
        self._lock = threading.Lock()
        self._requests = 0
        self._errors = 0
        self._latency_total_ms = 0.0
        self._latency_max_ms = 0.0
        self._operations: Counter[str] = Counter()

    def record(self, *, status_code: int, duration_ms: float, operation: str) -> None:
        if not self.enabled:
            return
        with self._lock:
            self._requests += 1
            self._errors += int(status_code >= 400)
            self._latency_total_ms += max(0.0, duration_ms)
            self._latency_max_ms = max(self._latency_max_ms, duration_ms)
            if operation in {"retrieval", "storage"}:
                self._operations[operation] += 1

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "requests_total": self._requests,
                "errors_total": self._errors,
                "latency_ms_total": round(self._latency_total_ms, 3),
                "latency_ms_max": round(self._latency_max_ms, 3),
                "retrieval_operations_total": self._operations["retrieval"],
                "storage_operations_total": self._operations["storage"],
            }
