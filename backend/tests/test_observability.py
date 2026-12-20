"""Tests for request correlation, log redaction, and metrics."""
import json
import logging
import unittest

from app.observability import (
    JsonLogFormatter,
    OperationalMetrics,
    redact_data,
    request_id_or_new,
)


class ObservabilityTests(unittest.TestCase):
    def test_request_id_accepts_safe_value_and_replaces_unsafe_value(self):
        self.assertEqual(request_id_or_new("client-request_42"), "client-request_42")
        generated = request_id_or_new("bad request\nforged")
        self.assertNotEqual(generated, "bad request\nforged")
        self.assertEqual(len(generated), 36)

    def test_redaction_removes_memory_content_credentials_and_personal_data(self):
        safe = redact_data({
            "text": "private memory",
            "metadata": {"email": "person@example.com"},
            "authorization": "Bearer super-secret",
            "message": "Authorization: Bearer abc123 api_key=xyz",
            "status_code": 200,
        })
        encoded = json.dumps(safe)
        for secret in ("private memory", "person@example.com", "super-secret", "abc123", "xyz"):
            self.assertNotIn(secret, encoded)
        self.assertEqual(safe["status_code"], 200)

    def test_json_formatter_emits_structured_redacted_event(self):
        record = logging.LogRecord("engram.api", logging.INFO, __file__, 1, "http_request", (), None)
        record.event_data = {"request_id": "req-1", "text": "do not log"}
        payload = json.loads(JsonLogFormatter().format(record))
        self.assertEqual(payload["event"], "http_request")
        self.assertEqual(payload["request_id"], "req-1")
        self.assertEqual(payload["text"], "[REDACTED]")

    def test_metrics_can_be_disabled(self):
        metrics = OperationalMetrics(enabled=False)
        metrics.record(status_code=500, duration_ms=99, operation="storage")
        self.assertEqual(metrics.snapshot()["requests_total"], 0)

    def test_metrics_track_latency_errors_and_operation_classes(self):
        metrics = OperationalMetrics()
        metrics.record(status_code=200, duration_ms=12.5, operation="retrieval")
        metrics.record(status_code=500, duration_ms=7.5, operation="storage")
        self.assertEqual(metrics.snapshot(), {
            "requests_total": 2,
            "errors_total": 1,
            "latency_ms_total": 20.0,
            "latency_ms_max": 12.5,
            "retrieval_operations_total": 1,
            "storage_operations_total": 1,
        })


if __name__ == "__main__":
    unittest.main()
