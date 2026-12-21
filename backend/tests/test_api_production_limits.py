"""Production request-limit checks for the HTTP API."""
import os
import tempfile
import unittest

from fastapi.testclient import TestClient

from app.api.main import create_app


class RequestLimitTests(unittest.TestCase):
    def test_oversized_declared_body_is_rejected_before_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            app = create_app(
                database_path=os.path.join(directory, "memory.sqlite3"),
                vector_size=32,
                api_key="test-only-key",
                max_request_bytes=16,
            )
            with TestClient(app, headers={"Authorization": "Bearer test-only-key"}) as client:
                response = client.post(
                    "/memories",
                    content=b'{"text":"payload exceeds limit"}',
                    headers={"Content-Type": "application/json"},
                )
                self.assertEqual(response.status_code, 413)
                self.assertEqual(response.json()["detail"], "Request body too large")

    def test_non_positive_request_limit_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "ENGRAM_MAX_REQUEST_BYTES"):
            create_app(
                database_path=":memory:",
                vector_size=32,
                api_key="test-only-key",
                max_request_bytes=0,
            )


if __name__ == "__main__":
    unittest.main()
