*** Begin Patch
*** Update File: backend/app/api/main.py
@@
-from fastapi import Depends, FastAPI, HTTPException, Query, Request, status
+from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, status
@@
 def create_app(
@@
     embedding_provider: EmbeddingProvider | None = None,
+    api_key: str | None = None,
+    protect_health: bool | None = None,
 ) -> FastAPI:
+    # Read secrets from the environment unless explicitly injected by a caller
+    # (for example, a test). Never include the configured value in an error.
+    configured_api_key = api_key if api_key is not None else os.getenv("ENGRAM_API_KEY")
+    if configured_api_key is not None and not configured_api_key.strip():
+        raise ValueError("ENGRAM_API_KEY must not be empty when configured")
+    health_requires_auth = (
+        protect_health if protect_health is not None
+        else os.getenv("ENGRAM_HEALTH_PUBLIC", "true").strip().lower() not in {"1", "true", "yes", "on"}
+    )
@@
     def get_memory_system(request: Request) -> MemorySystem:
@@
         return memory
+
+    def require_api_key(authorization: str | None = Header(default=None)) -> None:
+        if configured_api_key is None:
+            raise HTTPException(
+                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
+                detail="API authentication is not configured",
+            )
+        expected = f"Bearer {configured_api_key}"
+        # Constant-time comparison avoids leaking information about the secret.
+        import hmac
+        if authorization is None or not hmac.compare_digest(authorization, expected):
+            raise HTTPException(
+                status_code=status.HTTP_401_UNAUTHORIZED,
+                detail="Invalid or missing API credentials",
+                headers={"WWW-Authenticate": "Bearer"},
+            )
+
+    def require_health_access(authorization: str | None = Header(default=None)) -> None:
+        if health_requires_auth:
+            require_api_key(authorization)
+
+    memory_auth = [Depends(require_api_key)]
@@
-    @app.get("/health", response_model=HealthResponse, tags=["system"])
+    @app.get("/health", response_model=HealthResponse, tags=["system"], dependencies=[Depends(require_health_access)])
@@
-    @app.post("/memories", response_model=MemoryResponse, status_code=201, tags=["memories"])
+    @app.post("/memories", response_model=MemoryResponse, status_code=201, tags=["memories"], dependencies=memory_auth)
@@
-    @app.get("/memories", response_model=MemoryListResponse, tags=["memories"])
+    @app.get("/memories", response_model=MemoryListResponse, tags=["memories"], dependencies=memory_auth)
@@
-    @app.get("/memories/search", response_model=MemoryListResponse, tags=["memories"])
+    @app.get("/memories/search", response_model=MemoryListResponse, tags=["memories"], dependencies=memory_auth)
@@
-    @app.put("/memories/{memory_id}", response_model=MemoryResponse, tags=["memories"])
+    @app.put("/memories/{memory_id}", response_model=MemoryResponse, tags=["memories"], dependencies=memory_auth)
@@
-    @app.post("/memories/retrieve", response_model=RetrieveMemoryResponse, tags=["memories"])
+    @app.post("/memories/retrieve", response_model=RetrieveMemoryResponse, tags=["memories"], dependencies=memory_auth)
@@
-              tags=["memories"])
+              tags=["memories"], dependencies=memory_auth)
@@
-              status_code=201, tags=["relationships"])
+              status_code=201, tags=["relationships"], dependencies=memory_auth)
@@
-             tags=["relationships"])
+             tags=["relationships"], dependencies=memory_auth)
@@
-             response_model=MemoryTraversalResponse, tags=["relationships"])
+             response_model=MemoryTraversalResponse, tags=["relationships"], dependencies=memory_auth)
@@
-                response_model=DeleteRelationshipResponse, tags=["relationships"])
+                response_model=DeleteRelationshipResponse, tags=["relationships"], dependencies=memory_auth)
@@
-    @app.delete("/memories/{memory_id}", response_model=ForgetMemoryResponse, tags=["memories"])
+    @app.delete("/memories/{memory_id}", response_model=ForgetMemoryResponse, tags=["memories"], dependencies=memory_auth)
*** End Patch