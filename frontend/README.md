# ENGRAM Frontend

A React + TypeScript workspace for ENGRAM memory CRUD, search, forgetting, and
directed memory relationships. The frontend talks to the existing FastAPI
backend; it does not duplicate memory or relationship logic.

## Requirements

- Node.js 20 or newer and npm
- Python 3.10+ for the backend
- A configured ENGRAM API key (the backend protects all memory routes)

## Configure

From this directory, copy the example environment file:

**PowerShell**

```powershell
Copy-Item .env.example .env
```

**macOS / Linux**

```bash
cp .env.example .env
```

Edit `.env`:

- `VITE_API_BASE_URL`: FastAPI origin, default `http://127.0.0.1:8000`.
- `VITE_ENGRAM_API_KEY`: API key sent as a Bearer token.

The Vite prefix means these values are bundled into the browser application.
Use only a local development key here. Do not place production secrets in
frontend environment variables; use a trusted backend proxy for production.

## Start the backend

In terminal 1, from the repository root:

**PowerShell**

```powershell
cd backend
python -m pip install -r requirements-api.txt
$env:ENGRAM_API_KEY = "local-development-key"
uvicorn app.api.main:app --reload
```

**macOS / Linux**

```bash
cd backend
python -m pip install -r requirements-api.txt
export ENGRAM_API_KEY="local-development-key"
uvicorn app.api.main:app --reload
```

The API uses SQLite at `backend/data/engram.sqlite3` by default. Keep the
backend process running. API documentation is at
[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

## Start the frontend

In terminal 2:

```bash
cd frontend
npm install
npm run dev
```

Open the local URL printed by Vite (normally
[http://localhost:5173](http://localhost:5173)).

## Test and build

```bash
npm test
npm run build
```

The UI supports:
- Listing and paginating memories; searching by text and filtering by tag.
- Creating and updating memory text, tags, metadata, and importance.
- Permanently forgetting a memory after confirmation.
- Listing, creating, and removing directed `related_to`, `supports`, and
  `contradicts` relationships.
- Explicit loading, empty, validation, success, and API error states.
