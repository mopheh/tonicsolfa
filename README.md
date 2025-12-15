# TonicSolfa — Lean MVP (Upload → Analyze → JSON)

## Overview
This archive contains a **backend** (FastAPI) that accepts an audio file at `/upload`, runs a synchronous analysis using `librosa` (pyin) to extract a pitch track and a crude tonic detection, maps notes to tonic-relative solfa syllables (do/re/mi...), and returns a JSON response. A minimal **frontend** (static HTML + JS) is included to upload a file and show the JSON result.

## How to run (local, no Docker)
1. Start Python virtualenv:
   ```
   cd backend/app
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. Start the server:
   ```
   uvicorn main:app --reload --host 0.0.0.0 --port 8000
   ```
3. Open `frontend/index.html` in your browser (or serve it via a simple static server) and upload an audio file.

## How to run with Docker
```
docker-compose up --build
```
Then open `frontend/index.html` locally and use the upload form (backend at http://localhost:8000).

## Notes
- This is an MVP. The analysis is synchronous and intended for short audio clips for testing.
- For better pitch tracking, consider installing `crepe` and adapting `tasks.py`.
- Results are saved under `backend/app/results`.
