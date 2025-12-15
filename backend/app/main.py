import os
import uuid
import json
from typing import Dict
from fastapi import FastAPI, UploadFile, File, BackgroundTasks
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
# Optional Redis/RQ imports
try:
    from redis import Redis
    from rq import Queue
    USE_RQ = True
except ImportError:
    USE_RQ = False

from .tasks import analyze_file, RESULTS_DIR

UPLOAD_DIR = os.environ.get("UPLOAD_DIR", "./uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

# If Redis is available
if USE_RQ:
    try:
        redis_url = os.getenv("REDIS_URL", "redis://localhost:6379")
        redis_conn = Redis.from_url(redis_url)
        q = Queue(connection=redis_conn)
    except Exception:
        USE_RQ = False  # fallback gracefully

app = FastAPI(title="TonicSolfa API - Prototype")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # ✅ relax during dev
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory jobs tracker
jobs_status: Dict[str, Dict] = {}


@app.post("/upload")
async def upload(background_tasks: BackgroundTasks, audio: UploadFile = File(...)):
    """
    Upload audio file -> starts background analysis
    """
    file_id = str(uuid.uuid4())
    filepath = os.path.join(UPLOAD_DIR, f"{file_id}_{audio.filename}")
    with open(filepath, "wb") as f:
        f.write(await audio.read())

    jobs_status[file_id] = {"status": "queued", "progress": 0.0}
    background_tasks.add_task(run_analysis, file_id, filepath)

    return {"job_id": file_id}


def run_analysis(job_id: str, filepath: str):
    """
    Runs analysis and updates job status
    """
    try:
        jobs_status[job_id] = {"status": "loading audio", "progress": 0.1}

        result = analyze_file(filepath)

        jobs_status[job_id] = {
            "status": "finished",
            "progress": 1.0,
            "result_id": result["id"]
        }
    except Exception as e:
        jobs_status[job_id] = {
            "status": "failed",
            "progress": 1.0,
            "error": str(e)
        }


@app.get("/jobs/{job_id}")
def job_status(job_id: str):
    """
    Get job status (progress, error, result_id)
    """
    # Try RQ path first if enabled
    if USE_RQ:
        try:
            job = q.fetch_job(job_id)
        except Exception:
            job = None

        if job:
            status = job.get_status()
            result_id = None
            if status == "finished" and job.result:
                result_id = job.result.get("id") if isinstance(job.result, dict) else None

            return {
                "job_id": job_id,
                "status": status,
                "progress": 1.0 if status == "finished" else 0.0,
                "result_id": result_id,
                "error": str(job.exc_info) if status == "failed" else None,
            }

    # Fallback to in-memory jobs tracker
    info = jobs_status.get(job_id)
    if not info:
        return {"job_id": job_id, "status": "unknown", "progress": 0.0, "result_id": None, "error": None}

    return {
        "job_id": job_id,
        "status": info.get("status"),
        "progress": info.get("progress", 0.0),
        "result_id": info.get("result_id"),
        "error": info.get("error"),
    }


@app.get("/results/{result_id}")
def get_result(result_id: str):
    """
    Get processed analysis result
    """
    path = os.path.join(RESULTS_DIR, f"{result_id}.json")
    if not os.path.exists(path):
        print(path)
        return JSONResponse(status_code=404, content={"detail": "Result not found"})

    with open(path, "r") as f:
        data = json.load(f)
    return data


@app.get("/results/{result_id}/raw")
def get_raw(result_id: str):
    """
    Download raw JSON file result
    """
    path = os.path.join(RESULTS_DIR, f"{result_id}.json")
    if not os.path.exists(path):
        return JSONResponse(status_code=404, content={"detail": "Result not found"})
    return FileResponse(path, media_type="application/json", filename=f"{result_id}.json")

app.mount("/static/results", StaticFiles(directory=RESULTS_DIR), name="results")