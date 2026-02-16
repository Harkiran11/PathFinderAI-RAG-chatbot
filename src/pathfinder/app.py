from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .agent import run_agent
from .config import settings
from .ingest import ingest_path
from .store import LocalVectorStore
from .tools import fetch_live_jobs_adzuna

app = FastAPI(title=settings.app_name)
static_dir = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=static_dir), name="static")


class ChatRequest(BaseModel):
    question: str
    history: list[dict[str, str]] = []


@app.get("/")
def home():
    return FileResponse(static_dir / "index.html")


@app.get("/api/health")
def health():
    store = LocalVectorStore(settings.store_path)
    store.load()
    return {"ok": True, "chunks": len(store.chunks)}


@app.post("/api/ingest")
def ingest():
    result = ingest_path(settings.data_dir, settings.store_path)
    return {"ok": True, **result}


@app.post("/api/chat")
def chat(request: ChatRequest):
    return run_agent(request.question, request.history)


@app.get("/api/jobs/live")
def live_jobs(role: str = "software engineer", location: str = "Ontario"):
    return fetch_live_jobs_adzuna(
        role=role,
        location=location,
        app_id=settings.adzuna_app_id,
        app_key=settings.adzuna_app_key,
    )
