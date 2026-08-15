"""
FastAPI server for the Schedule Assistant.

Endpoints:
  GET  /                -> chat UI (static/index.html)
  POST /chat             -> {"message": "..."} -> agent reply + events + tool trace
  GET  /api/schedule      -> full current schedule (for the sidebar / debugging)
  GET  /health            -> liveness check for Render
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

from schedule_data import generate_schedule
from vectorstore import ScheduleVectorStore
from tools import ScheduleStore
from agent import ScheduleAgent

app = FastAPI(title="Schedule Assistant")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---- initialize schedule store + vector index + agent on startup ----
_events = generate_schedule()
_vectorstore = ScheduleVectorStore()
_vectorstore.index_events(_events)
_store = ScheduleStore(_events, _vectorstore)
_agent = ScheduleAgent(_store)


class ChatRequest(BaseModel):
    message: str


@app.post("/chat")
def chat(req: ChatRequest):
    result = _agent.handle(req.message)
    return result


@app.get("/api/schedule")
def api_schedule():
    return {"events": _store._all()}


@app.get("/health")
def health():
    return {"status": "ok"}


app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
def index():
    return FileResponse("static/index.html")
