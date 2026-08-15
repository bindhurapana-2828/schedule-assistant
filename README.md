# Daybook — AI Schedule Assistant

A chat-based schedule assistant with an agentic "brain" that decides which
tool to call (view / create / cancel / reschedule) from free-text requests,
backed by a real vector database (ChromaDB) for semantic search over your
events. **No LLM API key required** — the brain is rule-based intent
detection + entity extraction.

## How it works

```
User message
     │
     ▼
agent.py  (rule-based brain)
  1. classify_intent()   -> view / create / cancel / reschedule
  2. extract entities     -> dates, times, category, title
     │
     ▼
tools.py  (the two required tools)
  - get_schedule(date, date_range, category, query_text)
  - update_schedule -> create_event / cancel_event / reschedule_event
     │
     ▼
vectorstore.py  (ChromaDB + self-contained TF-IDF embeddings)
  - used for semantic / free-text search when no structured
    date or category filter is present (RAG-style retrieval)
     │
     ▼
Natural-language reply + structured event list returned to the UI
```

### Why rule-based instead of an LLM?

No API key was available for this build, so the "brain" uses:
- Keyword/pattern-based intent classification (cancel / reschedule / create / view)
- `dateparser` for robust date & time phrase extraction ("next Monday",
  "tomorrow", "August 20 at 2pm", etc.), with a correction step for a known
  edge case where a same-day bare date (e.g. "August 15" said *on* August 15)
  would otherwise roll over to next year
- Regex-based title/category extraction

This is a drop-in replacement point: if you later add an `ANTHROPIC_API_KEY`
or `OPENAI_API_KEY`, you can swap `agent.py`'s `classify_intent` /
`_extract_*` functions for a single LLM call that returns structured JSON
(intent + entities), and everything downstream (`tools.py`, `vectorstore.py`,
`app.py`) stays the same.

## Project structure

```
schedule-assistant/
├── app.py              FastAPI server (/chat, /api/schedule, /health)
├── agent.py             Rule-based intent + entity extraction ("brain")
├── tools.py              get_schedule / update_schedule implementations
├── vectorstore.py         ChromaDB wrapper + TF-IDF embedding function
├── schedule_data.py        Sample data generator (30 days of events)
├── static/index.html        Chat UI
├── requirements.txt
├── render.yaml
└── .gitignore
```

## Running locally

```bash
pip install -r requirements.txt
uvicorn app:app --reload
```

Then open http://localhost:8000

## Deploying to Render

1. Push this project to a GitHub repository.
2. In the Render dashboard: **New +** → **Web Service** → connect your repo.
3. Render will detect `render.yaml` automatically (or set manually):
   - **Build command:** `pip install -r requirements.txt`
   - **Start command:** `uvicorn app:app --host 0.0.0.0 --port $PORT`
4. Deploy. Render gives you a live URL like
   `https://schedule-assistant.onrender.com`.
5. Visit `/health` to confirm it's live, then use the root URL for the chat UI.

Note: Render's free tier spins down after inactivity, so the first request
after idling may take ~30–60 seconds to wake up.

## Example queries to try

- "What meetings do I have today"
- "Show my schedule for next week"
- "Do I have any workshops this week"
- "Schedule a meeting with John next Monday at 3pm"
- "Cancel my meeting on August 15"
- "Reschedule my dentist appointment to August 20 at 2pm"
- "Find events related to python" (semantic/RAG search — no exact date or
  category needed)
