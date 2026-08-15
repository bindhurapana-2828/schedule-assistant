"""
Rule-based agent 'brain'. No LLM API key required.

Responsibilities:
  1. Classify user intent (view / create / cancel / reschedule).
  2. Extract entities (dates, times, titles, categories) from free text.
  3. Call the appropriate tool(s) on ScheduleStore.
  4. Compose a natural-language reply summarizing the result.
"""
import re
from datetime import datetime, timedelta

from dateparser.search import search_dates

CATEGORY_WORDS = {
    "meeting": "meeting", "meetings": "meeting",
    "workshop": "workshop", "workshops": "workshop",
    "task": "task", "tasks": "task",
    "appointment": "appointment", "appointments": "appointment",
}

CANCEL_WORDS = ["cancel", "delete", "remove"]
RESCHEDULE_WORDS = ["reschedule", "move", "push", "postpone", "shift"]
VIEW_PATTERNS = [
    r"\bwhat\b", r"\bshow\b", r"\bdo i have\b", r"\bam i\b", r"\blist\b",
    r"\bcheck\b", r"\bmy schedule\b", r"\bthe schedule\b", r"\bview\b",
    r"\bany\b", r"\bwhen\b", r"\bwho\b",
]
# Creation intent requires the verb to be used transitively ("schedule a
# meeting", "book an appointment") so that "show my schedule" or "check my
# schedule" (a listing request) is never misread as a request to create.
CREATE_PATTERNS = [
    r"\bschedule\s+(a|an|me|us|John|someone|a\s+new)\b",
    r"\bcreate\s+(a|an)\b",
    r"\badd\s+(a|an)\b",
    r"\bbook\s+(a|an)\b",
    r"\bset up\s+(a|an)\b",
    r"\bplan\s+(a|an)\b",
]
TIME_RE = re.compile(r"\b(\d{1,2})(:(\d{2}))?\s*(am|pm)\b", re.IGNORECASE)
YEAR_RE = re.compile(r"\d{4}")


def _now():
    return datetime.now()


def _reference_dates():
    today = _now().replace(hour=0, minute=0, second=0, microsecond=0)
    return today


def _extract_dates(text: str):
    """Extract all date-like mentions from text as a list of (phrase, datetime).

    Uses PREFER_DATES_FROM='future' (base=today) so that vague future
    references like 'next Monday' resolve forward rather than to the most
    recent past Monday. This has one side effect: a bare month/day that
    matches *today's own date* (e.g. 'August 15' when today is August 15)
    gets pushed to next year, since same-day counts as 'not future'. We
    correct that one case back to the current year below.
    """
    today = _reference_dates()
    settings = {"PREFER_DATES_FROM": "future", "RELATIVE_BASE": today}
    results = search_dates(text, languages=["en"], settings=settings) or []

    fixed = []
    for phrase, dt in results:
        if (not YEAR_RE.search(phrase) and dt.month == today.month
                and dt.day == today.day and dt.year == today.year + 1):
            dt = dt.replace(year=today.year)
        fixed.append((phrase, dt))
    return fixed


def _extract_times(text: str):
    """Extract explicit HH:MM am/pm style times as 'HH:MM' 24h strings, in order found."""
    times = []
    for m in TIME_RE.finditer(text):
        hour = int(m.group(1))
        minute = int(m.group(3) or 0)
        meridiem = m.group(4).lower()
        if meridiem == "pm" and hour != 12:
            hour += 12
        if meridiem == "am" and hour == 12:
            hour = 0
        times.append(f"{hour:02d}:{minute:02d}")
    return times


def _date_range_for_keyword(text: str):
    """Handle 'this week' / 'next week' phrasing explicitly (search_dates already
    resolves these to a single anchor date; we convert to a 7-day range)."""
    today = _reference_dates()
    lower = text.lower()
    if "next week" in lower:
        start = today + timedelta(days=(7 - today.weekday()))
        end = start + timedelta(days=6)
        return start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")
    if "this week" in lower:
        start = today - timedelta(days=today.weekday())
        end = start + timedelta(days=6)
        return start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")
    return None


def _extract_category(text: str):
    lower = text.lower()
    for word, cat in CATEGORY_WORDS.items():
        if re.search(rf"\b{re.escape(word)}\b", lower):
            return cat
    return None


def _extract_title(text: str, exclude_phrases=None, keep_category_word=False):
    """Best-effort extraction of an event title: strip command verbs, date/time
    phrases, and stopword prefixes like 'my'/'a'/'the'/'with'."""
    exclude_phrases = exclude_phrases or []
    cleaned = text
    for phrase in exclude_phrases:
        cleaned = cleaned.replace(phrase, " ")
    cleaned = re.sub(TIME_RE, " ", cleaned)

    verbs = set(CANCEL_WORDS + RESCHEDULE_WORDS + [
        "schedule", "create", "add", "book", "set", "up", "plan",
        "to", "on", "at", "for", "my", "a", "an", "the", "with", "please",
        "can", "you", "could", "i", "want", "need", "from", "it", "next",
        "this", "that", "new",
    ])
    if not keep_category_word:
        verbs |= {"meeting", "appointment", "workshop", "task"}

    tokens = re.findall(r"[A-Za-z0-9']+", cleaned)
    kept = [t for t in tokens if t.lower() not in verbs]
    title = " ".join(kept).strip()
    return title if title else None


def classify_intent(text: str) -> str:
    lower = text.lower()
    if any(re.search(rf"\b{w}\b", lower) for w in CANCEL_WORDS):
        return "cancel"
    if any(re.search(rf"\b{w}\b", lower) for w in RESCHEDULE_WORDS):
        return "reschedule"
    if any(re.search(p, lower) for p in VIEW_PATTERNS) and not any(
        re.search(p, lower) for p in CREATE_PATTERNS
    ):
        return "view"
    if any(re.search(p, lower) for p in CREATE_PATTERNS):
        return "create"
    return "view"


class ScheduleAgent:
    def __init__(self, store):
        self.store = store

    def handle(self, message: str) -> dict:
        intent = classify_intent(message)
        if intent == "cancel":
            return self._handle_cancel(message)
        if intent == "reschedule":
            return self._handle_reschedule(message)
        if intent == "create":
            return self._handle_create(message)
        return self._handle_view(message)

    # ---------------- view ----------------
    def _handle_view(self, message: str):
        dates = _extract_dates(message)
        category = _extract_category(message)
        week_range = _date_range_for_keyword(message)

        date_filter = None
        date_range = week_range
        if not date_range and dates:
            phrase, dt = dates[0]
            date_filter = dt.strftime("%Y-%m-%d")

        query_text = None
        limit = 20
        if not date_filter and not date_range and not category:
            # No structured filters found -> treat as a semantic/RAG search.
            # Keep top-k small so results stay relevant instead of returning
            # most of the collection.
            query_text = message
            limit = 6

        events = self.store.get_schedule(
            date=date_filter, date_range=date_range, category=category,
            query_text=query_text, limit=limit
        )
        reply = self._format_events_reply(events, message)
        return {
            "intent": "view",
            "tool_calls": [{
                "tool": "get_schedule",
                "args": {"date": date_filter, "date_range": date_range,
                         "category": category, "query_text": query_text},
            }],
            "events": events,
            "reply": reply,
        }

    def _format_events_reply(self, events, message):
        if not events:
            return "I couldn't find any matching events on your schedule."
        lines = [f"I found {len(events)} matching event(s):"]
        for e in events:
            loc = f" at {e['location']}" if e.get("location") else ""
            lines.append(f"- {e['title']} ({e['category']}) on {e['date']} {e['start_time']}-{e['end_time']}{loc}")
        return "\n".join(lines)

    # ---------------- create ----------------
    def _handle_create(self, message: str):
        dates = _extract_dates(message)
        times = _extract_times(message)
        category = _extract_category(message) or "meeting"

        date_str = dates[0][1].strftime("%Y-%m-%d") if dates else _now().strftime("%Y-%m-%d")
        start_time = times[0] if times else "09:00"

        exclude_phrases = [p for p, _ in dates]
        title = _extract_title(message, exclude_phrases=exclude_phrases) or "New Event"

        event = self.store.create_event(
            title=title, date=date_str, start_time=start_time, category=category
        )
        reply = (f"Done! I've scheduled \"{event['title']}\" ({event['category']}) on "
                  f"{event['date']} at {event['start_time']}.")
        return {
            "intent": "create",
            "tool_calls": [{"tool": "update_schedule.create_event", "args": event}],
            "events": [event],
            "reply": reply,
        }

    # ---------------- cancel ----------------
    def _handle_cancel(self, message: str):
        dates = _extract_dates(message)
        date_str = dates[0][1].strftime("%Y-%m-%d") if dates else None
        exclude_phrases = [p for p, _ in dates]
        title_query = _extract_title(message, exclude_phrases=exclude_phrases)
        cancel_all = bool(re.search(r"\ball\b|\bevery\b", message.lower()))

        removed = self.store.cancel_event(
            title_query=title_query, date=date_str, cancel_all=cancel_all
        )
        if removed:
            names = ", ".join(f"\"{e['title']}\" on {e['date']}" for e in removed)
            reply = f"Cancelled {len(removed)} event(s): {names}."
        else:
            reply = "I couldn't find a matching event to cancel. Could you tell me the exact title or date?"
        return {
            "intent": "cancel",
            "tool_calls": [{"tool": "update_schedule.cancel_event",
                              "args": {"title_query": title_query, "date": date_str}}],
            "events": removed,
            "reply": reply,
        }

    # ---------------- reschedule ----------------
    def _handle_reschedule(self, message: str):
        dates = _extract_dates(message)
        times = _extract_times(message)
        exclude_phrases = [p for p, _ in dates]
        title_query = _extract_title(message, exclude_phrases=exclude_phrases)

        new_date = dates[-1][1].strftime("%Y-%m-%d") if dates else None
        new_time = times[0] if times else None
        apply_all = bool(re.search(r"\ball\b|\bevery\b", message.lower()))

        updated = self.store.reschedule_event(
            title_query=title_query, new_date=new_date, new_start_time=new_time, apply_all=apply_all
        )
        if updated:
            names = ", ".join(
                f"\"{e['title']}\" to {e['date']} {e['start_time']}" for e in updated
            )
            reply = f"Rescheduled {len(updated)} event(s): {names}."
        else:
            reply = "I couldn't find a matching event to reschedule. Could you tell me the exact title?"
        return {
            "intent": "reschedule",
            "tool_calls": [{"tool": "update_schedule.reschedule_event",
                              "args": {"title_query": title_query, "new_date": new_date,
                                        "new_start_time": new_time}}],
            "events": updated,
            "reply": reply,
        }
