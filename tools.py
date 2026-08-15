"""
The two agent tools:
  - get_schedule: retrieve events (by date, date range, category, or free-text/RAG search)
  - update_schedule: create, cancel/delete, or reschedule an event

Both tools operate on a shared in-memory store (a list of event dicts) and
keep the vector index in sync on every write.
"""
from datetime import datetime, timedelta


class ScheduleStore:
    def __init__(self, events: list, vectorstore):
        self.events = {e["id"]: e for e in events}
        self.next_id = max(self.events.keys(), default=0) + 1
        self.vectorstore = vectorstore

    # ---------- internal helpers ----------
    def _all(self):
        return sorted(self.events.values(), key=lambda e: (e["date"], e["start_time"]))

    def _find_by_title_and_date(self, title_query: str, date: str = None):
        title_query = (title_query or "").lower().strip()
        candidates = self._all()
        if date:
            candidates = [e for e in candidates if e["date"] == date]
        matches = [e for e in candidates if title_query and title_query in e["title"].lower()]
        if not matches and title_query:
            # fall back to vector search among candidates
            results = self.vectorstore.query(title_query, n_results=5)
            ids = results.get("ids", [[]])[0]
            id_set = {int(i) for i in ids}
            matches = [e for e in candidates if e["id"] in id_set]
        return matches

    # ---------- tool: get_schedule ----------
    def get_schedule(self, date: str = None, date_range: tuple = None,
                      category: str = None, query_text: str = None, limit: int = 20):
        """
        Retrieve events. Supports:
          - exact date (YYYY-MM-DD)
          - date_range: (start_date, end_date) inclusive, both YYYY-MM-DD
          - category filter (meeting/workshop/task/appointment)
          - query_text: free-text semantic search (RAG) over event content
        Any combination may be provided; filters are ANDed together.
        """
        results = self._all()

        if date:
            results = [e for e in results if e["date"] == date]
        if date_range:
            start, end = date_range
            results = [e for e in results if start <= e["date"] <= end]
        if category:
            results = [e for e in results if e["category"] == category.lower()]

        if query_text:
            vec_results = self.vectorstore.query(query_text, n_results=limit)
            ids = vec_results.get("ids", [[]])[0]
            ordered_ids = [int(i) for i in ids]
            id_filter = set(ordered_ids)
            filtered = [e for e in results if e["id"] in id_filter]
            # preserve relevance order from the vector search
            order_index = {eid: idx for idx, eid in enumerate(ordered_ids)}
            filtered.sort(key=lambda e: order_index.get(e["id"], 999))
            results = filtered

        return results[:limit]

    # ---------- tool: update_schedule ----------
    def create_event(self, title: str, date: str, start_time: str,
                      end_time: str = None, category: str = "meeting", location: str = None):
        if not end_time:
            sh, sm = map(int, start_time.split(":"))
            end_dt = datetime(2000, 1, 1, sh, sm) + timedelta(minutes=60)
            end_time = end_dt.strftime("%H:%M")
        event = {
            "id": self.next_id,
            "title": title,
            "category": category,
            "date": date,
            "start_time": start_time,
            "end_time": end_time,
            "location": location,
            "notes": "",
        }
        self.events[event["id"]] = event
        self.next_id += 1
        self.vectorstore.upsert_event(event)
        return event

    def cancel_event(self, title_query: str = None, date: str = None,
                      event_id: int = None, cancel_all: bool = False):
        if event_id is not None:
            event = self.events.pop(event_id, None)
            if event:
                self.vectorstore.delete_event(event_id)
            return [event] if event else []

        matches = self._find_by_title_and_date(title_query, date)

        # If the user didn't specify a date and multiple events share the
        # title (e.g. a recurring meeting), default to cancelling only the
        # single nearest upcoming occurrence rather than every instance,
        # unless the caller explicitly asks to cancel all of them.
        if not date and not cancel_all and len(matches) > 1:
            today_str = datetime.now().strftime("%Y-%m-%d")
            upcoming = [e for e in matches if e["date"] >= today_str]
            pool = upcoming or matches
            matches = [min(pool, key=lambda e: (e["date"], e["start_time"]))]

        removed = []
        for e in matches:
            self.events.pop(e["id"], None)
            self.vectorstore.delete_event(e["id"])
            removed.append(e)
        return removed

    def reschedule_event(self, title_query: str, new_date: str = None, new_start_time: str = None,
                          old_date: str = None, event_id: int = None, apply_all: bool = False):
        if event_id is not None:
            matches = [self.events[event_id]] if event_id in self.events else []
        else:
            matches = self._find_by_title_and_date(title_query, old_date)

        # Same default-to-single-nearest-match behavior as cancel_event, so
        # a recurring title like "1:1 with Manager" only moves the next
        # upcoming occurrence unless the user specifies a date or says "all".
        if not old_date and not apply_all and len(matches) > 1:
            today_str = datetime.now().strftime("%Y-%m-%d")
            upcoming = [e for e in matches if e["date"] >= today_str]
            pool = upcoming or matches
            matches = [min(pool, key=lambda e: (e["date"], e["start_time"]))]

        updated = []
        for e in matches:
            if new_date:
                e["date"] = new_date
            if new_start_time:
                sh, sm = map(int, e["start_time"].split(":"))
                eh, em = map(int, e["end_time"].split(":"))
                duration = (eh * 60 + em) - (sh * 60 + sm)
                nsh, nsm = map(int, new_start_time.split(":"))
                new_end = datetime(2000, 1, 1, nsh, nsm) + timedelta(minutes=duration if duration > 0 else 60)
                e["start_time"] = new_start_time
                e["end_time"] = new_end.strftime("%H:%M")
            self.vectorstore.upsert_event(e)
            updated.append(e)
        return updated
