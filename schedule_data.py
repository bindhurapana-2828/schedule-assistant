"""
Generates sample schedule data (meetings, workshops, tasks, appointments)
spread across a 30-day window centered on 'today'. Used to seed the
in-memory schedule store and the vector index on startup.
"""
import random
from datetime import datetime, timedelta

random.seed(42)

TITLES = [
    ("Team Standup", "meeting"),
    ("Product Roadmap Review", "meeting"),
    ("1:1 with Manager", "meeting"),
    ("Client Call - Acme Corp", "meeting"),
    ("Sprint Planning", "meeting"),
    ("Design Review", "meeting"),
    ("Python Workshop", "workshop"),
    ("Data Analysis Workshop", "workshop"),
    ("Public Speaking Workshop", "workshop"),
    ("Finish Quarterly Report", "task"),
    ("Submit Expense Report", "task"),
    ("Review Pull Requests", "task"),
    ("Dentist Appointment", "appointment"),
    ("Annual Health Checkup", "appointment"),
    ("Car Service Appointment", "appointment"),
    ("Lunch with Sarah", "meeting"),
    ("Budget Planning Session", "meeting"),
    ("Onboarding Session - New Hire", "meeting"),
    ("Yoga Class", "appointment"),
    ("Team Offsite Prep", "task"),
]

LOCATIONS = ["Conference Room A", "Zoom", "Google Meet", "Office 3B", "Downtown Clinic", "Main Hall", None]


def generate_schedule(today: datetime = None, days_back: int = 10, days_forward: int = 20):
    """Generate a list of schedule event dicts spanning days_back to days_forward around today."""
    if today is None:
        today = datetime.now()
    today = today.replace(hour=0, minute=0, second=0, microsecond=0)

    events = []
    event_id = 1
    start_day = -days_back
    end_day = days_forward

    for day_offset in range(start_day, end_day + 1):
        day = today + timedelta(days=day_offset)
        # weekends: fewer events; guarantee today and tomorrow have at least
        # one event so a fresh demo always has something to show.
        if day_offset in (0, 1):
            num_events = random.randint(1, 3)
        elif day.weekday() >= 5:
            num_events = random.randint(0, 1)
        else:
            num_events = random.randint(1, 3)
        used_hours = set()
        for _ in range(num_events):
            title, category = random.choice(TITLES)
            hour = random.choice([h for h in range(8, 18) if h not in used_hours])
            used_hours.add(hour)
            minute = random.choice([0, 30])
            duration_minutes = random.choice([30, 60, 90])
            start_dt = day.replace(hour=hour, minute=minute)
            end_dt = start_dt + timedelta(minutes=duration_minutes)
            events.append({
                "id": event_id,
                "title": title,
                "category": category,
                "date": start_dt.strftime("%Y-%m-%d"),
                "start_time": start_dt.strftime("%H:%M"),
                "end_time": end_dt.strftime("%H:%M"),
                "location": random.choice(LOCATIONS),
                "notes": "",
            })
            event_id += 1

    events.sort(key=lambda e: (e["date"], e["start_time"]))
    return events


if __name__ == "__main__":
    evs = generate_schedule()
    print(f"Generated {len(evs)} events")
    for e in evs[:10]:
        print(e)
