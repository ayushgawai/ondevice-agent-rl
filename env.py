"""A tiny personal-assistant world: contacts, calendar, reminders.

Tasks are generated with an expected final state, so reward is a state check, not an LLM judge.
Run `python env.py` for the self-check.
"""
import copy
import json
import random

FIRST = ["Maya", "Omar", "Lena", "Diego", "Priya", "Noah", "Sofia", "Ken", "Ava", "Ravi", "Iris", "Tom"]
LAST = ["Chen", "Silva", "Novak", "Patel", "Kim", "Haddad", "Rossi", "Berg"]
CITIES = ["Boston", "Austin", "Denver", "Seattle"]
TITLES = ["Design Review", "Budget Sync", "Dentist", "Team Lunch", "Project Kickoff", "Yoga Class",
          "Car Service", "Book Club", "Hiring Panel", "Piano Lesson"]
# Held-out entities, never seen in training.
EVAL_FIRST = ["Hugo", "Nadia", "Felix", "Tara", "Yusuf", "Elsa", "Marco", "June"]
EVAL_LAST = ["Okafor", "Lind", "Moreau", "Tanaka", "Reyes", "Walsh"]
EVAL_TITLES = ["Lab Meeting", "Eye Exam", "Rent Review", "Chess Night", "Press Briefing", "Garden Tour", "Tax Prep",
               "Choir Practice"]

SYSTEM = ("You are a personal assistant. Use the tools to complete the request, then reply with one short sentence. "
          "Dates are YYYY-MM-DD and hours are 0-23. Look things up instead of guessing.")
# General advice used only while sampling training data. It is never in a training or evaluation prompt.
HINT = (" Never guess an id, email, phone number or free hour. First call list_events with the exact date in the request "
        "to see event ids and busy hours. If a person is mentioned, first call search_contacts and use the one in the "
        "right city. Only after reading the results, make every change that was asked for with the real values, and "
        "nothing else. Several deletions need several delete_event calls.")
KINDS = ["remind", "invite", "move", "cancel_call", "first_free", "clear_except", "conditional"]


class AssistantEnv:
    """Public methods are the tools (TRL `environment_factory` convention)."""

    def reset(self, task: str, **kwargs):
        t = json.loads(task)
        self._db = copy.deepcopy(t["db"])
        self._goal = t["goal"]
        return None

    def search_contacts(self, name: str) -> str:
        """
        Find contacts whose name contains the given text.

        Args:
            name: Full or partial name.

        Returns:
            Matching contacts with name, city, email and phone.
        """
        return json.dumps([c for c in self._db["contacts"] if str(name).lower() in c["name"].lower()])

    def list_events(self, date: str) -> str:
        """
        List calendar events on a date.

        Args:
            date: Date as YYYY-MM-DD.

        Returns:
            Events with id, title, start hour, length in hours and invited email.
        """
        return json.dumps(sorted((e for e in self._db["events"] if e["date"] == date), key=lambda e: e["hour"]))

    def create_event(self, title: str, date: str, hour: int, hours: int = 1, invite_email: str = "") -> str:
        """
        Create a calendar event.

        Args:
            title: Event title.
            date: Date as YYYY-MM-DD.
            hour: Start hour, 0-23.
            hours: Length in hours.
            invite_email: Email of the person to invite, or empty.

        Returns:
            The created event.
        """
        e = {"id": max([x["id"] for x in self._db["events"]], default=0) + 1, "title": str(title), "date": str(date),
             "hour": int(hour), "hours": int(hours), "invite": str(invite_email)}
        self._db["events"].append(e)
        return json.dumps(e)

    def move_event(self, event_id: int, date: str, hour: int) -> str:
        """
        Move an event to a new date and start hour.

        Args:
            event_id: Event id.
            date: New date as YYYY-MM-DD.
            hour: New start hour, 0-23.

        Returns:
            The updated event.
        """
        e = self._event(event_id)
        e.update(date=str(date), hour=int(hour))
        return json.dumps(e)

    def delete_event(self, event_id: int) -> str:
        """
        Delete an event.

        Args:
            event_id: Event id.

        Returns:
            Confirmation.
        """
        self._db["events"].remove(self._event(event_id))
        return "deleted"

    def add_reminder(self, text: str, date: str, hour: int) -> str:
        """
        Add a reminder.

        Args:
            text: Reminder text.
            date: Date as YYYY-MM-DD.
            hour: Hour, 0-23.

        Returns:
            Confirmation.
        """
        self._db["reminders"].append({"text": str(text), "date": str(date), "hour": int(hour)})
        return "added"

    def _event(self, event_id):
        for e in self._db["events"]:
            if e["id"] == int(event_id):
                return e
        raise ValueError(f"no event with id {event_id}")

    def _success(self) -> bool:
        return canon(self._db) == canon(self._goal)


TOOLS = ["search_contacts", "list_events", "create_event", "move_event", "delete_event", "add_reminder"]


def canon(db):
    """Order-free view of the mutable state. Event ids are ignored, text is case-insensitive."""
    ev = sorted((e["title"].strip().lower(), e["date"], e["hour"], e["hours"], e["invite"].strip().lower())
                for e in db["events"])
    rem = sorted((r["text"].strip().lower().rstrip("."), r["date"], r["hour"]) for r in db["reminders"])
    return ev, rem


def make_task(rng, split="train", kind=None):
    first, last, titles = (FIRST, LAST, TITLES) if split == "train" else (EVAL_FIRST, EVAL_LAST, EVAL_TITLES)
    kind = kind or rng.choice(KINDS)
    contacts = []
    # Two people share a first name, so the city matters.
    shared = rng.choice(first)
    others = rng.sample([f for f in first if f != shared], 3)
    lasts, cities = rng.sample(last, 5), rng.sample(CITIES, 4)
    for i, f in enumerate([shared, shared] + others):
        contacts.append({"name": f"{f} {lasts[i]}", "city": cities[i % 4],
                         "email": f"{f}.{lasts[i]}{rng.randint(1, 99)}@mail.com".lower(),
                         "phone": f"555-{rng.randint(1000, 9999)}"})
    who = contacts[rng.randrange(2)]
    ref = f"{shared} in {who['city']}"
    day, other = (f"2027-0{rng.randint(1, 9)}-{rng.randint(10, 28)}" for _ in range(2))
    while other == day:
        other = f"2027-0{rng.randint(1, 9)}-{rng.randint(10, 28)}"
    names = rng.sample(titles, 6)
    ids = rng.sample(range(10, 99), 4)
    n = rng.randint(2, 4)
    if kind == "first_free":  # make the morning busy
        hours = list(range(9, 9 + n))
        if rng.random() < 0.5 and n > 2:
            hours.remove(rng.choice(hours[1:]))
    else:
        hours = sorted(rng.sample(range(9, 17), n))
    events = [{"id": ids[i], "title": names[i], "date": day, "hour": h, "hours": 1, "invite": ""}
              for i, h in enumerate(hours)]
    db = {"contacts": contacts, "events": events, "reminders": []}
    env = AssistantEnv()
    env._db = copy.deepcopy(db)
    target, new, hr = rng.choice(events), names[5], rng.randint(9, 18)
    calls = []

    def do(tool, **a):
        calls.append((tool, a))
        getattr(env, tool)(**a)

    pick = lambda *xs: rng.choice(xs)
    if kind == "remind":
        text = pick(f"prepare for {new}", f"pack for {new}")
        do("add_reminder", text=text, date=day, hour=hr)
        q = pick(f"Remind me on {day} at {hr}:00 to {text}.", f'Set a reminder "{text}" for {day}, hour {hr}.')
    elif kind == "invite":
        do("search_contacts", name=shared)
        do("create_event", title=new, date=other, hour=hr, hours=2, invite_email=who["email"])
        q = pick(f'Schedule a 2 hour event called "{new}" on {other} at {hr}:00 and invite {ref}.',
                 f'Invite {ref} to "{new}" on {other}, {hr}:00, for 2 hours.')
    elif kind == "move":
        do("list_events", date=day)
        do("move_event", event_id=target["id"], date=other, hour=hr)
        q = pick(f'Move "{target["title"]}" from {day} to {other} at {hr}:00.',
                 f'"{target["title"]}" on {day} no longer works. Push it to {other}, {hr}:00.')
    elif kind == "cancel_call":
        do("list_events", date=day)
        do("search_contacts", name=shared)
        do("delete_event", event_id=target["id"])
        do("add_reminder", text=f"call {who['phone']}", date=day, hour=hr)
        q = (f'Cancel "{target["title"]}" on {day}. Then add a reminder for {day} at {hr}:00 with the text '
             f'"call <phone>", using the phone number of {ref}.')
    elif kind == "first_free":
        free = next(h for h in range(9, 18) if h not in hours)
        do("list_events", date=day)
        do("search_contacts", name=shared)
        do("create_event", title=new, date=day, hour=free, hours=1, invite_email=who["email"])
        q = f'Book "{new}" for 1 hour with {ref} at my first free hour on {day}, starting from 9:00. Invite them.'
    elif kind == "clear_except":
        do("list_events", date=day)
        for e in events:
            if e is not target:
                do("delete_event", event_id=e["id"])
        q = f'Clear my calendar on {day}, but keep "{target["title"]}".'
    else:
        h = pick(target["hour"], next(h for h in range(9, 18) if h not in hours))
        do("list_events", date=day)
        if h in hours:
            do("add_reminder", text=f"reschedule {new}", date=day, hour=8)
        else:
            do("create_event", title=new, date=day, hour=h, hours=1)
        q = (f'If I am free at {h}:00 on {day}, book "{new}" then for 1 hour. If not, add a reminder with the text '
             f'"reschedule {new}" on {day} at 8:00.')
    return {"kind": kind, "query": q, "task": json.dumps({"db": db, "goal": env._db}), "oracle": calls}


def make_split(split, n, seed):
    rng = random.Random(f"{split}-{seed}")
    return [make_task(rng, split, KINDS[i % len(KINDS)]) for i in range(n)]


if __name__ == "__main__":
    for split in ("train", "eval"):
        for t in make_split(split, 700, 0):
            env = AssistantEnv()
            env.reset(t["task"])
            assert not env._success(), t["query"]  # doing nothing never passes
            for name, args in t["oracle"]:
                getattr(env, name)(**args)
            assert env._success(), t["query"]
            env.add_reminder("extra", "2027-01-01", 9)
            assert not env._success()  # side effects fail
    print("env ok:", make_split("eval", 7, 0)[5]["query"])
