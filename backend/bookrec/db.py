"""SQLite store: Goodbooks catalog and ratings, plus run traces, profiles, feedback and snapshots."""
import csv
import hashlib
import html
import json
import re
import sqlite3
import time
import uuid
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

TABLES = """
CREATE TABLE IF NOT EXISTS books (
  id INTEGER PRIMARY KEY,            -- Goodbooks book_id
  goodreads_id INTEGER NOT NULL,
  title TEXT NOT NULL,               -- crawl title, else books.csv title; html-unescaped twice
  authors TEXT NOT NULL,             -- "A, B": first name is the main author; unescaped twice, whitespace collapsed
  year INTEGER,                      -- books.csv original_publication_year
  avg_rating REAL NOT NULL,          -- crawl rating_value, else books.csv average_rating
  ratings_count INTEGER NOT NULL,    -- crawl ratings_count, else books.csv
  pages INTEGER,                     -- only when crawl num_pages is an int (some rows hold a format string)
  genres TEXT NOT NULL,              -- JSON list, crawl genres without format labels, max 6
  tags TEXT NOT NULL,                -- JSON list, top 8 tags by count after IGNORE + regex filter from prep.py
  description TEXT NOT NULL,         -- whitespace collapsed, "" when missing
  crawled INTEGER NOT NULL           -- 1 when the crawl has a title
);
CREATE TABLE IF NOT EXISTS users (
  id INTEGER PRIMARY KEY,            -- Goodbooks user_id; new accounts later get ids above the max
  name TEXT
);
CREATE TABLE IF NOT EXISTS readers (
  user_id INTEGER PRIMARY KEY REFERENCES users(id),
  name_key TEXT NOT NULL UNIQUE,
  genres TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS ratings (
  user_id INTEGER NOT NULL REFERENCES users(id),
  book_id INTEGER NOT NULL REFERENCES books(id),
  rating INTEGER NOT NULL CHECK (rating BETWEEN 1 AND 5)
);
CREATE TABLE IF NOT EXISTS runs (
  run_id TEXT PRIMARY KEY, user_id INTEGER, stream TEXT, input_json TEXT,
  flags_json TEXT, feedback_version INTEGER, status TEXT,
  ms INTEGER, llm_calls INTEGER, tokens_in INTEGER, tokens_out INTEGER, started_at TEXT
);
CREATE TABLE IF NOT EXISTS run_steps (
  run_id TEXT, seq INTEGER, step TEXT, kind TEXT, agent TEXT,
  prompt_version TEXT, input_json TEXT, output_json TEXT,
  status TEXT, ms INTEGER, tokens_in INTEGER, tokens_out INTEGER, error TEXT,
  PRIMARY KEY (run_id, seq)
);
CREATE TABLE IF NOT EXISTS run_events (
  run_id TEXT, seq INTEGER, type TEXT, t_ms INTEGER, payload_json TEXT,
  PRIMARY KEY (run_id, seq)
);
CREATE TABLE IF NOT EXISTS profiles (
  user_id INTEGER PRIMARY KEY, profile_json TEXT NOT NULL, kind TEXT NOT NULL,
  history_hash TEXT NOT NULL, feedback_version INTEGER NOT NULL, updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS feedback_events (
  id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL, book_id INTEGER NOT NULL,
  kind TEXT NOT NULL CHECK (kind IN ('rating', 'not_for_me')),
  rating INTEGER, reason TEXT, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS snapshots (
  user_id INTEGER NOT NULL, stream TEXT NOT NULL, feedback_version INTEGER NOT NULL,
  run_id TEXT NOT NULL, output_json TEXT NOT NULL, created_at TEXT NOT NULL,
  PRIMARY KEY (user_id, stream, feedback_version)
);
"""
# Kept apart so build() can create it after the bulk insert.
RATINGS_INDEX = "CREATE UNIQUE INDEX IF NOT EXISTS ratings_user_book ON ratings(user_id, book_id);"
SCHEMA = TABLES + RATINGS_INDEX

IGNORE = {
    "to-read", "currently-reading", "favorites", "favourites", "books-i-own", "owned", "owned-books",
    "default", "audiobook", "audiobooks", "audio", "ebook", "ebooks", "kindle", "library", "my-books",
    "i-own", "read-in-2015", "read-in-2016", "read-in-2017", "wish-list", "all-time-favorites",
}
TAG_RE = re.compile(r"^[a-zA-Z0-9\s\-]+$")


def _json(o) -> str:
    return json.dumps(o, ensure_ascii=False)


def _unesc(s: str) -> str:
    """The crawl is HTML-escaped up to twice."""
    return html.unescape(html.unescape(s))


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect(path: Path | str) -> sqlite3.Connection:
    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys=ON")
    con.execute("PRAGMA journal_mode=WAL")
    con.executescript(SCHEMA)
    return con


def _csv_rows(path: Path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = csv.reader(f)
        next(rows)
        yield from rows


def _top_tags(repo: Path) -> dict[str, list[str]]:
    """goodreads_book_id -> top 8 tag names by count."""
    names = {tid: name for tid, name in _csv_rows(repo / "data/tags.csv")
             if name not in IGNORE and TAG_RE.match(name)}
    counts: dict[str, dict[str, int]] = {}
    for gid, tid, n in _csv_rows(repo / "data/book_tags.csv"):
        if tid in names:
            c = counts.setdefault(gid, {})
            c[names[tid]] = max(c.get(names[tid], 0), int(n))  # a few (book, tag) pairs repeat in the file
    return {gid: sorted(c, key=lambda t: (-c[t], t))[:8] for gid, c in counts.items()}


def page_count(record: dict) -> int | None:
    fmt = str(record.get("book_format", "")).lower()
    value = record.get("num_pages")
    if "audio" in fmt or "mp3" in fmt or type(value) is not int or value <= 0:
        return None
    return value


def _book_rows(repo: Path):
    with open(repo / "data/books.csv", newline="", encoding="utf-8") as f:
        fallback = {int(r["book_id"]): r for r in csv.DictReader(f)}
    tags = _top_tags(repo)
    with open(repo / "books_mapped.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            c = fallback[r["book_id"]]
            year = c["original_publication_year"]
            yield (
                r["book_id"],
                int(c["goodreads_book_id"]),
                _unesc(r.get("title") or c["title"]),
                ", ".join(" ".join(_unesc(a).split()) for a in (r.get("authors") or [c["authors"]])),
                int(float(year)) if year else None,
                r.get("rating_value") or float(c["average_rating"]),
                r.get("ratings_count") or int(c["ratings_count"]),
                page_count(r),
                _json([g for g in (r.get("genres") or []) if g.strip().lower() not in {"...more", "audiobook", "audiobooks", ""}][:6]),
                _json(tags.get(c["goodreads_book_id"], [])),
                " ".join((r.get("description") or "").split()),
                int(bool(r.get("title"))),
            )


def build(repo: Path, db_path: Path) -> dict:
    """Load the Goodbooks files into a new DB at db_path."""
    t0 = time.perf_counter()
    repo, db_path = Path(repo), Path(db_path)
    if db_path.exists():
        raise FileExistsError(db_path)  # a rebuild would wipe run history; the caller deletes on purpose
    tmp = db_path.with_name(db_path.name + ".tmp")
    tmp.unlink(missing_ok=True)
    con = sqlite3.connect(tmp)
    try:
        con.executescript(TABLES)
        con.execute("PRAGMA synchronous=OFF")
        with con:
            con.executemany("INSERT INTO books VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", _book_rows(repo))
            # csv strings become integers through the INTEGER column affinity
            con.executemany("INSERT INTO ratings VALUES (?, ?, ?)", _csv_rows(repo / "data/ratings.csv"))
            con.execute("INSERT INTO users(id) SELECT DISTINCT user_id FROM ratings ORDER BY user_id")
            con.execute(RATINGS_INDEX)
        stats = {t: con.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in ("books", "users", "ratings")}
    finally:
        con.close()
    tmp.rename(db_path)
    return {**stats, "seconds": round(time.perf_counter() - t0, 1)}


def history(con: sqlite3.Connection, user_id: int) -> list[dict]:
    rows = con.execute(
        "SELECT r.book_id, r.rating, b.title, b.authors, b.genres, b.crawled FROM ratings r"
        " JOIN books b ON b.id = r.book_id WHERE r.user_id = ? ORDER BY r.rating DESC, r.book_id",
        (user_id,))
    return [{"book_id": r["book_id"], "rating": r["rating"], "title": r["title"], "authors": r["authors"],
             "genres": json.loads(r["genres"]), "crawled": bool(r["crawled"])} for r in rows]


def history_text(con: sqlite3.Connection, user_id: int) -> str:
    h = history(con, user_id)
    mean = sum(r["rating"] for r in h) / len(h) if h else 0
    lines = [f"Reader #{user_id} ({len(h)} ratings, mean {mean:.2f}). Format: rating | title | authors | genres"]
    lines += [f"{r['rating']} | {r['title']} | {r['authors']} | {', '.join(r['genres']) or '(no genres crawled)'}"
              for r in h]
    return "\n".join(lines)


def catalog(con: sqlite3.Connection) -> dict[int, dict]:
    rows = con.execute("SELECT id, title, authors, year, avg_rating, ratings_count, genres, tags FROM books")
    return {r["id"]: {"title": r["title"], "authors": r["authors"], "year": r["year"], "avg_rating": r["avg_rating"],
                      "ratings_count": r["ratings_count"], "genres": json.loads(r["genres"]),
                      "tags": json.loads(r["tags"])} for r in rows}


def _vocab(con: sqlite3.Connection, column: str, min_books: int) -> list[tuple[str, int]]:
    rows = con.execute(
        f"SELECT j.value, count(DISTINCT b.id) n FROM books b, json_each(b.{column}) j"
        " GROUP BY j.value HAVING n >= ? ORDER BY n DESC, j.value", (min_books,))
    return [(r[0], r[1]) for r in rows]


def genre_vocab(con: sqlite3.Connection) -> list[tuple[str, int]]:
    return _vocab(con, "genres", 1)


def tag_vocab(con: sqlite3.Connection, min_books: int = 10) -> list[tuple[str, int]]:
    return _vocab(con, "tags", min_books)


def norm_title(title: str) -> str:
    t = re.sub(r"\s*\([^)]*\)\s*$", "", title.lower())
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", t).split())


def find_book(con: sqlite3.Connection, title: str, author: str) -> int | None:
    """Catalog id with the same normalized title whose authors contain the last word of `author`."""
    key = norm_title(title)
    last = author.split()[-1].lower() if author.split() else ""
    rows = con.execute("SELECT id, title, authors FROM books ORDER BY id")
    return next((r["id"] for r in rows if norm_title(r["title"]) == key and last in r["authors"].lower()), None)


COMPONENTS = ("ui", "api", "controller", "tools", "profiler", "planner", "verifier", "critic", "webscout",
              "openai", "sqlite")
STEP_STATUS = ("ok", "fallback", "skipped", "error")
_AGENTS = ("profiler", "planner", "verifier", "critic", "webscout")
# Allowed component-to-component edges of the HLD diagram.
HLD_EDGES = ({("ui", "api"), ("api", "controller"), ("tools", "sqlite")}
             | {("controller", c) for c in COMPONENTS if c not in ("ui", "api", "controller", "openai")}
             | {(c, "openai") for c in _AGENTS})


class Trace:
    """One run: writes the runs row, run_steps rows and run_events as they happen."""

    # Commit after every write so a second connection (UI) sees steps live.
    def __init__(self, con: sqlite3.Connection, user_id: int, stream: str, *, input: dict, flags: dict,
                 feedback_version: int, run_id: str | None = None):
        self.con, self.stream = con, stream
        self.run_id = run_id or uuid.uuid4().hex
        self._t0 = time.perf_counter()
        self._seq = 0                        # next run_events seq
        self._steps: dict[str, dict] = {}    # step name -> state, in start order
        self.llm_calls = 0
        con.execute("INSERT INTO runs VALUES (?, ?, ?, ?, ?, ?, 'running', NULL, 0, 0, 0, ?)",
                    (self.run_id, user_id, stream, _json(input), _json(flags), feedback_version, _now()))
        con.commit()
        self._event("run_started", {"stream": stream, "user_id": user_id, "flags": flags})
        self.edge("ui", "api", stream)
        self.edge("api", "controller", stream)

    def _ms(self) -> int:
        return round((time.perf_counter() - self._t0) * 1000)

    def _event(self, type: str, payload: dict) -> None:
        self.con.execute("INSERT INTO run_events VALUES (?, ?, ?, ?, ?)",
                         (self.run_id, self._seq, type, self._ms(), _json(payload)))
        self._seq += 1
        self.con.commit()

    def edge(self, src: str, dst: str, label: str = "") -> None:
        self._event("edge", {"from": src, "to": dst, "label": label})

    def start(self, step: str, kind: Literal["code", "llm", "tool"], *, component: str, agent: str | None = None,
              from_steps: list[str] | None = None, prompt_version: str | None = None,
              input: dict | None = None) -> int:
        """Record a step start and its HLD edges; returns the step's run_steps seq."""
        if component not in COMPONENTS:
            raise ValueError(f"unknown component {component!r}")
        if kind not in ("code", "llm", "tool"):
            raise ValueError(f"unknown kind {kind!r}")
        if step in self._steps:
            raise ValueError(f"step {step!r} already used in run {self.run_id}")
        hld = ([("controller", component)] * (component != "controller") + [(component, "openai")] * (kind == "llm")
               + [("tools", "sqlite")] * (component == "tools"))
        if bad := [e for e in hld if e not in HLD_EDGES]:
            raise ValueError(f"step {step!r}: edge {bad[0][0]}->{bad[0][1]} is not in the HLD")
        if from_steps is None:
            from_steps = list(self._steps)[-1:]
        seq = len(self._steps)
        self._steps[step] = {"seq": seq, "kind": kind, "agent": agent, "prompt_version": prompt_version,
                             "input": input, "t0": time.perf_counter()}
        self._event("step_started", {"step": step, "kind": kind, "agent": agent, "component": component,
                                     "from": from_steps})
        for src, dst in hld:
            self.edge(src, dst, step)
        return seq

    def finish(self, seq: int, *, status: str = "ok", output: dict | None = None, ms: int | None = None,
               tokens_in: int = 0, tokens_out: int = 0, calls: int = 0, error: str | None = None) -> None:
        """Record a step's run_steps row and its step_finished event."""
        if status not in STEP_STATUS:
            raise ValueError(f"unknown status {status!r}")
        name, s = next((n, s) for n, s in self._steps.items() if s["seq"] == seq)
        if ms is None:
            ms = round((time.perf_counter() - s["t0"]) * 1000)
        self.con.execute("INSERT INTO run_steps VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                         (self.run_id, seq, name, s["kind"], s["agent"], s["prompt_version"],
                          _json(s["input"]) if s["input"] is not None else None,
                          _json(output) if output is not None else None, status, ms, tokens_in, tokens_out, error))
        if s["kind"] == "llm":
            self.llm_calls += calls
            self.con.execute("UPDATE runs SET llm_calls = llm_calls + ?, tokens_in = tokens_in + ?,"
                             " tokens_out = tokens_out + ? WHERE run_id = ?",
                             (calls, tokens_in, tokens_out, self.run_id))
        self.con.commit()
        self._event("step_finished", {"step": name, "status": status, "ms": ms, "tokens_in": tokens_in,
                                      "tokens_out": tokens_out})

    def end(self, status: Literal["ok", "fallback", "failed"], label: str = "") -> None:
        ms = self._ms()
        self.con.execute("UPDATE runs SET status = ?, ms = ? WHERE run_id = ?", (status, ms, self.run_id))
        self._event("run_finished", {"status": status, "label": label, "ms": ms, "llm_calls": self.llm_calls})


def events(con: sqlite3.Connection, run_id: str, after: int = -1) -> list[dict]:
    rows = con.execute("SELECT seq, type, t_ms, payload_json FROM run_events WHERE run_id = ? AND seq > ?"
                       " ORDER BY seq", (run_id, after))
    return [{"seq": r["seq"], "type": r["type"], "t_ms": r["t_ms"], "payload": json.loads(r["payload_json"])}
            for r in rows]


def check_events(evs: list[dict]) -> list[str]:
    """Contract violations of an event list; empty means valid."""
    errs: list[str] = []
    if not evs:
        return ["no events"]
    if evs[0]["type"] != "run_started":
        errs.append("first event is not run_started")
    finished = [e["seq"] for e in evs if e["type"] == "run_finished"]
    if len(finished) != 1 or evs[-1]["type"] != "run_finished":
        errs.append("need exactly one run_finished, last")
    open_steps: set[str] = set()
    started: set[str] = set()
    prev_t = 0
    for i, e in enumerate(evs):
        p, at = e["payload"], f"event {e['seq']}"
        if e["seq"] != i:
            errs.append(f"{at}: seq should be {i}")
        if e["t_ms"] < prev_t:
            errs.append(f"{at}: t_ms went backwards")
        prev_t = e["t_ms"]
        if e["type"] == "step_started":
            if p["component"] not in COMPONENTS:
                errs.append(f"{at}: unknown component {p['component']!r}")
            if p["kind"] not in ("code", "llm", "tool"):
                errs.append(f"{at}: unknown kind {p['kind']!r}")
            if p["step"] in started:
                errs.append(f"{at}: step {p['step']!r} started twice")
            errs += [f"{at}: from {n!r} not started" for n in p["from"] if n not in started]
            started.add(p["step"])
            open_steps.add(p["step"])
        elif e["type"] == "step_finished":
            if p["step"] not in open_steps:
                errs.append(f"{at}: step {p['step']!r} not open")
            open_steps.discard(p["step"])
            if p["status"] not in STEP_STATUS:
                errs.append(f"{at}: unknown status {p['status']!r}")
        elif e["type"] == "edge":
            a, b = p["from"], p["to"]
            if a in COMPONENTS and b in COMPONENTS:
                if (a, b) not in HLD_EDGES:
                    errs.append(f"{at}: edge {a}->{b} not in the HLD")
            elif not (a in started and b in started):
                errs.append(f"{at}: edge {a}->{b} joins unknown or mixed nodes")
        elif e["type"] == "run_finished":
            errs += [f"{at}: step {n!r} never finished" for n in sorted(open_steps)]
    return errs


def recent_runs(con: sqlite3.Connection, user_id: int, limit: int = 20) -> list[dict]:
    rows = con.execute("SELECT run_id, stream, status, started_at, ms, llm_calls FROM runs WHERE user_id = ?"
                       " ORDER BY rowid DESC LIMIT ?", (user_id, limit))
    return [dict(r) for r in rows]


def run_detail(con: sqlite3.Connection, run_id: str) -> dict | None:
    r = con.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
    if r is None:
        return None
    run = dict(r)
    run["input"], run["flags"] = json.loads(run.pop("input_json")), json.loads(run.pop("flags_json"))
    steps = [{"seq": s["seq"], "step": s["step"], "kind": s["kind"], "agent": s["agent"],
              "prompt_version": s["prompt_version"], "status": s["status"], "ms": s["ms"],
              "input": s["input_json"] and json.loads(s["input_json"]),
              "output": s["output_json"] and json.loads(s["output_json"]),
              "tokens_in": s["tokens_in"], "tokens_out": s["tokens_out"], "error": s["error"]}
             for s in con.execute("SELECT * FROM run_steps WHERE run_id = ? ORDER BY seq", (run_id,))]
    return {"run": run, "steps": steps, "output": steps[-1]["output"] if steps else None}


def cards(con: sqlite3.Connection, ids: Iterable[int]) -> dict[int, dict]:
    """BookCard fields by book id, description cut to 300 characters."""
    ids = list(ids)
    rows = con.execute(f"SELECT id, title, authors, genres, description FROM books WHERE id IN"
                       f" ({','.join('?' * len(ids))})", ids)
    return {r["id"]: {"book_id": r["id"], "title": r["title"], "authors": r["authors"],
                      "genres": json.loads(r["genres"]), "description": r["description"][:300]} for r in rows}


def history_hash(con: sqlite3.Connection, user_id: int) -> str:
    pairs = con.execute("SELECT book_id, rating FROM ratings WHERE user_id = ? ORDER BY book_id, rating",
                        (user_id,)).fetchall()
    return hashlib.sha256(json.dumps([tuple(p) for p in pairs]).encode()).hexdigest()


def feedback_version(con: sqlite3.Connection, user_id: int) -> int:
    return con.execute("SELECT count(*) FROM feedback_events WHERE user_id = ?", (user_id,)).fetchone()[0]


def get_profile(con: sqlite3.Connection, user_id: int) -> dict | None:
    r = con.execute("SELECT * FROM profiles WHERE user_id = ?", (user_id,)).fetchone()
    return r and {"profile": json.loads(r["profile_json"]), "kind": r["kind"], "history_hash": r["history_hash"],
                  "feedback_version": r["feedback_version"]}


def put_profile(con: sqlite3.Connection, user_id: int, profile: dict, kind: str) -> None:
    con.execute("INSERT OR REPLACE INTO profiles VALUES (?, ?, ?, ?, ?, ?)",
                (user_id, _json(profile), kind, history_hash(con, user_id), feedback_version(con, user_id), _now()))
    con.commit()


def add_feedback(con: sqlite3.Connection, user_id: int, book_id: int, kind: str, *, rating: int | None = None,
                 reason: str | None = None) -> int:
    """Record feedback (a rating also overwrites ratings) and return the new feedback_version."""
    with con:
        con.execute("INSERT INTO feedback_events (user_id, book_id, kind, rating, reason, created_at)"
                    " VALUES (?, ?, ?, ?, ?, ?)", (user_id, book_id, kind, rating, reason, _now()))
        if kind == "rating":
            con.execute("INSERT INTO ratings VALUES (?, ?, ?)"
                        " ON CONFLICT(user_id, book_id) DO UPDATE SET rating = excluded.rating",
                        (user_id, book_id, rating))
    return feedback_version(con, user_id)


def blocked_books(con: sqlite3.Connection, user_id: int) -> set[int]:
    return {r[0] for r in con.execute(
        "SELECT book_id FROM feedback_events WHERE user_id = ? AND kind = 'not_for_me'", (user_id,))}


def recent_feedback(con: sqlite3.Connection, user_id: int, n: int = 10) -> list[dict]:
    rows = con.execute("SELECT book_id, kind, rating, reason, created_at FROM feedback_events WHERE user_id = ?"
                       " ORDER BY id DESC LIMIT ?", (user_id, n))
    return [dict(r) for r in rows]


def put_snapshot(con: sqlite3.Connection, user_id: int, stream: str, feedback_version: int, run_id: str,
                 output: dict) -> None:
    con.execute("INSERT OR REPLACE INTO snapshots VALUES (?, ?, ?, ?, ?, ?)",
                (user_id, stream, feedback_version, run_id, _json(output), _now()))
    con.commit()


def get_snapshot(con: sqlite3.Connection, user_id: int, stream: str, feedback_version: int | None = None
                 ) -> dict | None:
    """Snapshot at `feedback_version`, or the latest one of the stream when None."""
    q, args = "SELECT * FROM snapshots WHERE user_id = ? AND stream = ?", [user_id, stream]
    if feedback_version is not None:
        q, args = q + " AND feedback_version = ?", args + [feedback_version]
    r = con.execute(q + " ORDER BY feedback_version DESC LIMIT 1", args).fetchone()
    return r and {"run_id": r["run_id"], "output": json.loads(r["output_json"]),
                  "feedback_version": r["feedback_version"], "created_at": r["created_at"]}
