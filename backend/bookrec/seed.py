"""Demo data: saved web finds, seeded runs for the sample readers, and a JSON export that import-demo reloads."""
import json
from datetime import date
from pathlib import Path

from bookrec import config, db, flow
from bookrec.db import Trace
from bookrec.schemas import Flags

SAMPLE_QUERIES = ("tiểu thuyết giả tưởng có rồng, không lãng mạn", "sách kinh điển ngắn dưới 300 trang")
WEBS_PATH = Path(__file__).resolve().parents[2] / "app_demo" / "pipeline" / "agent-data" / "webs.json"
SAVED_LABEL = "kết quả lưu sẵn"
TABLES = ("runs", "run_steps", "run_events", "snapshots", "profiles")


def import_webs(con, path: Path = WEBS_PATH) -> int:
    """Save each reader's verified web finds as an s2 snapshot unless one exists; returns readers imported."""
    n = 0
    for info in json.loads(Path(path).read_text(encoding="utf-8")):
        uid = info["reader_id"]
        old = db.get_snapshot(con, uid, "s2")
        if old and old["output"]["items"]:  # an empty snapshot from a keyless run does not count
            continue
        items = [{"find": {"title": b["title"], "author": b["author"], "year": b["year"], "url": b["source_url"],
                           "snippet": b["snippet"][:300], "matched_facet": ""}, "fit": None, "reason": b["why_vi"]}
                 for b in info["books"] if b["source_url"].startswith("https://")][:config.WEB_TOP]
        fv = db.feedback_version(con, uid)
        t = Trace(con, uid, "s2", input={"user_id": uid}, flags=Flags().model_dump(), feedback_version=fv)
        with flow.step(t, "W5", from_steps=[]) as box:
            box.status = "fallback"
            box.output = {"stream": "s2", "user_id": uid, "run_id": t.run_id, "feedback_version": fv,
                          "labels": [SAVED_LABEL], "profile": None, "profile_kind": None, "plan": None, "query": None,
                          "items": items, "reserve": [], "books": {},
                          "queries": [{"query": q["query"], "results_used": q["results_used"]}
                                      for q in info["queries"]],
                          "dropped": info["dropped"]}
            db.put_snapshot(con, uid, "s2", fv, t.run_id, box.output)
        t.end("fallback", SAVED_LABEL)
        n += 1
    return n


def seed(con, m, *, client, users=config.DEMO_USERS, today: date | None = None) -> dict:
    """Import saved web finds, then run s3, s1, s2 and the sample searches per user; returns run ids by user."""
    import_webs(con)
    out = {}
    for uid in users:
        runs = {"s3": flow.run_s3(con, m, uid, client=client, today=today),
                "s1": flow.run_s1(con, m, uid, client=client, today=today),
                "s2": flow.run_s2(con, None, uid, client=client, today=today)}
        runs["search"] = [flow.run_search(con, m, uid, client=client, query=q, today=today) for q in SAMPLE_QUERIES]
        out[uid] = runs
    return out


def _rows(con, sql: str, args) -> list[dict]:
    return [dict(r) for r in con.execute(sql, args)]


def export_seed(con, path: Path, users=config.DEMO_USERS) -> int:
    """Write the users' snapshot runs, latest sample search runs, steps, events, snapshots and profiles."""
    data = {t: [] for t in TABLES}
    for uid in users:
        data["snapshots"] += _rows(con, "SELECT * FROM snapshots WHERE user_id = ?", (uid,))
        data["profiles"] += _rows(con, "SELECT * FROM profiles WHERE user_id = ?", (uid,))
        ids = {s["run_id"] for s in data["snapshots"] if s["user_id"] == uid}
        for q in SAMPLE_QUERIES:  # latest ok/fallback run per sample query
            rid = flow.saved_run(con, uid, "search", query=q)
            if rid:
                ids.add(rid)
        for rid in sorted(ids):
            data["runs"] += _rows(con, "SELECT * FROM runs WHERE run_id = ?", (rid,))
            data["run_steps"] += _rows(con, "SELECT * FROM run_steps WHERE run_id = ? ORDER BY seq", (rid,))
            data["run_events"] += _rows(con, "SELECT * FROM run_events WHERE run_id = ? ORDER BY seq", (rid,))
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    return sum(map(len, data.values()))


def import_seed(con, path: Path) -> int:
    """Load an export, skipping rows that already exist; returns rows inserted."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    n = 0
    for t in TABLES:
        for row in data[t]:
            cols = ", ".join(row)
            n += con.execute(f"INSERT OR IGNORE INTO {t} ({cols}) VALUES ({', '.join('?' * len(row))})",
                             list(row.values())).rowcount
    con.commit()
    return n
