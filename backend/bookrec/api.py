"""HTTP layer: background stream runs, run detail, events polled by the Agent Workflow view, static UI."""
import logging
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from bookrec import config, db, flow, llm, ml
from bookrec.schemas import Flags

log = logging.getLogger("bookrec.api")
HOME_STREAMS = ("s1", "s2", "s3")
STATIC = Path(__file__).resolve().parent.parent.parent / "app_demo"


class Login(BaseModel):
    user_id: int


class RunReq(BaseModel):
    user_id: int
    stream: str
    flags: Flags | None = None
    query: str | None = None


class FeedbackReq(BaseModel):
    user_id: int
    book_id: int
    kind: str
    rating: int | None = None
    reason: str | None = None


def create_app(db_path: Path, *, client=None, models=None, executor=None, demo_replay: bool = False,
               clock: Callable[[], float] = time.monotonic) -> FastAPI:
    """App over the DB at db_path. client=None means no LLM; demo_replay forces that and replays saved runs."""
    app = FastAPI()
    client = None if demo_replay else client
    executor = executor or ThreadPoolExecutor(max_workers=4)
    if models is None:
        with closing(db.connect(db_path)) as con:
            models = ml.fit(con)
    lock = threading.Lock()
    pending: dict[str, tuple[int, str, str]] = {}  # run_id -> (user_id, stream, flags key), until the job ends
    replay_t0: dict[str, float] = {}

    @contextmanager
    def conn():
        with closing(db.connect(db_path)) as con:
            yield con

    def need_user(con, user_id: int) -> None:
        if con.execute("SELECT 1 FROM users WHERE id = ?", (user_id,)).fetchone() is None:
            raise HTTPException(404, f"unknown user {user_id}")

    def flags_key(flags: Flags | None) -> str:
        return (flags or Flags()).model_dump_json()

    def running(user_id: int, stream: str) -> str | None:
        """Active run with default flags: the one the home screen waits for."""
        with lock:
            return next((r for r, k in pending.items() if k == (user_id, stream, flags_key(None))), None)

    def job(run_id: str, user_id: int, stream: str, flags: Flags | None, query: str | None) -> None:
        try:
            with conn() as con:
                flow.STREAMS[stream](con, models, user_id, client=client, flags=flags, query=query, run_id=run_id)
        except Exception:
            log.exception("run %s (%s, user %s) failed", run_id, stream, user_id)  # the flow already ended the trace
        finally:
            with lock:
                pending.pop(run_id, None)

    def start(user_id: int, stream: str, flags: Flags | None = None, query: str | None = None) -> tuple[str, bool]:
        """Run id and whether a new run began; a repeat of an active home-stream run returns the old id."""
        key = (user_id, stream, flags_key(flags))
        with lock:
            old = stream != "search" and next((r for r, k in pending.items() if k == key), None)
            if old:
                return old, False
            run_id = uuid.uuid4().hex
            pending[run_id] = key
        executor.submit(job, run_id, user_id, stream, flags, query)
        return run_id, True

    @app.get("/api/users")
    def users():
        with conn() as con:
            rows = con.execute(f"SELECT user_id AS id, COUNT(*) AS n, AVG(rating) AS mean FROM ratings"
                               f" WHERE user_id IN ({','.join('?' * len(config.DEMO_USERS))}) GROUP BY user_id",
                               config.DEMO_USERS)
            by_id = {r["id"]: dict(r) for r in rows}
        return [by_id[u] for u in config.DEMO_USERS if u in by_id]

    @app.post("/api/login")
    def login(body: Login):
        with conn() as con:
            need_user(con, body.user_id)
            fv = db.feedback_version(con, body.user_id)
            todo = [s for s in HOME_STREAMS if db.get_snapshot(con, body.user_id, s, fv) is None]
        started = [s for s in todo if start(body.user_id, s)[1]]
        return {"feedback_version": fv, "started": started}

    @app.get("/api/home/{user_id}")
    def home(user_id: int):
        with conn() as con:
            need_user(con, user_id)
            fv = db.feedback_version(con, user_id)
            streams = {}
            for s in HOME_STREAMS:
                snap = db.get_snapshot(con, user_id, s)
                last = con.execute("SELECT status FROM runs WHERE user_id = ? AND stream = ? ORDER BY rowid DESC"
                                   " LIMIT 1", (user_id, s)).fetchone()
                out = snap and snap["output"]
                saved = bool(snap) and (demo_replay or snap["feedback_version"] < fv or "kết quả lưu sẵn" in out["labels"]
                                        or (last is not None and last["status"] == "failed"))
                streams[s] = {"payload": out, "saved": saved, "running": running(user_id, s)}
            return {"feedback_version": fv, "streams": streams, "history": db.history(con, user_id)}

    @app.post("/api/runs", status_code=202)
    def runs(body: RunReq):
        if body.stream not in flow.STREAMS:
            raise HTTPException(422, f"stream must be one of {list(flow.STREAMS)}")
        query = None
        if body.stream == "search":
            try:
                query = flow.check_query(body.query)
            except ValueError as e:
                raise HTTPException(422, str(e))
        with conn() as con:
            need_user(con, body.user_id)
            if demo_replay and (saved := flow.saved_run(con, body.user_id, body.stream, query=query)):
                replay_t0[saved] = clock()
                return {"run_id": saved}
        return {"run_id": start(body.user_id, body.stream, body.flags, query)[0]}

    def queued(run_id: str) -> bool:
        with lock:
            return run_id in pending

    @app.get("/api/runs/{run_id}")
    def run(run_id: str):
        was_pending = queued(run_id)  # before the read: the job commits its rows before leaving pending
        with conn() as con:
            d = db.run_detail(con, run_id)
        if d is None:
            if not was_pending:
                raise HTTPException(404, f"run {run_id} not found")
            return {"run": {"status": "queued"}, "steps": [], "output": None}
        return d

    @app.get("/api/runs/{run_id}/events")
    def run_events(run_id: str, after: int = -1):
        was_pending = queued(run_id)
        with conn() as con:
            evs = db.events(con, run_id)
        if not evs:
            if not was_pending:
                raise HTTPException(404, f"run {run_id} not found")
            return {"events": [], "done": False}
        finished = evs[-1]["type"] == "run_finished"
        if run_id in replay_t0:
            evs, all_shown = flow.replay_window(evs, (clock() - replay_t0[run_id]) * 1000)
            finished = finished and all_shown
        return {"events": [e for e in evs if e["seq"] > after], "done": finished}

    @app.get("/api/users/{user_id}/runs")
    def user_runs(user_id: int, limit: int = 20):
        with conn() as con:
            return db.recent_runs(con, user_id, limit)

    @app.post("/api/feedback")
    def feedback(body: FeedbackReq):
        with conn() as con:
            need_user(con, body.user_id)
            try:
                return flow.on_feedback(con, models, body.user_id, body.book_id, body.kind, rating=body.rating,
                                        reason=body.reason)
            except ValueError as e:
                raise HTTPException(422, str(e))
            except Exception:
                # F0 and F1 commit before the s3 rerun, so a failed feedback trace is the only real failure
                last = con.execute("SELECT status FROM runs WHERE user_id = ? AND stream = 'feedback'"
                                   " ORDER BY rowid DESC LIMIT 1", (body.user_id,)).fetchone()
                if last is None or last["status"] != "ok":
                    raise
                log.exception("s3 rerun after feedback failed for user %s", body.user_id)
                s3 = db.get_snapshot(con, body.user_id, "s3")
                s1 = db.get_snapshot(con, body.user_id, "s1")
                return {"feedback_version": db.feedback_version(con, body.user_id), "s1": s1 and s1["output"],
                        "s3": s3 and s3["output"], "s3_rerun_failed": True}

    if STATIC.is_dir():
        app.mount("/", StaticFiles(directory=STATIC, html=True), name="ui")
    return app


def serve(db_path: Path, port: int) -> None:
    """Run the API on 127.0.0.1 only: it has no auth."""
    import os

    import uvicorn

    app = create_app(db_path, client=llm.client_or_none(), demo_replay=os.environ.get("DEMO_REPLAY") == "1")
    uvicorn.run(app, host="127.0.0.1", port=port)
