"""HTTP layer: reader & admin live recommendations, localhost admin auth, background runs, static UI."""
import logging
import re
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from pathlib import Path
from urllib.parse import quote

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from bookrec import admin_auth, config, db, flow, llm, ml, ml_hybrid
from bookrec.schemas import Flags

log = logging.getLogger("bookrec.api")
HOME_STREAMS = ("s1", "s2", "s3")
STATIC = Path(__file__).resolve().parent.parent.parent / "app_demo"

PUBLIC_PATHS = frozenset({
    "/",
    "/index.html",
    "/css/library.css",
    "/js/library.js",
    "/favicon.ico",
    "/admin/login",
    "/admin/login.html",
    "/admin/css/admin.css",
    "/api/users",
    "/api/readers",
    "/api/live",
    "/api/feedback",
    "/api/admin/session",
    "/api/admin/login",
    "/api/admin/logout",
})
PUBLIC_HISTORY_RE = re.compile(r"^/api/readers/\d+/history$")
ADMIN_PAGE_PATHS = frozenset({
    "/admin",
    "/admin/",
    "/admin/index.html",
    "/compare.html",
    "/compare",
    "/workflow",
    "/workflow/",
    "/workflow/index.html",
})


class Login(BaseModel):
    user_id: int


class RunReq(BaseModel):
    user_id: int
    stream: str
    flags: Flags | None = None
    query: str | None = None


class FeedbackReq(BaseModel):
    model_config = ConfigDict(extra="forbid")
    user_id: int
    book_id: int
    kind: str
    rating: int | None = None
    reason: str | None = None


class AdminLoginReq(BaseModel):
    model_config = ConfigDict(extra="forbid")
    password: str = Field(min_length=1, max_length=256)


def _is_public(path: str) -> bool:
    return path in PUBLIC_PATHS or bool(PUBLIC_HISTORY_RE.match(path))


def create_app(
    db_path: Path,
    *,
    client=None,
    models=None,
    executor=None,
    demo_replay: bool = False,
    clock: Callable[[], float] = time.monotonic,
    admin_password: str | None = None,
    admin_ttl_s: float = admin_auth.SESSION_TTL_S,
    admin_clock: Callable[[], float] = time.monotonic,
) -> FastAPI:
    """App over the DB at db_path. client=None means no LLM; demo_replay forces that and replays saved runs."""
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    client = None if demo_replay else client
    executor = executor or ThreadPoolExecutor(max_workers=4)
    if models is None:
        with closing(db.connect(db_path)) as con:
            models = ml.fit(con)
    ml_cache = ml_hybrid.load_cache(db_path.parent / "ml_hybrid_cache.json")
    auth = admin_auth.AdminAuth(admin_password, ttl_s=admin_ttl_s, clock=admin_clock)
    lock = threading.Lock()
    pending: dict[str, tuple[int, str, str]] = {}  # run_id -> (user_id, stream, flags key), until the job ends
    replay_t0: dict[str, float] = {}

    @app.middleware("http")
    async def guard_admin_routes(request: Request, call_next):
        path = request.url.path
        if _is_public(path) or auth.is_request_authenticated(request):
            return await call_next(request)
        if path.startswith("/api/"):
            status = 403 if not auth.enabled else 401
            detail = (
                "Khu vực thực nghiệm đang bị khóa (chưa cấu hình BOOKREC_ADMIN_PASSWORD)."
                if not auth.enabled
                else "Cần đăng nhập quản trị để truy cập."
            )
            return JSONResponse({"detail": detail}, status_code=status)
        accept = request.headers.get("accept", "")
        if path in ADMIN_PAGE_PATHS or "text/html" in accept:
            raw_target = path + (f"?{request.url.query}" if request.url.query else "")
            safe_target = admin_auth.safe_next_url(raw_target, "/admin/")
            return RedirectResponse(f"/admin/login?next={quote(safe_target, safe='/?=&')}", status_code=302)
        status = 403 if not auth.enabled else 401
        return JSONResponse({"detail": "Cần đăng nhập quản trị."}, status_code=status)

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

    @app.get("/api/admin/session")
    def admin_session(request: Request):
        return {"enabled": auth.enabled, "authenticated": auth.is_request_authenticated(request)}

    @app.post("/api/admin/login")
    def admin_login(body: AdminLoginReq):
        if not auth.enabled:
            raise HTTPException(503, "Khu vực thực nghiệm đang bị khóa vì chưa cấu hình BOOKREC_ADMIN_PASSWORD.")
        if not auth.verify_password(body.password):
            raise HTTPException(401, "Mật khẩu quản trị không đúng.")
        token = auth.create_session()
        resp = JSONResponse({"ok": True, "authenticated": True})
        resp.set_cookie(
            admin_auth.COOKIE_NAME,
            token,
            httponly=True,
            samesite="strict",
            path="/",
            max_age=int(admin_ttl_s),
        )
        return resp

    @app.post("/api/admin/logout")
    def admin_logout(request: Request):
        auth.revoke(request.cookies.get(admin_auth.COOKIE_NAME))
        resp = JSONResponse({"ok": True, "authenticated": False})
        resp.delete_cookie(admin_auth.COOKIE_NAME, path="/", samesite="strict")
        return resp

    @app.get("/admin/login")
    def admin_login_page():
        login_html = STATIC / "admin" / "login.html"
        if not login_html.is_file():
            raise HTTPException(404, "admin login page not found")
        return FileResponse(login_html)

    @app.get("/api/users")
    def users():
        with conn() as con:
            rows = con.execute(
                f"SELECT user_id AS id, COUNT(*) AS n, AVG(rating) AS mean FROM ratings"
                f" WHERE user_id IN ({','.join('?' * len(config.DEMO_USERS))}) GROUP BY user_id",
                config.DEMO_USERS,
            )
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

    @app.get("/api/ml-hybrid/{user_id}")
    def get_ml_hybrid(user_id: int):
        with conn() as con:
            need_user(con, user_id)
            return ml_hybrid.for_user(con, ml_cache, user_id)

    @app.get("/api/home/{user_id}")
    def home(user_id: int):
        with conn() as con:
            need_user(con, user_id)
            fv = db.feedback_version(con, user_id)
            streams = {}
            for s in HOME_STREAMS:
                snap = db.get_snapshot(con, user_id, s)
                last = con.execute(
                    "SELECT status FROM runs WHERE user_id = ? AND stream = ? ORDER BY rowid DESC LIMIT 1",
                    (user_id, s),
                ).fetchone()
                out = snap and snap["output"]
                saved = bool(snap) and (
                    demo_replay
                    or snap["feedback_version"] < fv
                    or "kết quả lưu sẵn" in out["labels"]
                    or (last is not None and last["status"] == "failed")
                )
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
                out = flow.on_feedback(
                    con,
                    models,
                    body.user_id,
                    body.book_id,
                    body.kind,
                    rating=body.rating,
                    reason=body.reason,
                )
                return {"ok": True, "feedback_version": out["feedback_version"]}
            except ValueError as e:
                raise HTTPException(422, str(e))
            except Exception:
                # F0 and F1 commit before the s3 rerun, so a failed feedback trace is the only real failure
                last = con.execute(
                    "SELECT status FROM runs WHERE user_id = ? AND stream = 'feedback' ORDER BY rowid DESC LIMIT 1",
                    (body.user_id,),
                ).fetchone()
                if last is None or last["status"] != "ok":
                    raise
                log.exception("s3 rerun after feedback failed for user %s", body.user_id)
                return {"ok": True, "feedback_version": db.feedback_version(con, body.user_id)}

    from bookrec import readers
    readers.register(app, db_path, conn, need_user)
    if STATIC.is_dir():
        app.mount("/", StaticFiles(directory=STATIC, html=True), name="ui")
    return app


def serve(db_path: Path, port: int) -> None:
    """Run the API on 127.0.0.1 only."""
    import os

    import uvicorn

    app = create_app(db_path, client=llm.client_or_none(), demo_replay=os.environ.get("DEMO_REPLAY") == "1")
    uvicorn.run(app, host="127.0.0.1", port=port)
