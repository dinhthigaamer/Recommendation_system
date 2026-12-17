import pytest
from fastapi.testclient import TestClient

from bookrec import config, db, flow, ml, rank
from bookrec.api import create_app
from bookrec.db import connect
from tests.conftest import FakeClient

TEST_ADMIN_PW = "test-admin-pw"


class Inline:
    """Runs the job at once in the calling thread."""

    def submit(self, fn, *a, **kw):
        fn(*a, **kw)


class Never:
    """Records jobs without running them."""

    def __init__(self):
        self.jobs = []

    def submit(self, fn, *a, **kw):
        self.jobs.append(fn)


def fitted(cluster_db):
    con = connect(cluster_db)
    m = ml.fit(con, k=5)
    con.close()
    return m


def login_admin(client: TestClient, password: str = TEST_ADMIN_PW) -> TestClient:
    res = client.post("/api/admin/login", json={"password": password})
    assert res.status_code == 200, res.text
    return client


@pytest.fixture
def app_client(cluster_db, monkeypatch):
    monkeypatch.setattr(config, "DEMO_USERS", (1, 2))
    c = TestClient(create_app(cluster_db, client=None, models=fitted(cluster_db), executor=Inline(),
                              admin_password=TEST_ADMIN_PW))
    return login_admin(c)


def test_login_then_home_has_three_streams(app_client):
    assert [u["id"] for u in app_client.get("/api/users").json()] == [1, 2]
    assert set(app_client.post("/api/login", json={"user_id": 1}).json()["started"]) == {"s1", "s2", "s3"}
    home = app_client.get("/api/home/1").json()
    assert len(home["streams"]["s1"]["payload"]["items"]) == len(home["streams"]["s3"]["payload"]["items"]) == 10
    assert home["streams"]["s2"]["payload"]["items"] == [] and home["history"]
    assert app_client.post("/api/login", json={"user_id": 1}).json()["started"] == []


def test_run_detail_search_and_validation(app_client):
    rid = app_client.post("/api/runs", json={"user_id": 1, "stream": "search", "query": "dragon wizard"}).json()["run_id"]
    d = app_client.get(f"/api/runs/{rid}").json()
    assert d["run"]["stream"] == "search" and d["output"]["items"] and d["steps"][0]["step"] == "Q0"
    for body in ({"user_id": 1, "stream": "search", "query": " "}, {"user_id": 1, "stream": "search", "query": "x" * 501},
                 {"user_id": 1, "stream": "nope"}):
        assert app_client.post("/api/runs", json=body).status_code == 422
    assert app_client.post("/api/runs", json={"user_id": 999, "stream": "s3"}).status_code == 404
    assert app_client.get("/api/runs/missing").status_code == 404


def test_events_endpoint_pages_reports_done_and_lists_runs(app_client):
    rid = app_client.post("/api/runs", json={"user_id": 1, "stream": "s3"}).json()["run_id"]
    first = app_client.get(f"/api/runs/{rid}/events").json()
    assert first["done"] and db.check_events(first["events"]) == []
    assert (first["events"][0]["type"], first["events"][-1]["type"]) == ("run_started", "run_finished")
    rest = app_client.get(f"/api/runs/{rid}/events", params={"after": first["events"][3]["seq"]}).json()
    assert rest["events"] == first["events"][4:] and rest["done"]
    assert app_client.get("/api/runs/missing/events").status_code == 404
    runs = app_client.get("/api/users/1/runs").json()
    assert runs[0]["run_id"] == rid and runs[0]["stream"] == "s3"


def test_duplicate_run_returns_same_id_and_queued(cluster_db):
    ex = Never()
    c = login_admin(TestClient(create_app(cluster_db, client=None, models=fitted(cluster_db), executor=ex,
                                          admin_password=TEST_ADMIN_PW)))
    a = c.post("/api/runs", json={"user_id": 1, "stream": "s1"}).json()["run_id"]
    b = c.post("/api/runs", json={"user_id": 1, "stream": "s1"}).json()["run_id"]
    assert a == b and len(ex.jobs) == 1 and c.get(f"/api/runs/{a}").json()["run"]["status"] == "queued"
    assert c.get(f"/api/runs/{a}/events").json() == {"events": [], "done": False}


def test_failed_run_keeps_saved_snapshot(app_client, monkeypatch):
    app_client.post("/api/login", json={"user_id": 1})
    monkeypatch.setattr(rank, "default_pool", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")))
    rid = app_client.post("/api/runs", json={"user_id": 1, "stream": "s1"}).json()["run_id"]
    assert app_client.get(f"/api/runs/{rid}").json()["run"]["status"] == "failed"
    s1 = app_client.get("/api/home/1").json()["streams"]["s1"]
    assert s1["saved"] and s1["running"] is None and len(s1["payload"]["items"]) == 10


def test_feedback_endpoint(app_client):
    app_client.post("/api/login", json={"user_id": 1})
    b = app_client.get("/api/home/1").json()["streams"]["s1"]["payload"]["items"][0]["b"]
    out = app_client.post("/api/feedback", json={"user_id": 1, "book_id": b, "kind": "not_for_me", "reason": "off_taste"}).json()
    assert out == {"ok": True, "feedback_version": 1}
    s1 = app_client.get("/api/home/1").json()["streams"]["s1"]["payload"]
    assert b not in [x["b"] for x in s1["items"]]
    assert app_client.post("/api/feedback", json={"user_id": 1, "book_id": b, "kind": "rating"}).status_code == 422


def test_feedback_reports_success_when_s3_rerun_fails(app_client, monkeypatch):
    app_client.post("/api/login", json={"user_id": 1})
    b = app_client.get("/api/home/1").json()["streams"]["s1"]["payload"]["items"][0]["b"]
    monkeypatch.setattr(rank, "default_pool", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")))
    r = app_client.post("/api/feedback", json={"user_id": 1, "book_id": b, "kind": "not_for_me", "reason": "off_taste"})
    out = r.json()
    assert r.status_code == 200 and out == {"ok": True, "feedback_version": 1}
    s1 = app_client.get("/api/home/1").json()["streams"]["s1"]["payload"]
    assert b not in [x["b"] for x in s1["items"]]


def test_flag_run_keeps_default_snapshot(app_client):
    app_client.post("/api/login", json={"user_id": 1})
    before = app_client.get("/api/home/1").json()["streams"]["s3"]["payload"]["run_id"]
    rid = app_client.post("/api/runs", json={"user_id": 1, "stream": "s3", "flags": {"use_critic": False}}).json()["run_id"]
    assert rid != before and app_client.get("/api/home/1").json()["streams"]["s3"]["payload"]["run_id"] == before


def test_static_index_and_demo_replay_returns_saved_runs(cluster_db):
    c = TestClient(create_app(cluster_db, client=FakeClient(), models=fitted(cluster_db), executor=Inline(),
                              demo_replay=True, admin_password=TEST_ADMIN_PW))
    assert "<title>" in c.get("/").text
    login_admin(c)
    first = c.post("/api/runs", json={"user_id": 1, "stream": "s3"}).json()["run_id"]
    assert c.post("/api/runs", json={"user_id": 1, "stream": "s3"}).json()["run_id"] == first
    q = c.post("/api/runs", json={"user_id": 1, "stream": "search", "query": "dragon wizard"}).json()["run_id"]
    assert c.post("/api/runs", json={"user_id": 1, "stream": "search", "query": " Dragon Wizard "}).json()["run_id"] == q


def test_demo_replay_reveals_saved_events_over_time(cluster_db):
    m = fitted(cluster_db)
    con = connect(cluster_db)
    rid = flow.run_s3(con, m, 1)
    con.execute("UPDATE run_events SET t_ms = seq * 1000 WHERE run_id = ?", (rid,))
    con.commit()
    con.close()
    now = [100.0]

    def app():
        c = TestClient(create_app(cluster_db, client=None, models=m, executor=Inline(), demo_replay=True,
                                  clock=lambda: now[0], admin_password=TEST_ADMIN_PW))
        return login_admin(c)

    c = app()
    assert c.post("/api/runs", json={"user_id": 1, "stream": "s3"}).json()["run_id"] == rid
    got = c.get(f"/api/runs/{rid}/events").json()
    assert [e["seq"] for e in got["events"]] == [0] and not got["done"]
    now[0] += 2.5
    got = c.get(f"/api/runs/{rid}/events", params={"after": 0}).json()
    assert [e["seq"] for e in got["events"]] == [1, 2] and not got["done"]
    now[0] += 3600
    assert c.get(f"/api/runs/{rid}/events", params={"after": 2}).json()["done"]
    assert app().get(f"/api/runs/{rid}/events").json()["done"]  # not via POST: everything at once


class Later:
    """Keeps jobs so a test can run them at a chosen moment."""

    def __init__(self):
        self.jobs = []

    def submit(self, fn, *a, **kw):
        self.jobs.append((fn, a))


@pytest.mark.parametrize("path, patched", [("/api/runs/{}", "run_detail"), ("/api/runs/{}/events", "events")])
def test_poll_never_404s_a_run_that_finishes_mid_request(cluster_db, monkeypatch, path, patched):
    ex = Later()
    c = login_admin(TestClient(create_app(cluster_db, client=None, models=fitted(cluster_db), executor=ex,
                                          admin_password=TEST_ADMIN_PW)))
    rid = c.post("/api/runs", json={"user_id": 1, "stream": "s3"}).json()["run_id"]
    real = getattr(db, patched)

    def read_then_job_runs(*a, **kw):
        out = real(*a, **kw)  # the read still sees no row
        fn, args = ex.jobs.pop()
        fn(*args)
        return out

    monkeypatch.setattr(db, patched, read_then_job_runs)
    assert c.get(path.format(rid)).status_code == 200


def test_dedup_is_per_flags(cluster_db):
    ex = Never()
    c = login_admin(TestClient(create_app(cluster_db, client=None, models=fitted(cluster_db), executor=ex,
                                          admin_password=TEST_ADMIN_PW)))

    def post(flags):
        return c.post("/api/runs", json={"user_id": 1, "stream": "s1", "flags": flags}).json()["run_id"]

    a, b, d = post({"use_critic": False}), post({"use_critic": False}), post({})
    assert a == b and d != a and post({"use_critic": True}) == d and len(ex.jobs) == 2


def test_ui_contract_home_and_s1_run_keys(app_client):
    app_client.post("/api/login", json={"user_id": 1})
    home = app_client.get("/api/home/1").json()
    assert {"feedback_version", "streams", "history"} <= home.keys()
    assert {"book_id", "rating", "title", "authors", "genres"} <= home["history"][0].keys()
    for s in ("s1", "s2", "s3"):
        assert {"payload", "saved", "running"} <= home["streams"][s].keys()
    payload = home["streams"]["s1"]["payload"]
    assert {"run_id", "labels", "profile", "profile_kind", "items", "books"} <= payload.keys()
    assert {"b", "final", "rrf_norm", "fit", "reason", "matched_facets", "ranks"} <= payload["items"][0].keys()
    assert {"book_id", "title", "authors", "genres", "description"} <= payload["books"][str(payload["items"][0]["b"])].keys()
    d = app_client.get(f"/api/runs/{payload['run_id']}").json()
    assert {"run_id", "stream", "status", "ms", "llm_calls", "tokens_in", "tokens_out"} <= d["run"].keys()
    assert {"seq", "step", "kind", "agent", "status", "ms", "tokens_in", "tokens_out", "input", "output", "error"} <= d["steps"][0].keys()
    assert d["output"]["run_id"] == payload["run_id"]


def test_ui_contract_s2_payload_keys(app_client):
    app_client.post("/api/login", json={"user_id": 1})
    p = app_client.get("/api/home/1").json()["streams"]["s2"]["payload"]
    assert {"items", "labels", "queries", "dropped"} <= p.keys()


def test_ui_contract_search_run_keys(app_client):
    rid = app_client.post("/api/runs", json={"user_id": 1, "stream": "search", "query": "dragon wizard"}).json()["run_id"]
    out = app_client.get(f"/api/runs/{rid}").json()["output"]
    assert {"plan", "query", "labels", "items", "books"} <= out.keys() and out["query"] == "dragon wizard"
    assert {"must", "should", "avoid", "assumptions"} <= out["plan"].keys()
