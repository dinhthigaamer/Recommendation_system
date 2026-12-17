import itertools

from fastapi.testclient import TestClient

from bookrec import config, db, llm, seed
from bookrec.api import create_app
from bookrec.db import connect
from tests.conftest import FakeClient
from tests.test_api import Inline, TEST_ADMIN_PW, fitted, login_admin


def test_everything_works_without_network(cluster_db, monkeypatch):
    monkeypatch.setattr(config, "DEMO_USERS", (1, 2))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    c = login_admin(TestClient(create_app(cluster_db, client=llm.client_or_none(), models=fitted(cluster_db),
                                         executor=Inline(), admin_password=TEST_ADMIN_PW)))
    c.post("/api/login", json={"user_id": 1})
    home = c.get("/api/home/1").json()["streams"]
    assert len(home["s1"]["payload"]["items"]) == len(home["s3"]["payload"]["items"]) == 10
    assert "hồ sơ đơn giản" in home["s1"]["payload"]["labels"]
    for q in seed.SAMPLE_QUERIES:  # Vietnamese queries must still return books
        rid = c.post("/api/runs", json={"user_id": 1, "stream": "search", "query": q}).json()["run_id"]
        assert len(c.get(f"/api/runs/{rid}").json()["output"]["items"]) == 10


def test_demo_replay_makes_zero_api_calls_and_replays_events(cluster_db):
    m = fitted(cluster_db)
    con = connect(cluster_db)
    seed.seed(con, m, client=None, users=(1,))
    con.close()
    boom = FakeClient()  # empty queue: any call raises
    c = login_admin(TestClient(create_app(cluster_db, client=boom, models=m, executor=Inline(), demo_replay=True,
                                         clock=itertools.count(0, 10**6).__next__, admin_password=TEST_ADMIN_PW)))
    c.post("/api/login", json={"user_id": 1})
    for s in ("s1", "s2", "s3"):
        rid = c.post("/api/runs", json={"user_id": 1, "stream": s}).json()["run_id"]
        evs = c.get(f"/api/runs/{rid}/events").json()
        assert evs["done"] and db.check_events(evs["events"]) == []
    rid = c.post("/api/runs", json={"user_id": 1, "stream": "search", "query": seed.SAMPLE_QUERIES[0]}).json()["run_id"]
    assert c.get(f"/api/runs/{rid}").json()["output"]["items"]
    assert boom.calls == [] and c.get("/api/home/1").json()["streams"]["s1"]["payload"]["items"]


def test_demo_replay_labels_every_stream_saved(cluster_db):
    m = fitted(cluster_db)
    con = connect(cluster_db)
    seed.seed(con, m, client=None, users=(1,))
    con.close()
    for replay, want in ((True, [True] * 3), (False, None)):
        c = login_admin(TestClient(create_app(cluster_db, client=None, models=m, executor=Inline(),
                                             demo_replay=replay, admin_password=TEST_ADMIN_PW)))
        c.post("/api/login", json={"user_id": 1})
        got = [c.get("/api/home/1").json()["streams"][s]["saved"] for s in ("s1", "s2", "s3")]
        if replay:
            assert got == want
        else:
            assert got[0] is False  # s1 keeps its current value
