from contextlib import closing
from pathlib import Path
import shutil
import numpy as np
import pytest
from fastapi.testclient import TestClient

from bookrec import admin_auth, db, ml
from bookrec.api import create_app
from bookrec.live import Ranker
from bookrec.readers import Catalog


@pytest.fixture(scope="module")
def model():
    return Ranker(Path(__file__).resolve().parents[1] / "live_v3.npz")


@pytest.mark.parametrize("n,stage", [(0, "start"), (1, "content"), (4, "content"), (5, "early"),
                                     (19, "early"), (20, "full"), (51, "full")])
def test_policy(model, n, stage):
    ratings = {i + 1: i % 5 + 1 for i in range(n)}
    mode, w, parts, scores = model.score(99999, ratings)
    assert stage == mode and scores.shape == (10000,)
    assert np.all((scores >= 1) & (scores <= 5))
    top = model.ids[model.top(scores, set(ratings) | {56})]
    assert len(set(top)) == 10 and not set(top) & (set(ratings) | {56})
    if n >= 5:
        assert np.allclose(w @ parts, scores)


def test_one_vote_has_direction(model):
    low, high = [model.score(99999, {2: v})[-1] for v in (1, 5)]
    assert high[1] > low[1] and not np.allclose(high, low)
    assert not np.array_equal(model.top(low, {2}), model.top(high, {2}))


def test_manual_and_zero_history_guard(model):
    _, w, parts, s = model.score(2043, {3: 2, 6: 4}, override=[2, 0, 1, 1])
    assert np.allclose(w, [.5, 0, .25, .25]) and np.allclose(s, w @ parts)
    for bad in ([0, 0, 0, 0], [-1, 1, 0, 0], [1, 1, 1]):
        with pytest.raises(ValueError):
            model.score(2043, {3: 2}, override=bad)
    with pytest.raises(ValueError):
        model.score(2043, {}, override=[1, 1, 1, 1])


def test_profiles_persist(cluster_db):
    body = {"name": "Lan Lê", "genres": ["Mystery", "Fantasy", "Adventure"]}
    client = TestClient(create_app(cluster_db, models=object()))
    assert client.post("/api/readers", json=dict(body, genres=["Mystery"] * 3)).status_code == 422
    r = client.post("/api/readers", json=body)
    assert r.status_code == 201
    assert client.post("/api/readers", json=dict(body, name=" LAN lê ")).status_code == 409
    uid = r.json()["id"]
    with closing(db.connect(cluster_db)) as con:
        db.add_feedback(con, uid, 1, "rating", rating=4)
        db.add_feedback(con, uid, 1, "rating", rating=5)
    new = TestClient(create_app(cluster_db, models=object()))
    assert new.get("/api/readers").json()["readers"] == [dict(body, id=uid, n=1)]
    assert new.get(f"/api/readers/{uid}/history").json()[0]["rating"] == 5


def test_query_constraints():
    c = Catalog.__new__(Catalog)
    c.names = ["x"] * 4
    c.desc = ["dragon"] * 4
    c.pages = np.array([159, 300, 0, 255])
    c.genre = {"Mystery": np.ones(4, bool), "Romance": np.array([0, 0, 0, 1], bool)}
    assert c.search("Trinh thám dưới 300 trang, không lãng mạn")[0].tolist() == [True, False, False, False]
    assert not c.search("xyz123")[0].any()


def test_audio_length_is_not_pages():
    assert db.page_count({"book_format": "Audio CD", "num_pages": 11}) is None
    assert db.page_count({"book_format": "MP3 CD", "num_pages": 5}) is None
    assert db.page_count({"book_format": "Paperback", "num_pages": 75}) == 75


@pytest.fixture(scope="module")
def full_v4_base(tmp_path_factory):
    base = tmp_path_factory.mktemp("v4_full")
    repo_backend = Path(__file__).resolve().parents[1]
    repo_root = repo_backend.parent
    db_path = base / "bookrec.db"
    db.build(repo_root, db_path)
    with closing(db.connect(db_path)) as con:
        models = ml.fit(con, k=5)
    return base, db_path, repo_backend / "live_v3.npz", models


def _full_v4_client(tmp_path, full_v4_base, *, admin_password=None, ttl_s=3600.0, clock=None):
    _, base_db, npz_src, models = full_v4_base
    tmp_path.mkdir(parents=True, exist_ok=True)
    shutil.copy2(npz_src, tmp_path / "live_v3.npz")
    db_path = tmp_path / "bookrec.db"
    shutil.copy2(base_db, db_path)
    kw = {"models": models, "admin_password": admin_password, "admin_ttl_s": ttl_s}
    if clock is not None:
        kw["admin_clock"] = clock
    return TestClient(create_app(db_path, **kw))


def test_reader_live_schema_strip_and_grounded_reasons(tmp_path, full_v4_base):
    c = _full_v4_client(tmp_path, full_v4_base, admin_password="secret-pw")
    # Reader API forbids extra fields including weights: null or weights: [...]
    assert c.post("/api/live", json={"user_id": 2043, "weights": None}).status_code == 422
    assert c.post("/api/live", json={"user_id": 2043, "weights": [1, 1, 1, 1]}).status_code == 422

    # Create a fresh reader with 3 genres: must get immediate recs with grounded genre reasons & zero technical keys
    r = c.post("/api/readers", json={"name": "Minh Anh", "genres": ["Fantasy", "Mystery", "Adventure"]})
    assert r.status_code == 201
    uid = r.json()["id"]
    live = c.post("/api/live", json={"user_id": uid, "query": ""}).json()
    assert set(live.keys()) == {"items", "n", "genres", "filters"}
    assert live["n"] == 0 and len(live["items"]) == 10
    for item in live["items"]:
        assert set(item.keys()) == {"book_id", "title", "authors", "genres", "description", "pages", "reason", "filter_note"}
        assert "score" not in item and "parts" not in item and "penalty" not in item
        assert item["reason"]  # onboarding genre overlap or popular neutral fallback

    # Rate a book >=4 stars and verify reason cites real rated book (not a hidden book)
    first_bid = live["items"][0]["book_id"]
    first_title = live["items"][0]["title"]
    fb = c.post("/api/feedback", json={"user_id": uid, "book_id": first_bid, "kind": "rating", "rating": 5})
    assert fb.status_code == 200 and fb.json() == {"ok": True, "feedback_version": 1}

    # Edit same rating -> n stays 1
    fb2 = c.post("/api/feedback", json={"user_id": uid, "book_id": first_bid, "kind": "rating", "rating": 4})
    assert fb2.status_code == 200 and fb2.json()["feedback_version"] == 2
    after_edit = c.post("/api/live", json={"user_id": uid, "query": ""}).json()
    assert after_edit["n"] == 1

    # Hide a book -> disappears, n stays 1, never cited in reasons
    hide_bid = after_edit["items"][0]["book_id"]
    hide_title = after_edit["items"][0]["title"]
    fb3 = c.post("/api/feedback", json={"user_id": uid, "book_id": hide_bid, "kind": "not_for_me", "reason": "off_taste"})
    assert fb3.status_code == 200 and fb3.json()["feedback_version"] == 3
    after_hide = c.post("/api/live", json={"user_id": uid, "query": ""}).json()
    assert after_hide["n"] == 1 and hide_bid not in [x["book_id"] for x in after_hide["items"]]
    assert all(hide_title not in x["reason"] for x in after_hide["items"])
    assert any(first_title.split(" (")[0] in x["reason"] for x in after_hide["items"])

    # Search filter note is separated cleanly from long-term preference reason
    filtered = c.post("/api/live", json={"user_id": 2043, "query": "trinh thám dưới 300 trang không lãng mạn"}).json()
    assert filtered["filters"] and filtered["items"]
    assert all("Khớp điều kiện tìm kiếm" in x["filter_note"] for x in filtered["items"])


def test_admin_auth_and_live_parity(tmp_path, full_v4_base):
    # 1. When BOOKREC_ADMIN_PASSWORD is unset -> admin locked (403/302), reader routes still work
    locked = _full_v4_client(tmp_path / "locked", full_v4_base, admin_password="")
    assert locked.get("/").status_code == 200
    assert locked.post("/api/live", json={"user_id": 2043}).status_code == 200
    assert locked.get("/admin/login").status_code == 200
    assert locked.get("/admin/", follow_redirects=False).status_code == 302
    assert locked.get("/compare.html", follow_redirects=False).status_code == 302
    assert locked.get("/workflow/", follow_redirects=False).status_code == 302
    assert locked.post("/api/admin/live", json={"user_id": 2043}).status_code == 403
    assert locked.get("/api/ml-hybrid/2043").status_code == 403
    assert locked.post("/api/admin/login", json={"password": "x"}).status_code == 503

    # 2. When enabled -> unauthenticated blocked, login issues HttpOnly SameSite=Strict cookie, logout & expiry revoke
    now = [100.0]
    c = _full_v4_client(tmp_path / "auth", full_v4_base, admin_password="demo-pass-v4", ttl_s=60.0, clock=lambda: now[0])
    assert c.post("/api/admin/live", json={"user_id": 2043}).status_code == 401
    assert c.get("/api/home/2043").status_code == 401
    assert c.get("/api/ml-hybrid/2043").status_code == 401
    assert c.post("/api/login", json={"user_id": 2043}).status_code == 401
    assert c.post("/api/runs", json={"user_id": 2043, "stream": "s3"}).status_code == 401
    assert c.get("/api/users/2043/runs").status_code == 401
    assert c.get("/admin/", follow_redirects=False).status_code == 302
    assert c.get("/compare.html", follow_redirects=False).status_code == 302
    assert c.get("/workflow/", follow_redirects=False).status_code == 302
    assert c.get("/js/app.js").status_code == 401
    assert c.post("/api/admin/login", json={"password": "wrong"}).status_code == 401

    login_res = c.post("/api/admin/login", json={"password": "demo-pass-v4"})
    assert login_res.status_code == 200
    set_cookie = login_res.headers.get("set-cookie", "").lower()
    assert "httponly" in set_cookie and "samesite=strict" in set_cookie
    old_cookie = login_res.cookies.get(admin_auth.COOKIE_NAME)
    assert old_cookie

    assert c.get("/admin/").status_code == 200
    assert c.get("/compare.html").status_code == 200
    assert c.get("/workflow/").status_code == 200

    # Reader & Admin parity when weights=None
    reader_res = c.post("/api/live", json={"user_id": 2043, "query": ""}).json()
    admin_res = c.post("/api/admin/live", json={"user_id": 2043, "query": ""}).json()
    assert [x["book_id"] for x in reader_res["items"]] == [x["book_id"] for x in admin_res["items"]]
    assert admin_res["n"] == 92 and admin_res["items"][0]["book_id"] == 175
    assert abs(admin_res["items"][0]["score"] - 4.6081) < 0.001

    # Invalid admin weights rejected; custom weights do not mutate DB/reader/version
    for bad in ([0, 0, 0, 0], [-1, 1, 1, 1], [1, 1, 1]):
        assert c.post("/api/admin/live", json={"user_id": 2043, "weights": bad}).status_code == 422
    new_u = c.post("/api/readers", json={"name": "Zero Votes", "genres": ["Fantasy", "Mystery", "Adventure"]}).json()["id"]
    assert c.post("/api/admin/live", json={"user_id": new_u, "weights": [1, 1, 1, 1]}).status_code == 422

    trial = c.post("/api/admin/live", json={"user_id": 2043, "weights": [1, 3, 1, 0]}).json()
    assert trial["stage"] == "manual" and trial["version"] == admin_res["version"] and trial["n"] == 92
    reader_after = c.post("/api/live", json={"user_id": 2043, "query": ""}).json()
    assert [x["book_id"] for x in reader_after["items"]] == [x["book_id"] for x in reader_res["items"]]

    # Logout invalidates old cookie immediately
    assert c.post("/api/admin/logout").status_code == 200
    c.cookies.set(admin_auth.COOKIE_NAME, old_cookie)
    assert c.post("/api/admin/live", json={"user_id": 2043}).status_code == 401
    c.cookies.clear()

    # Session expiration invalidates cookie
    assert c.post("/api/admin/login", json={"password": "demo-pass-v4"}).status_code == 200
    assert c.post("/api/admin/live", json={"user_id": 2043}).status_code == 200
    now[0] += 61.0
    assert c.post("/api/admin/live", json={"user_id": 2043}).status_code == 401
