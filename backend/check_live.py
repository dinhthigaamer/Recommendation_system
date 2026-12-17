"""Reproducible local smoke test and in-process HTTP timing. Source database is read-only."""
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import json
import shutil
import sqlite3
import statistics
import time
from fastapi.testclient import TestClient
from bookrec import config, db, seed
from bookrec.api import create_app

HERE = Path(__file__).resolve().parent


def measure(c):
    def post(url, **kw):
        res = c.post("/api/" + url, json=kw)
        assert res.is_success, res.text
        return res.json()

    def live(uid, **kw):
        return post("live", user_id=uid, **kw)

    def admin_live(uid, **kw):
        return post("admin/live", user_id=uid, **kw)

    def vote(uid, b, r):
        res = post("feedback", user_id=uid, book_id=b, kind="rating", rating=r)
        assert res.get("ok") is True
        return live(uid), admin_live(uid)

    # Verify reader /api/live works unauthenticated and admin endpoints are guarded
    assert c.post("/api/admin/live", json={"user_id": 2043}).status_code == 401
    assert c.post("/api/live", json={"user_id": 2043, "weights": None}).status_code == 422
    assert c.post("/api/admin/login", json={"password": "check-live-pw"}).status_code == 200

    tests = {}
    for uid in config.DEMO_USERS:
        reader_data = live(uid)
        admin_data = admin_live(uid)
        items = admin_data["items"]
        assert len(items) == 10 and admin_data["stage"] == ("early" if admin_data["n"] < 20 else "full")
        assert [x["book_id"] for x in reader_data["items"]] == [x["book_id"] for x in items]
        assert all("score" not in x and "parts" not in x for x in reader_data["items"])
        assert all(abs(sum(w * p for w, p in zip(admin_data["weights"], x["parts"])) - x["score"]) < 1e-5 for x in items)
        tests[uid] = [x["book_id"] for x in items]

    uid = 2043
    first = admin_live(uid)
    assert first["n"] == 92 and first["items"][0]["book_id"] == 175
    assert abs(first["items"][0]["score"] - 4.6081) < 0.001
    bid = first["items"][0]["book_id"]

    filters = live(uid, query="trinh thám dưới 300 trang không lãng mạn")["items"]
    assert filters and all(0 < x["pages"] < 300 and "Mystery" in x["genres"] and "Romance" not in x["genres"] for x in filters)
    assert not live(uid, query="zzzxxx999543")["items"]
    assert admin_live(uid, weights=[3, 1, 1, 0])["weights"] == [.6, .2, .2, 0.]
    assert c.post("/api/admin/live", json=dict(user_id=uid, weights=[0] * 4)).status_code == 422
    dragon = live(uid, query="tiểu thuyết giả tưởng có rồng, không lãng mạn")["items"]
    assert dragon and all("Fantasy" in x["genres"] and "Romance" not in x["genres"] for x in dragon)
    assert next(x for x in first["items"] if x["book_id"] == 175)["pages"] == 0

    reader_lat = []
    for _ in range(100):
        start = time.perf_counter()
        live(uid)
        reader_lat.append((time.perf_counter() - start) * 1000)

    admin_lat = []
    for _ in range(100):
        start = time.perf_counter()
        admin_live(uid)
        admin_lat.append((time.perf_counter() - start) * 1000)

    fb_lat = []
    groups = {}
    for rating in [1, 5] * 5:
        start = time.perf_counter()
        r_new, a_new = vote(uid, bid, rating)
        fb_lat.append((time.perf_counter() - start) * 1000)
        assert a_new["n"] == first["n"] + 1
        assert [x["book_id"] for x in r_new["items"]] == [x["book_id"] for x in a_new["items"]]
        assert bid not in [x["book_id"] for x in a_new["items"]]
        groups[rating] = a_new["items"]
    assert groups[1][0]["book_id"] == 7314 and groups[5][0]["book_id"] == 294

    profiles = []
    for j in range(2):
        r = post("readers", name="Test v4 " + str(time.time_ns()), genres=["Fantasy", "Adventure", "Mystery"])
        profiles.append(r["id"])
        new_uid = r["id"]
        assert c.post("/api/admin/live", json={"user_id": new_uid, "weights": [1, 1, 1, 1]}).status_code == 422
        new_adm = admin_live(new_uid)
        assert new_adm["stage"] == "start" and new_adm["items"][0]["overlap"]
        _, new_adm = vote(new_uid, 2, 1 if j == 0 else 5)
        assert new_adm["stage"] == "content"
        assert c.get(f"/api/readers/{new_uid}/history").json()[0]["rating"] == (1 if j == 0 else 5)
    head = [admin_live(u)["items"][0]["book_id"] for u in profiles]
    assert head[0] != head[1]
    hidden_bid = head[1]
    hidden_title = admin_live(profiles[1])["items"][0]["title"]
    post("feedback", user_id=profiles[1], book_id=hidden_bid, kind="not_for_me", reason="off_taste")
    dismissed_adm = admin_live(profiles[1])
    dismissed_rdr = live(profiles[1])
    assert dismissed_adm["hidden"] == 1 and hidden_bid not in [x["book_id"] for x in dismissed_adm["items"]]
    assert any(x["penalty"] > 0 for x in dismissed_adm["items"])
    assert all(hidden_title not in x["reason"] for x in dismissed_rdr["items"])

    def timing(arr):
        return dict(n=len(arr), mean_ms=statistics.mean(arr), median_ms=statistics.median(arr),
                    max_ms=max(arr), samples_ms=arr)

    return dict(
        demo=tests,
        initial=first,
        feedback=groups,
        new_profiles_top1=head,
        live=timing(reader_lat),
        admin_live=timing(admin_lat),
        feedback_then_live=timing(fb_lat),
        query=filters,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=Path, default=HERE / "bookrec.db")
    parser.add_argument("--out", type=Path, default=HERE / "live_reproduced.json")
    args = parser.parse_args()
    with TemporaryDirectory() as folder:
        path = Path(folder) / "bookrec.db"
        for name in ["live_v3.npz", "ml_hybrid_cache.json"]:
            shutil.copy2(HERE / name, path.parent / name)
        if args.db.is_file():
            with closing(sqlite3.connect(args.db.as_uri() + "?mode=ro", uri=True)) as src, closing(sqlite3.connect(path)) as dst:
                src.backup(dst)
        else:
            db.build(HERE.parent, path)
            with closing(db.connect(path)) as con:
                seed.import_seed(con, HERE / "demo_seed.json")
        with TestClient(create_app(path, demo_replay=True, admin_password="check-live-pw")) as c:
            report = measure(c)
            args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            print(
                "OK",
                f"reader={report['live']['mean_ms']:.2f}ms",
                f"admin={report['admin_live']['mean_ms']:.2f}ms",
                f"fb+live={report['feedback_then_live']['mean_ms']:.2f}ms",
            )
