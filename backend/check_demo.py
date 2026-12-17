"""End-to-end local checks on a fresh temporary DB. No network or API key needed."""
from pathlib import Path
from tempfile import TemporaryDirectory
from contextlib import closing
import shutil
from fastapi.testclient import TestClient
from bookrec import config, db, seed, ml_hybrid
from bookrec.api import create_app


def main():
    here = Path(__file__).resolve().parent
    with TemporaryDirectory() as temp:
        path = Path(temp) / "bookrec.db"
        print(db.build(here.parent, path))
        cache = here / "ml_hybrid_cache.json"
        shutil.copy2(cache, path.parent / cache.name)
        data = ml_hybrid.load_cache(cache)
        with closing(db.connect(path)) as con:
            assert con.execute("SELECT count(*) FROM books WHERE genres LIKE '%Audiobook%'").fetchone()[0] == 0
            count = seed.import_seed(con, here / "demo_seed.json")
            assert count > 0 and seed.import_seed(con, here / "demo_seed.json") == 0
            for uid in config.DEMO_USERS:
                seen = {r[0] for r in con.execute("SELECT book_id FROM ratings WHERE user_id=?", (uid,))}
                for key in ("weighted", "stacking", "xgboost"):
                    rows = data["users"][str(uid)][key]
                    ids = {r["b"] for r in rows}
                    assert len(rows) == len(ids) == 30 and not ids & seen
                    assert all(1 <= r["score"] <= 5 for r in rows)
                    assert len(db.cards(con, sorted(ids))) == 30
        with TestClient(create_app(path, demo_replay=True, admin_password="check-demo-pw")) as client:
            assert client.get("/").status_code == 200
            assert client.get("/admin/", follow_redirects=False).status_code == 302
            assert client.get("/compare.html", follow_redirects=False).status_code == 302
            assert client.get("/workflow/", follow_redirects=False).status_code == 302
            assert client.get("/api/ml-hybrid/2043").status_code == 401
            assert client.post("/api/admin/login", json={"password": "check-demo-pw"}).status_code == 200

            for url in ("/", "/admin/", "/compare.html", "/workflow/", "/js/app.js", "/admin/js/admin.js"):
                assert client.get(url).status_code == 200, url
            assert [r["id"] for r in client.get("/api/users").json()] == list(config.DEMO_USERS)
            for uid in config.DEMO_USERS:
                res = client.post("/api/login", json={"user_id": uid})
                assert res.status_code == 200 and res.json()["started"] == []
                home = client.get(f"/api/home/{uid}").json()["streams"]
                assert len(home["s3"]["payload"]["items"]) == 10
                assert len(home["s2"]["payload"]["items"]) <= config.WEB_TOP
                mh = client.get(f"/api/ml-hybrid/{uid}").json()
                assert len(mh["streams"]) == 3 and all(len(v) == 10 for v in mh["streams"].values())
                for query in seed.SAMPLE_QUERIES:
                    rec = client.post("/api/runs", json={"stream": "search", "user_id": uid, "query": query})
                    assert rec.status_code == 202
                    assert client.get("/api/runs/" + rec.json()["run_id"]).json()["output"]["items"]
                print("OK", uid, "web", len(home["s2"]["payload"]["items"]))
            uid = 2043
            url = f"/api/ml-hybrid/{uid}"
            bid = client.get(url).json()["streams"]["weighted"][0]["b"]
            r = client.post("/api/feedback", json={"user_id": uid, "book_id": bid, "kind": "rating", "rating": 5})
            assert r.status_code == 200 and r.json()["ok"] is True
            streams = client.get(url).json()["streams"]
            assert all(len(v) == 10 and bid not in {x["b"] for x in v} for v in streams.values())
            assert client.get("/api/ml-hybrid/9999999").status_code == 404
            print("OK feedback, cache, missing user, auth guard, static UI, workflow, search replay")


if __name__ == "__main__":
    main()
