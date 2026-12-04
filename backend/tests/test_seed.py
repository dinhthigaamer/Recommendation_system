import json

from bookrec import db, ml, seed
from bookrec.db import connect

WEBS = [{"reader_id": 1, "queries": [{"query": "new fantasy 2025", "purpose_vi": "x", "results_used": 1}],
         "dropped": ["Old One: quá cũ"],
         "books": [{"title": f"Book {i}", "author": "A", "year": 2025, "why_vi": "Hợp gu.", "related_history": [],
                    "source_url": "https://example.com/" + str(i), "source_name": "Ex", "snippet": "q" * 400}
                   for i in range(6)] + [{"title": "Bad", "author": "A", "year": 2025, "why_vi": "x",
                                          "related_history": [], "source_url": "http://insecure", "source_name": "x",
                                          "snippet": "s"}]}]


def test_import_webs_makes_saved_s2_snapshot_once(cluster_con, tmp_path):
    path = tmp_path / "webs.json"
    path.write_text(json.dumps(WEBS), encoding="utf-8")
    assert seed.import_webs(cluster_con, path) == 1 and seed.import_webs(cluster_con, path) == 0
    out = db.get_snapshot(cluster_con, 1, "s2")["output"]
    assert [x["find"]["title"] for x in out["items"]] == [f"Book {i}" for i in range(5)]
    assert out["labels"] == ["kết quả lưu sẵn"] and len(out["items"][0]["find"]["snippet"]) == 300
    assert out["items"][0]["reason"] == "Hợp gu." and out["dropped"] == ["Old One: quá cũ"]
    assert db.check_events(db.events(cluster_con, db.get_snapshot(cluster_con, 1, "s2")["run_id"])) == []


def test_import_webs_replaces_empty_snapshot(cluster_con, tmp_path):
    db.put_snapshot(cluster_con, 1, "s2", 0, "r0", {"items": []})
    path = tmp_path / "webs.json"
    path.write_text(json.dumps(WEBS), encoding="utf-8")
    assert seed.import_webs(cluster_con, path) == 1
    assert len(db.get_snapshot(cluster_con, 1, "s2")["output"]["items"]) == 5


def test_seed_export_import_roundtrip(cluster_db, cluster_con, tmp_path):
    m = ml.fit(cluster_con, k=5)
    seed.seed(cluster_con, m, client=None, users=(1, 2))
    out = tmp_path / "demo_seed.json"
    assert seed.export_seed(cluster_con, out, users=(1, 2)) > 0
    fresh = connect(tmp_path / "fresh.db")
    fresh.executescript("INSERT INTO users(id) VALUES (1), (2)")
    n = seed.import_seed(fresh, out)
    assert n > 0 and seed.import_seed(fresh, out) == 0
    assert db.get_snapshot(fresh, 1, "s1") and db.get_snapshot(fresh, 2, "s3")
    assert fresh.execute("SELECT count(*) FROM runs WHERE stream = 'search' AND user_id = 1").fetchone()[0] == 2
    rid = db.get_snapshot(fresh, 1, "s1")["run_id"]
    assert db.check_events(db.events(fresh, rid)) == []
