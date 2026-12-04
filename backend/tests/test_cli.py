import json
from functools import partial

from bookrec import evalh, ml
from bookrec.__main__ import main
from bookrec.db import Trace, connect


def test_build_then_show(mini_repo, tmp_path, capsys):
    path = tmp_path / "cli.db"
    main(["--db", str(path), "build-db", "--repo", str(mini_repo)])
    assert "'books': 12" in capsys.readouterr().out
    con = connect(path)
    t = Trace(con, 1, "s1", input={}, flags={}, feedback_version=0)
    t.finish(t.start("S0", "code", component="sqlite"), output={"ratings": 6})
    t.end("ok")
    con.close()
    main(["--db", str(path), "show", t.run_id])
    d = json.loads(capsys.readouterr().out)
    assert d["run"]["status"] == "ok" and d["steps"][0]["step"] == "S0"


def test_eval_db_then_eval(cluster_db, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(evalh, "make_eval_db", partial(evalh.make_eval_db, n_val=10, n_test=0, n_cold=10))
    monkeypatch.setattr(evalh, "SVD_KS", (5,))
    dst, out = tmp_path / "e.db", tmp_path / "out" / "cold.json"
    main(["eval-db", "--src", str(cluster_db), "--dst", str(dst)])
    assert "'cold': 10" in capsys.readouterr().out
    main(["--db", str(dst), "eval", "--split", "cold", "--limit", "5", "--out", str(out)])
    assert "| B5 rrf |" in capsys.readouterr().out
    res = json.loads(out.read_text())
    assert list(res["groups"]) == ["cold"] and res["groups"]["cold"]["n"] == 5


def test_eval_test_split_never_tunes(cluster_db, tmp_path, monkeypatch):
    monkeypatch.setattr(evalh, "make_eval_db", partial(evalh.make_eval_db, n_val=0, n_test=10, n_cold=0))
    monkeypatch.setattr(evalh, "SVD_KS", (5,))
    dst = tmp_path / "e.db"
    main(["eval-db", "--src", str(cluster_db), "--dst", str(dst)])

    def boom(*a, **k):
        raise AssertionError("tune_rrf must not run on the test split")
    monkeypatch.setattr(evalh, "tune_rrf", boom)
    main(["--db", str(dst), "eval", "--split", "test", "--out", str(tmp_path / "t.json")])
    assert "config.RRF_WEIGHTS" in json.loads((tmp_path / "t.json").read_text())["weights_source"]


def test_run_s3_and_demo_replay(cluster_db, capsys, monkeypatch):
    monkeypatch.setattr(ml, "fit", partial(ml.fit, k=5))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    main(["--db", str(cluster_db), "run", "s3", "1"])
    first = json.loads(capsys.readouterr().out)
    assert first["run"]["stream"] == "s3" and len(first["output"]["items"]) == 10
    monkeypatch.setenv("DEMO_REPLAY", "1")
    main(["--db", str(cluster_db), "run", "s3", "1"])
    assert json.loads(capsys.readouterr().out)["run"]["run_id"] == first["run"]["run_id"]
