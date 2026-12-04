from collections import Counter

import numpy as np
import pytest

from bookrec import config, evalh
from bookrec.db import Trace, connect, put_profile
from bookrec.evalh import (
    FUSED,
    coverage,
    disliked_rate,
    evaluate,
    genre_count,
    hit_at,
    length_groups,
    llm_users,
    load_users,
    make_eval_db,
    ndcg_at,
    paired_ci,
    pop_share,
    recall_at,
    report,
    tune_baselines,
)
from bookrec.ml import fit


def test_eval_db_holds_out_without_leakage(cluster_db, tmp_path):
    dst = tmp_path / "eval.db"
    src = connect(cluster_db)
    put_profile(src, 1, {"facets": [], "anchors": [], "summary": ""}, "code")
    Trace(src, 1, "s1", input={}, flags={}, feedback_version=0).end("ok")
    src.close()
    s = make_eval_db(cluster_db, dst, n_val=10, n_test=10, n_cold=5, frac=0.2, seed=1)
    assert (s["validation"], s["test"], s["cold"]) == (10, 10, 5)
    con = connect(dst)
    assert con.execute("SELECT count(*) FROM heldout h JOIN ratings r USING (user_id, book_id)").fetchone()[0] == 0
    cold = [u for (u,) in con.execute("SELECT DISTINCT user_id FROM heldout WHERE split = 'cold'")]
    assert all(con.execute("SELECT count(*) FROM ratings WHERE user_id = ?", (u,)).fetchone()[0] == 5 for u in cold)
    per_user = con.execute("SELECT count(*) FROM heldout WHERE split = 'validation' GROUP BY user_id").fetchall()
    assert {n for (n,) in per_user} == {3}                      # round(0.2 * 17)
    assert connect(cluster_db).execute("SELECT count(*) FROM ratings").fetchone()[0] == 680
    assert all(con.execute(f"SELECT count(*) FROM {t}").fetchone()[0] == 0
               for t in ("runs", "run_steps", "run_events", "profiles", "feedback_events", "snapshots"))


def test_eval_db_time_order_takes_last_rows(cluster_db, tmp_path):
    make_eval_db(cluster_db, tmp_path / "t.db", n_val=3, n_test=0, n_cold=0, order="time")
    con, src = connect(tmp_path / "t.db"), connect(cluster_db)
    for (u,) in con.execute("SELECT DISTINCT user_id FROM heldout").fetchall():
        last = {b for (b,) in src.execute(
            "SELECT book_id FROM ratings WHERE user_id = ? ORDER BY rowid DESC LIMIT 3", (u,))}
        assert {b for (b,) in con.execute("SELECT book_id FROM heldout WHERE user_id = ?", (u,))} == last


def test_eval_db_refuses_overwrite(cluster_db, tmp_path):
    (tmp_path / "x.db").touch()
    with pytest.raises(FileExistsError):
        make_eval_db(cluster_db, tmp_path / "x.db")


def test_metrics_edge_cases():
    assert ndcg_at([1, 2, 3], {1, 2, 3, 4, 5}, k=2) == pytest.approx(1.0)
    assert ndcg_at([9, 1], {1}, k=10) == pytest.approx(1 / np.log2(3))
    assert ndcg_at([], {1}) == 0.0 and recall_at([1, 2], {2, 7}, k=10) == 0.5
    assert coverage([[1, 2], [2, 3]], 10) == 0.3


def test_paired_ci_detects_shift():
    a = np.zeros(200); d, lo, hi = paired_ci(a, a + 0.1)
    assert d == pytest.approx(0.1) and lo == pytest.approx(0.1) and hi == pytest.approx(0.1)


def test_evaluate_on_cluster(cluster_db, tmp_path):
    make_eval_db(cluster_db, tmp_path / "e.db", n_val=20, n_test=0, n_cold=0, seed=3)
    con = connect(tmp_path / "e.db")
    con.execute("INSERT INTO heldout VALUES (999, 1, 2, 'validation')")    # no positive: skipped
    users = load_users(con, "validation")
    assert 999 not in users
    res = evaluate(fit(con, k=5), users, svd_ks=(5,), tune=True)
    arms = next(iter(res["groups"].values()))["arms"]
    assert set(arms) >= {"B1 popularity", "B2 user_cf", "B2 item_cf", "B3 svd@5", "B4 tfidf", "B5 rrf", "B5t rrf tuned"}
    assert "A1 item_mean" not in arms and "tau" not in res
    assert {"hit10", "pop_share", "genres", "disliked"} <= set(arms["B1 popularity"]) and "pool_recall30" in arms["B5 rrf"]
    assert arms["B5 rrf"]["ndcg10"] > arms["B1 popularity"]["ndcg10"]   # clusters make personal arms win
    assert all(0 <= v["ndcg10"] <= 1 for v in arms.values())
    assert sorted(res["groups"]) == ["long", "medium", "short"]
    assert "| B5 rrf |" in report(res)


def test_new_metrics():
    assert hit_at([1, 2], {2}) == 1.0 and hit_at([1, 2], {3}) == 0.0
    assert disliked_rate([1, 2, 3, 4], {2, 9}) == 0.25 and disliked_rate([], {2}) == 0.0
    pop = {b: 100 - b for b in range(1, 21)}                     # top 10% are books 1 and 2
    assert pop_share([[1, 2, 3, 4]], pop) == 0.5
    books = {1: {"genres": ["A", "B"]}, 2: {"genres": ["B"]}}
    assert genre_count([1, 2], books) == 2


def test_length_groups_and_llm_users_are_balanced_and_stable():
    users = {u: {"train": dict.fromkeys(range(u), 5), "pos": {0}, "neg": set()} for u in range(1, 31)}
    g = length_groups(users)
    assert Counter(g.values()) == {"short": 10, "medium": 10, "long": 10} and g[1] == "short" and g[30] == "long"
    picked = llm_users(users, n=9, seed=1)
    assert picked == llm_users(users, n=9, seed=1) == sorted(picked)
    assert Counter(g[u] for u in picked) == {"short": 3, "medium": 3, "long": 3}


def test_load_users_has_neg(cluster_db, tmp_path):
    make_eval_db(cluster_db, tmp_path / "e.db", n_val=10, n_test=0, n_cold=0, seed=1)
    con = connect(tmp_path / "e.db")
    users = load_users(con, "validation")
    assert all({"train", "pos", "neg"} <= set(x) and not x["pos"] & x["neg"] for x in users.values())


def test_tune_baselines_returns_params_table_and_weights(cluster_db, tmp_path):
    make_eval_db(cluster_db, tmp_path / "e.db", n_val=10, n_test=10, n_cold=0, seed=1)
    con = connect(tmp_path / "e.db")
    res = tune_baselines(con, load_users(con, "validation"),
                         grid={"k_neighbours_ucf": (25, 50), "svd_k": (5,), "rrf_k": (60, 10)})
    assert set(res["params"]) == {"k_neighbours_ucf", "svd_k", "rrf_k"} and res["params"]["svd_k"] == 5
    assert all({"param", "value", "ndcg10"} <= set(r) for r in res["table"]) and set(res["weights"]) == set(FUSED)


def test_evaluate_off_validation_reuses_config_weights(cluster_db, tmp_path, monkeypatch):
    make_eval_db(cluster_db, tmp_path / "e.db", n_val=0, n_test=10, n_cold=0, seed=1)
    con = connect(tmp_path / "e.db")
    fixed = {**dict.fromkeys(FUSED, 1.0), "popularity": 0.5}
    monkeypatch.setattr(config, "RRF_WEIGHTS", fixed)

    def boom(*a, **k):
        raise AssertionError("tune_rrf must not run off validation")
    monkeypatch.setattr(evalh, "tune_rrf", boom)
    res = evaluate(fit(con, k=5), load_users(con, "test"), svd_ks=(5,))
    assert res["weights"] == fixed and "validation" in report(res) and "tuned on this split" not in report(res)
