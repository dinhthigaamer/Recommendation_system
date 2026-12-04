import json
from types import SimpleNamespace

import pytest
from conftest import FakeClient, parse_result

from bookrec import db, flow, ml, profiler, rank
from bookrec.db import connect
from bookrec.evalh import load_users, make_eval_db
from bookrec.evalllm import ARMS, b6, report, run_arms, tune_alpha
from bookrec.schemas import BookCard


@pytest.fixture
def eval_con(cluster_db, tmp_path):
    make_eval_db(cluster_db, tmp_path / "e.db", n_val=10, n_test=10, n_cold=0, seed=1)
    c = connect(tmp_path / "e.db")
    yield c
    c.close()


@pytest.fixture
def m(eval_con):
    return ml.fit(eval_con, k=5)


def pool_cards(con, m, u):
    pool, _, _ = rank.default_pool(m, ml.user_ratings(con, u), user_id=u)
    cards = db.cards(con, [c["b"] for c in pool])
    return [BookCard(**cards[c["b"]]) for c in pool]


def top_cards(con, u):
    return profiler.build_input(con, u).top


def runs(con):
    return con.execute("SELECT count(*) FROM runs").fetchone()[0]


def test_b6_repairs_bad_ids_and_falls_back(eval_con, m):
    cards, top = pool_cards(eval_con, m, 1), top_cards(eval_con, 1)
    good = [c.book_id for c in cards][:10]
    client = FakeClient(parse_result(SimpleNamespace(book_ids=[good[1], good[1], 999] + good)))
    ranked = b6(eval_con, client, 1, top, cards)
    assert ranked[:2] == [good[1], good[0]] and len(ranked) == len(set(ranked)) == 10 and 999 not in ranked
    assert eval_con.execute("SELECT stream, llm_calls FROM runs").fetchall()[-1][:] == ("b6", 1)
    assert b6(eval_con, None, 1, top, cards) == good


def test_arms_never_see_heldout_and_a0_matches_classic(eval_con, m, tmp_path):
    users = load_users(eval_con, "validation")
    res = run_arms(eval_con, m, sorted(users)[:3], users, ["A0", "A3"], client=None, alpha=0.5,
                   max_calls=0, checkpoint=tmp_path / "ck.json")
    assert res["arms"]["A0"]["ndcg10"] == res["arms"]["A3"]["ndcg10"]
    held = {(u, b) for u, b in eval_con.execute("SELECT user_id, book_id FROM heldout")}
    rows = eval_con.execute("SELECT r.user_id, s.input_json FROM run_steps s JOIN runs r USING (run_id)"
                            " WHERE s.agent = 'Profiler'").fetchall()
    assert rows
    for u, inp in rows:
        assert not any(f'"book_id": {b},' in inp for uu, b in held if uu == u)


def test_checkpoint_resumes_without_rerunning(eval_con, m, tmp_path):
    users = load_users(eval_con, "validation")
    three, ck = sorted(users)[:3], tmp_path / "ck.json"
    kw = dict(client=None, alpha=0.5, max_calls=0, checkpoint=ck)
    run_arms(eval_con, m, three[:2], users, ["A0", "A3"], **kw)
    before = runs(eval_con)
    res = run_arms(eval_con, m, three, users, ["A0", "A3"], **kw)
    assert runs(eval_con) - before == 1 and res["arms"]["A3"]["n"] == 3 and not res["stopped"]
    assert set(json.loads(ck.read_text())["A3"]) == {str(u) for u in three}


def test_max_calls_stops_the_run(eval_con, m, tmp_path):
    users = load_users(eval_con, "validation")
    client = FakeClient(*[parse_result(None)] * 12)
    res = run_arms(eval_con, m, sorted(users)[:3], users, ["A2"], client=client, alpha=0.5,
                   max_calls=2, checkpoint=tmp_path / "ck.json")
    assert res["stopped"] and res["calls"] == 2 and res["arms"]["A2"]["n"] == 2 and len(client.calls) == 2


def test_tune_alpha_makes_no_extra_calls_and_prefers_smaller_on_ties(eval_con, m):
    users = load_users(eval_con, "validation")
    res = tune_alpha(eval_con, m, sorted(users)[:3], users, client=None)
    assert res["alpha"] == 0.0 and [r["alpha"] for r in res["table"]] == [0.0, 0.25, 0.5, 0.75, 1.0]


def test_tune_then_run_share_one_cap(eval_con, m, tmp_path):
    users = load_users(eval_con, "validation")
    ids, client = sorted(users)[:3], FakeClient(*[parse_result(None)] * 12)
    t = tune_alpha(eval_con, m, ids, users, client=client, max_calls=2)
    assert t["stopped"] and t["n"] == 1 and t["calls"] == 2
    res = run_arms(eval_con, m, ids, users, ["A2"], client=client, alpha=0.5, max_calls=2,
                   checkpoint=tmp_path / "ck.json", since=t["start"])
    assert res["stopped"] and res["calls"] == 2 and len(client.calls) == 2


def test_checkpoint_meta_mismatch_raises(eval_con, m, tmp_path):
    users = load_users(eval_con, "validation")
    kw = {"client": None, "max_calls": 0, "checkpoint": tmp_path / "ck.json"}
    run_arms(eval_con, m, sorted(users)[:1], users, ["A3"], alpha=0.5, **kw)
    with pytest.raises(ValueError, match="checkpoint"):
        run_arms(eval_con, m, sorted(users)[:1], users, ["A3"], alpha=0.25, **kw)


def test_verdict_only_for_defined_ablation_pairs(eval_con, m, tmp_path):
    users = load_users(eval_con, "validation")
    res = run_arms(eval_con, m, sorted(users)[:3], users, ["A0", "A1", "A2"], client=None, alpha=0.5,
                   max_calls=0, checkpoint=tmp_path / "ck.json")
    assert res["pairs"]["A1 -> A2"]["verdict"] is None and res["pairs"]["A0 -> A2"]["verdict"] is False
    out = report(res)
    assert "A1 -> A2" in out and "explained = lý do khớp phán quyết S4" in out
    assert "bật" not in [ln for ln in out.splitlines() if ln.startswith("A1 -> A2")][0]


def test_saved_profile_never_cites_heldout(eval_con, m):
    from bookrec.schemas import Facet, ReaderProfile
    users = load_users(eval_con, "validation")
    u = sorted(users)[0]
    held = next(iter(users[u]["pos"]))
    kept = next(iter(users[u]["train"]))
    prof = ReaderProfile(facets=[Facet(id="f1", label="x", polarity="like", evidence_book_ids=[held, kept])],
                         anchors=[held], summary="s")
    client = FakeClient(parse_result(prof), parse_result(None))
    flow.run_s1(eval_con, m, u, client=client, flags=ARMS["A3"])
    saved = db.get_profile(eval_con, u)["profile"]
    cited = {b for f in saved["facets"] for b in f["evidence_book_ids"]} | set(saved["anchors"])
    assert held not in cited and kept in cited
