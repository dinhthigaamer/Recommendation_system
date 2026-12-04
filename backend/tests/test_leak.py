from test_evalllm import eval_con, m  # noqa: F401  (fixtures)

from bookrec import db, profiler
from bookrec.evalh import load_users
from bookrec.evalllm import audit, run_arms


def test_audit_passes_on_clean_run(eval_con, m, tmp_path):  # noqa: F811
    users = load_users(eval_con, "validation")
    run_arms(eval_con, m, sorted(users)[:3], users, ["A0", "A2", "A3"], client=None, alpha=0.5,
             max_calls=0, checkpoint=tmp_path / "ck.json")
    res = audit(eval_con)
    assert all(res[k]["ok"] for k in ("1", "2", "3", "7", "8")) and 0 <= res["5"]["value"]["A0"] <= 1


def test_audit_catches_planted_leaks(eval_con, m):  # noqa: F811
    u, b = eval_con.execute("SELECT user_id, book_id FROM heldout LIMIT 1").fetchone()
    db.put_profile(eval_con, u, {"facets": [{"id": "f", "label": "x", "polarity": "like", "evidence_book_ids": [b]}],
                                 "anchors": [b], "summary": ""}, "llm")
    eval_con.execute("UPDATE profiles SET history_hash = 'stale' WHERE user_id = ?", (u,))
    res = audit(eval_con)
    assert not res["1"]["ok"] and not res["8"]["ok"]


def test_stale_profile_is_not_reused_in_eval_db(eval_con, m):  # noqa: F811
    u = next(iter(load_users(eval_con, "validation")))
    db.put_profile(eval_con, u, {"facets": [], "anchors": [], "summary": "cũ"}, "llm")
    eval_con.execute("UPDATE profiles SET history_hash = 'from-live-db' WHERE user_id = ?", (u,))
    assert profiler.is_stale(eval_con, u)

