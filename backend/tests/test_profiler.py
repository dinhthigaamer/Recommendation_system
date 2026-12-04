from conftest import FakeClient, parse_result

from bookrec.db import add_feedback, history, put_profile
from bookrec.profiler import RatedCard, build_input, check, code_profile, is_stale, run
from bookrec.schemas import Facet, ReaderProfile


def test_build_input_shapes(con):
    inp = build_input(con, 1)
    assert [c.rating for c in inp.top] == sorted((c.rating for c in inp.top), reverse=True)
    assert len(inp.top) == 6 and inp.low == [] and inp.old_profile is None   # all 6 books land in top
    assert "rating" in RatedCard.model_fields


def test_check_drops_evidence_outside_history():
    f = lambda i, ev: Facet(id=i, label=i, polarity="like", evidence_book_ids=ev)
    p = ReaderProfile(facets=[f("a", [2, 99]), f("b", [99])], anchors=[2, 99], summary="s")
    out, notes = check(p, {1, 2, 7})
    assert [(x.id, x.evidence_book_ids) for x in out.facets] == [("a", [2])] and out.anchors == [2]
    assert len(notes) == 4          # id 99 of a, id 99 of b, facet b, anchor 99


def test_code_profile_is_grounded(con):
    p = code_profile(con, 1)
    hist = {r["book_id"]: r for r in history(con, 1)}
    assert p.facets and len(p.facets) <= 8 and len(p.anchors) <= 5
    assert all(set(f.evidence_book_ids) <= set(hist) for f in p.facets)
    assert check(p, set(hist))[1] == []


def test_run_ok_and_no_client(con):
    prof = code_profile(con, 1)
    c = FakeClient(parse_result(prof))
    r = run(c, build_input(con, 1))
    assert r.status == "ok" and r.output == prof and c.calls[0]["text_format"] is ReaderProfile
    assert run(None, build_input(con, 1)).status == "no_client"


def test_is_stale(con):
    save = lambda: put_profile(con, 1, code_profile(con, 1).model_dump(), "llm")
    assert is_stale(con, 1)                                    # no profile yet
    save(); assert not is_stale(con, 1)
    add_feedback(con, 1, 3, "rating", rating=5)
    assert not is_stale(con, 1)                                # 1 new rating: hash changed but under 3
    add_feedback(con, 1, 4, "rating", rating=4); add_feedback(con, 1, 5, "rating", rating=4)
    assert is_stale(con, 1)                                    # 3 new feedback events
    save(); assert not is_stale(con, 1)
    add_feedback(con, 1, 9, "not_for_me", reason="off_taste")
    assert is_stale(con, 1)                                    # new not_for_me
    save(); con.execute("UPDATE profiles SET history_hash = 'other-db' WHERE user_id = 1")
    assert is_stale(con, 1)                                    # no new feedback, hash differs
