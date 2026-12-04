import pytest

from bookrec.schemas import Verdict
from bookrec.score import explanation_ok, final_check, score

POOL = [{"b": b, "rrf": 1 / (60 + i), "ranks": {"svd": i}} for i, b in enumerate([10, 11, 12, 13, 14], 1)]


def v(b, fit, violated=()):
    return Verdict(book_id=b, fit=fit, matched_facets=["f1"], violated=list(violated), reason="vì hợp")


def test_alpha_zero_keeps_classic_order():
    vs = {10: v(10, "weak"), 14: v(14, "strong")}
    assert [x["b"] for x in score(POOL, vs, alpha=0)] == [10, 11, 12, 13, 14]
    assert [x["b"] for x in score(POOL, {}, alpha=1)] == [10, 11, 12, 13, 14]


def test_alpha_one_orders_by_tier_then_classic():
    vs = {10: v(10, "weak"), 11: v(11, "strong"), 12: v(12, "ok"), 13: v(13, "strong"), 14: v(14, "ok")}
    assert [x["b"] for x in score(POOL, vs, alpha=1)] == [11, 13, 12, 14, 10]


def test_removals_and_missing_verdict():
    vs = {10: v(10, "contradict", ["avoid: horror"]), 11: v(11, "contradict"), 12: v(12, "weak")}
    out = score(POOL, vs, alpha=1, rejected=frozenset({14}))
    assert [x["b"] for x in out] == [13, 12, 11]  # 13 has no verdict, counts as ok
    assert out[0]["fit"] is None and out[0]["final"] == pytest.approx(0.6)


def test_final_check_fills_and_notes():
    ranked = score(POOL, {}, alpha=0) + [{"b": 10}, {"b": 99}]
    top, reserve, notes = final_check(ranked, valid_ids={10, 11, 12, 13, 14}, blocked={11}, top=3)
    assert [x["b"] for x in top] == [10, 12, 13] and [x["b"] for x in reserve] == [14] and notes
    assert final_check(ranked, valid_ids={10}, blocked=set(), top=3)[2][-1] == "thiếu sách"


def test_explanation_ok():
    item = score(POOL, {10: v(10, "ok")}, alpha=0)[0]
    assert explanation_ok(item, {"f1"}) and not explanation_ok(item, {"f2"})
    assert not explanation_ok(score(POOL, {}, alpha=0)[0], {"f1"})
