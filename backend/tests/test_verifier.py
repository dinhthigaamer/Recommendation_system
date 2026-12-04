import json

import pytest
from conftest import FakeClient, parse_result

from bookrec.schemas import BookCard, Facet, ReaderProfile, Verdict, Verdicts
from bookrec.verifier import build_input, run

PROFILE = ReaderProfile(facets=[Facet(id="f1", label="Fantasy", polarity="like", evidence_book_ids=[2])],
                        anchors=[2], summary="s")
CARDS = [BookCard(book_id=b, title=f"T{b}", authors="A", genres=["Fantasy"], description="d") for b in range(1, 31)]


def verdict(b, **kw):
    return Verdict(**{"book_id": b, "fit": "ok", "matched_facets": ["f1"], "violated": [], "reason": "hợp", **kw})


def test_build_input_shuffles_deterministically():
    a, b = build_input(PROFILE, None, CARDS), build_input(PROFILE, None, CARDS)
    assert [c.book_id for c in a.cards] == [c.book_id for c in b.cards] != list(range(1, 31))
    assert [c.book_id for c in build_input(PROFILE, None, CARDS, seed=1).cards] != [c.book_id for c in a.cards]
    with pytest.raises(ValueError):
        build_input(PROFILE, None, CARDS + CARDS[:1])
    with pytest.raises(ValueError):
        build_input(PROFILE, None, [])


def test_run_filters_ids_and_violations():
    intent = {"must": ["dragons"], "should": [], "avoid": ["horror"]}
    out = Verdicts(verdicts=[verdict(1, matched_facets=["f1", "zz"], violated=["horror", "made up"]),
                             verdict(999), verdict(1, fit="weak"), verdict(2, reason="x" * 500)])
    c = FakeClient(parse_result(out))
    r = run(c, build_input(PROFILE, intent, CARDS))
    assert r.status == "ok" and set(r.output) == {1, 2}
    assert (r.output[1].fit, r.output[1].matched_facets, r.output[1].violated) == ("ok", ["f1", "zz"], ["horror"])
    assert len(r.output[2].reason) == 200
    schema = json.dumps(c.calls[0]["text_format"].model_json_schema())
    assert all(f"{b}" in schema for b in (1, 30)) and "rating" not in c.calls[0]["input"]


def test_run_failures_pass_through():
    assert run(None, build_input(PROFILE, None, CARDS)).status == "no_client"
    assert run(FakeClient(parse_result(None)), build_input(PROFILE, None, CARDS)).status == "schema_error"
