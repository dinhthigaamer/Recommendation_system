import json

import pytest
from pydantic import ValidationError

from bookrec.schemas import (
    BookCard,
    Critique,
    Facet,
    Flags,
    Plan,
    ReaderProfile,
    Verdicts,
    WebFinds,
    clip_profile,
    critique_model,
    verdicts_model,
)


def test_verdicts_model_enum():
    M = verdicts_model([3, 7])
    ok = {"book_id": 3, "fit": "ok", "matched_facets": [], "violated": [], "reason": "x"}
    assert M.model_validate({"verdicts": [ok]}).verdicts[0].book_id == 3
    with pytest.raises(ValidationError):
        M.model_validate({"verdicts": [{**ok, "book_id": 9}]})
    assert "[3, 7]" in json.dumps(M.model_json_schema())


def test_no_strict_unfriendly_keywords():
    for M in (ReaderProfile, Plan, Verdicts, Critique, WebFinds, verdicts_model([1]), critique_model([1])):
        s = json.dumps(M.model_json_schema())
        assert not any(k in s for k in ('"maxItems"', '"minItems"', '"maxLength"', '"default"'))


def test_clip_and_card():
    f = Facet(id="f", label="x", polarity="like", evidence_book_ids=[1])
    p = clip_profile(ReaderProfile(facets=[f] * 12, anchors=list(range(9)), summary="w " * 80))
    assert (len(p.facets), len(p.anchors), len(p.summary.split())) == (8, 5, 60)
    assert set(BookCard.model_fields) == {"book_id", "title", "authors", "genres", "description"}
    assert Flags().model_dump() == dict.fromkeys(
        ["use_profiler", "use_planner", "use_verifier", "use_critic", "use_revision"], True)
