import pytest
from conftest import FakeClient, parse_result

from bookrec import config, ml
from bookrec.planner import PlannerInput, check, fallback_plan, run, source_weights
from bookrec.schemas import Plan, ReaderProfile, SourceCall


def plan(**kw):
    src = [SourceCall(tool="tfidf_query", weight=1.0, keywords=["dragon"], genres=[]),
           SourceCall(tool="tag_filter", weight=1.0, keywords=[], genres=["Fantasy", "Nope"]),
           SourceCall(tool="svd", weight=2.0, keywords=[], genres=[])]
    return Plan(**{"must": ["dragons"], "should": [], "avoid": [], "profile_weight": 0.25, "sources": src,
                   "assumptions": [], **kw})


def test_check_drops_unknown_genres_and_empty_sources():
    p = check(plan(), {"Fantasy"})
    assert [s.genres for s in p.sources] == [[], ["Fantasy"], []]
    empty = plan(sources=[SourceCall(tool="tag_filter", weight=1, keywords=[], genres=["Nope"])])
    assert check(empty, {"Fantasy"}) is None


def test_source_weights_split_by_profile_weight():
    assert source_weights(plan()) == pytest.approx([0.75, 0.75, 0.5])


def test_fallback_plan():
    p = fallback_plan("Sách về Rồng")
    assert [s.tool for s in p.sources] == ["tfidf_query", *config.DEFAULT_SOURCES]
    assert p.sources[0].keywords == ["sách", "về", "rồng"] and all(s.keywords == [] for s in p.sources[1:])
    assert p.profile_weight == 0.3 and p.assumptions == ["không phân tích được yêu cầu"]
    assert source_weights(p) == pytest.approx([0.7] + [0.3 * config.RRF_WEIGHTS[t] for t in config.DEFAULT_SOURCES])


def test_run(con):
    inp = PlannerInput(query="q", profile=ReaderProfile(facets=[], anchors=[], summary=""),
                       tools=sorted(ml.TOOLS), genres=["Fantasy"])
    c = FakeClient(parse_result(plan()))
    assert run(c, inp).output == plan() and c.calls[0]["text_format"] is Plan
    assert run(None, inp).status == "no_client"
