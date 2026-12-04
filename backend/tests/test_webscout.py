from conftest import ACTIONS, CITATIONS, RIOT, TODAY, FakeClient, find, parse_result, search_response

from bookrec.schemas import Facet, ReaderProfile, WebFinds
from bookrec.webscout import WebScoutInput, filter_finds, norm_url, run, top_facets

FACETS = [Facet(id="f1", label="Fantasy", polarity="like", evidence_book_ids=[2, 7])]


def test_top_facets_orders_by_evidence():
    f = lambda i, n, pol="like": Facet(id=i, label=i, polarity=pol, evidence_book_ids=list(range(n)))
    p = ReaderProfile(facets=[f("a", 1), f("x", 9, "avoid"), f("b", 3), f("c", 3), f("d", 2)], anchors=[], summary="")
    assert [x.id for x in top_facets(p)] == ["b", "c", "d"]


def test_run_two_calls_and_seen_urls():
    c = FakeClient(search_response("Picks ...", ACTIONS, CITATIONS), parse_result(WebFinds(finds=[find("New Book")])))
    out, info = run(c, WebScoutInput(facets=FACETS, today=TODAY))
    assert (out.status, out.calls, out.tokens_in) == ("ok", 2, 200) and out.output[0].title == "New Book"
    assert norm_url(RIOT) in info["seen_urls"] and len(info["queries"]) == 3
    assert set(info["queries"][0]) == {"query", "results_used"}
    assert c.calls[0]["tools"] == [{"type": "web_search"}] and "2026-11-15" in c.calls[0]["input"]


def test_run_forwards_deadline_to_both_calls():
    c = FakeClient(search_response("Picks ...", ACTIONS, CITATIONS), parse_result(WebFinds(finds=[])))
    import time
    run(c, WebScoutInput(facets=FACETS, today=TODAY), deadline=time.monotonic() + 5)
    assert all(kw["timeout"] <= 5 for kw in c.calls)


def test_run_stops_after_failed_search():
    c = FakeClient(search_response("", ACTIONS))
    out, _ = run(c, WebScoutInput(facets=FACETS, today=TODAY))
    assert out.status != "ok" and len(c.calls) == 1
    assert run(None, WebScoutInput(facets=FACETS, today=TODAY))[0].status == "no_client"


def test_filter_finds_reasons(con):
    seen = {norm_url(RIOT)}
    finds = [find("Keep Me", snippet="q" * 400), find("Old", year=2023), find("No Year", year=0),
             find("Elsewhere", url="https://not-seen.example/x"), find("Insecure", url="http://bookriot.com/new"),
             find("Keep Me"), find("The Hobbit", author="J.R.R. Tolkien"), find("Other Facet", facet="zz")]
    kept, drops = filter_finds(con, finds, seen_urls=seen, today=TODAY, facet_ids={"f1"})
    assert [f.title for f in kept] == ["Keep Me"] and len(kept[0].snippet) == 300 and len(drops) == 7
