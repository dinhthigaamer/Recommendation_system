import pytest
from conftest import ACTIONS, CITATIONS, RIOT, TODAY, FakeClient, find, parse_result, search_response

from bookrec import config, db, flow, ml, profiler, rank
from bookrec.llm import AgentOut
from bookrec.schemas import Facet, Flags, Plan, ReaderProfile, SourceCall, Verdict, Verdicts, WebFinds


@pytest.fixture
def m(cluster_con):
    return ml.fit(cluster_con, k=5)


def test_s3_writes_four_steps_events_and_snapshot(cluster_con, m):
    rid = flow.run_s3(cluster_con, m, 1)
    d = db.run_detail(cluster_con, rid)
    assert [s["step"] for s in d["steps"]] == ["C0", "C1", "C2", "C3"] and {s["kind"] for s in d["steps"]} == {"code"}
    assert (d["run"]["status"], d["run"]["llm_calls"]) == ("ok", 0)
    out = d["output"]
    assert len(out["items"]) == 10 and not {x["b"] for x in out["items"]} & set(ml.user_ratings(cluster_con, 1))
    assert all(x["ranks"] and x["reason"] for x in out["items"]) and set(out["books"]) >= {str(x["b"]) for x in out["items"]}
    assert db.get_snapshot(cluster_con, 1, "s3")["run_id"] == rid
    evs = db.events(cluster_con, rid)
    assert db.check_events(evs) == [] and flow.check_flow_events(evs, "s3") == []
    started = [e["payload"] for e in evs if e["type"] == "step_started"]
    assert [(p["step"], p["component"], p["from"]) for p in started] == [
        ("C0", "sqlite", []), ("C1", "tools", ["C0"]), ("C2", "controller", ["C1"]), ("C3", "sqlite", ["C2"])]
    assert ("tools", "sqlite") in {(e["payload"]["from"], e["payload"]["to"]) for e in evs if e["type"] == "edge"}


def test_s3_respects_blocked_and_short_history(cluster_con, m):
    first = db.run_detail(cluster_con, flow.run_s3(cluster_con, m, 1))["output"]["items"][0]["b"]
    db.add_feedback(cluster_con, 1, first, "not_for_me", reason="off_taste")
    out = db.run_detail(cluster_con, flow.run_s3(cluster_con, m, 1))["output"]
    assert first not in {x["b"] for x in out["items"]} and out["feedback_version"] == 1
    keep = list(ml.user_ratings(cluster_con, 2))[:5]
    cluster_con.execute(f"DELETE FROM ratings WHERE user_id = 2 AND book_id NOT IN ({','.join(map(str, keep))})")
    assert len(db.run_detail(cluster_con, flow.run_s3(cluster_con, m, 2))["output"]["items"]) == 10


def test_step_helper_records_error_and_reraises(cluster_con):
    t = db.Trace(cluster_con, 1, "s3", input={}, flags={}, feedback_version=0)
    with pytest.raises(RuntimeError):
        with flow.step(t, "C1"):
            raise RuntimeError("boom")
    with flow.step(t, "C2") as box:
        box.status = "skipped"
    t.end("failed")
    d = db.run_detail(cluster_con, t.run_id)
    assert [(s["step"], s["status"]) for s in d["steps"]] == [("C1", "error"), ("C2", "skipped")] and "boom" in d["steps"][0]["error"]
    assert db.check_events(db.events(cluster_con, t.run_id)) == []


def test_flag_off_run_keeps_default_snapshot(cluster_con, m):
    rid = flow.run_s3(cluster_con, m, 1)
    flow.run_s3(cluster_con, m, 1, flags=Flags(use_critic=False))
    assert db.get_snapshot(cluster_con, 1, "s3")["run_id"] == rid


def test_empty_pool_returns_valid_output(cluster_con, m, monkeypatch):
    monkeypatch.setattr(rank, "default_pool", lambda *a, **k: ([], {}, {}))
    d = db.run_detail(cluster_con, flow.run_s3(cluster_con, m, 1))
    assert d["run"]["status"] == "ok" and d["output"]["items"] == [] and d["output"]["reserve"] == []


def test_check_flow_events_rejects_off_diagram_edge(cluster_con):
    t = db.Trace(cluster_con, 1, "s3", input={}, flags={}, feedback_version=0)
    for name, frm in (("C0", []), ("C1", ["C0"]), ("C2", ["C0"])):
        with flow.step(t, name, from_steps=frm):
            pass
    t.end("ok")
    errs = flow.check_flow_events(db.events(cluster_con, t.run_id), "s3")
    assert len(errs) == 1 and "C2" in errs[0]


def test_classic_reason():
    assert flow.classic_reason(["a", "b"], {"svd": 1}) == "a; b"
    assert flow.classic_reason([], {"svd": 1, "item_cf": 3}) == "Được bầu bởi: svd, item_cf"


def verdicts_for(con, m, user_id, fit="strong"):
    pool = rank.default_pool(m, ml.user_ratings(con, user_id), user_id=user_id)[0]
    return Verdicts(verdicts=[Verdict(book_id=c["b"], fit=fit, matched_facets=[], violated=[], reason="Hợp gu.")
                              for c in pool])


def ids(con, rid):
    return [x["b"] for x in db.run_detail(con, rid)["output"]["items"]]


def test_s1_happy_path_two_calls(cluster_con, m):
    prof = profiler.code_profile(cluster_con, 1)
    c = FakeClient(parse_result(prof), parse_result(verdicts_for(cluster_con, m, 1)))
    d = db.run_detail(cluster_con, flow.run_s1(cluster_con, m, 1, client=c))
    assert [s["step"] for s in d["steps"]] == ["S0", "S1", "S2", "S3", "S4", "S5", "S8", "S9"]
    assert (d["run"]["status"], d["run"]["llm_calls"], len(d["output"]["items"])) == ("ok", 2, 10)
    assert d["output"]["profile_kind"] == "llm" and db.get_profile(cluster_con, 1)["kind"] == "llm"
    assert d["steps"][4]["prompt_version"] == "verifier-v2" and len(d["steps"][3]["output"]["pool"]) >= 10
    assert (d["steps"][1]["agent"], d["steps"][1]["prompt_version"]) == ("Profiler", "profiler-v1")
    assert "top" in d["steps"][1]["input"] and "cards" in d["steps"][4]["input"] and d["steps"][4]["agent"] == "Verifier"
    evs = db.events(cluster_con, d["run"]["run_id"])
    edges = {(e["payload"]["from"], e["payload"]["to"]) for e in evs if e["type"] == "edge"}
    assert db.check_events(evs) == [] and flow.check_flow_events(evs, "s1") == []
    assert edges >= {("controller", "profiler"), ("profiler", "openai"), ("controller", "verifier"),
                     ("verifier", "openai")}
    c2 = FakeClient(parse_result(verdicts_for(cluster_con, m, 1)))                 # fresh profile: no Profiler call
    d2 = db.run_detail(cluster_con, flow.run_s1(cluster_con, m, 1, client=c2))
    assert len(c2.calls) == 1 and {s["step"]: s["status"] for s in d2["steps"]}["S1"] == "skipped"


def test_s1_without_client_equals_s3(cluster_con, m):
    rid = flow.run_s1(cluster_con, m, 1, client=None)
    d = db.run_detail(cluster_con, rid)
    assert ids(cluster_con, rid) == ids(cluster_con, flow.run_s3(cluster_con, m, 1))
    assert d["run"]["status"] == "fallback" and "hồ sơ đơn giản" in d["output"]["labels"]
    assert {s["step"]: s["status"] for s in d["steps"]}["S4"] == "fallback" and d["run"]["llm_calls"] == 0
    assert db.get_profile(cluster_con, 1) is None                                    # fallback profile never persisted
    assert flow.check_flow_events(db.events(cluster_con, rid), "s1") == []


def test_s1_crash_marks_run_failed_and_keeps_old_snapshot(cluster_con, m, monkeypatch):
    good = flow.run_s1(cluster_con, m, 1, client=None)
    monkeypatch.setattr(rank, "default_pool", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError):
        flow.run_s1(cluster_con, m, 1, client=None, run_id="crashed")
    d = db.run_detail(cluster_con, "crashed")
    assert d["run"]["status"] == "failed" and d["steps"][-1]["step"] == "S3" and d["steps"][-1]["status"] == "error"
    assert db.get_snapshot(cluster_con, 1, "s1")["run_id"] == good
    assert flow.check_flow_events(db.events(cluster_con, "crashed"), "s1") == []


def test_s1_verifier_schema_error_falls_back_to_classic_order(cluster_con, m):
    c = FakeClient(parse_result(profiler.code_profile(cluster_con, 1)), parse_result(None))
    rid = flow.run_s1(cluster_con, m, 1, client=c)
    assert ids(cluster_con, rid) == ids(cluster_con, flow.run_s3(cluster_con, m, 1)) and len(c.calls) == 2


def test_s1_flags(cluster_con, m):
    c = FakeClient(parse_result(verdicts_for(cluster_con, m, 1)))
    d = db.run_detail(cluster_con, flow.run_s1(cluster_con, m, 1, client=c, flags=Flags(use_profiler=False)))
    assert d["output"]["profile_kind"] == "code" and len(c.calls) == 1
    d = db.run_detail(cluster_con, flow.run_s1(cluster_con, m, 1, client=FakeClient(),
                                               flags=Flags(use_profiler=False, use_verifier=False)))
    assert {s["step"]: s["status"] for s in d["steps"]}["S4"] == "skipped"


def test_s1_budget_exhausted_makes_no_calls(cluster_con, m, monkeypatch):
    monkeypatch.setitem(config.STREAM_BUDGET_S, "s1", 0.0)
    c = FakeClient()
    rid = flow.run_s1(cluster_con, m, 1, client=c)
    assert c.calls == [] and len(ids(cluster_con, rid)) == 10


def test_s1_empty_pool_skips_verifier(cluster_con, m, monkeypatch):
    monkeypatch.setattr(rank, "default_pool", lambda *a, **k: ([], {}, {}))
    c = FakeClient(parse_result(profiler.code_profile(cluster_con, 1)))
    d = db.run_detail(cluster_con, flow.run_s1(cluster_con, m, 1, client=c))
    assert {s["step"]: s["status"] for s in d["steps"]}["S4"] == "skipped" and len(c.calls) == 1
    assert d["output"]["items"] == []


def test_s1_alpha_moves_strong_books_up_and_bad_reason_is_replaced(cluster_con, m):
    vs = verdicts_for(cluster_con, m, 1, fit="weak")
    vs.verdicts[-1].fit = "strong"; vs.verdicts[-1].matched_facets = ["made-up"]
    c = FakeClient(parse_result(vs))
    out = db.run_detail(cluster_con, flow.run_s1(cluster_con, m, 1, client=c, flags=Flags(use_profiler=False),
                                                 alpha=1.0))["output"]
    assert out["items"][0]["b"] == vs.verdicts[-1].book_id and out["items"][0]["reason"] != "Hợp gu."


def test_s8_tops_up_in_rrf_order_without_contradicted(cluster_con, m, monkeypatch):
    keep = list(ml.user_ratings(cluster_con, 2))[:5]
    cluster_con.execute(f"DELETE FROM ratings WHERE user_id = 2 AND book_id NOT IN ({','.join(map(str, keep))})")
    pool = rank.default_pool(m, ml.user_ratings(cluster_con, 2), user_id=2)[0]
    bad = {c["b"] for c in pool[3:7]}
    vs = Verdicts(verdicts=[Verdict(book_id=c["b"], fit="contradict" if c["b"] in bad else "strong", matched_facets=[],
                                    violated=["x"] if c["b"] in bad else [], reason="Hợp gu.") for c in pool])
    real = flow.score.score
    monkeypatch.setattr(flow.score, "score", lambda *a, **kw: real(*a, **kw)[:6])  # score drops more than the verdicts
    monkeypatch.setattr(flow.verifier, "run", lambda *a, **kw: AgentOut("ok", {v.book_id: v for v in vs.verdicts}))
    out = db.run_detail(cluster_con, flow.run_s1(cluster_con, m, 2, client=FakeClient(),
                                                 flags=Flags(use_profiler=False)))["output"]
    got = [x["b"] for x in out["items"]]
    filled = [x for x in out["items"] if x["fit"] is None]
    assert len(got) == 10 and not set(got) & bad and filled
    assert [x["b"] for x in filled] == [c["b"] for c in pool if c["b"] not in bad and c["b"] not in got[:6]][:len(filled)]
    assert all(x["matched_facets"] == [] and x["reason"] for x in filled)


PLAN = Plan(must=["dragons"], should=[], avoid=["romance"], profile_weight=0.2, assumptions=["bạn muốn fantasy"],
            sources=[SourceCall(tool="tfidf_query", weight=1.0, keywords=["dragon"], genres=[]),
                     SourceCall(tool="svd", weight=1.0, keywords=[], genres=[])])


@pytest.mark.parametrize("bad", ["", "   ", "x" * 501, None])
def test_search_rejects_bad_query_before_any_run(cluster_con, m, bad):
    with pytest.raises(ValueError):
        flow.run_search(cluster_con, m, 1, client=FakeClient(), query=bad)
    assert cluster_con.execute("SELECT count(*) FROM runs").fetchone()[0] == 0


def test_search_happy_path_shows_plan(cluster_con, m):
    c = FakeClient(parse_result(PLAN), parse_result(Verdicts(verdicts=[])))
    d = db.run_detail(cluster_con, flow.run_search(cluster_con, m, 1, client=c, query="sách về rồng"))
    assert [s["step"] for s in d["steps"]] == ["Q0", "Q1", "Q2", "Q3", "Q4", "Q7"]
    out = d["output"]
    assert out["plan"]["assumptions"] == ["bạn muốn fantasy"] and out["query"] == "sách về rồng"
    assert out["items"] and {x["b"] for x in out["items"]} <= {4, 13, 15}      # 3 sách fantasy chưa đọc của người dùng 1
    assert d["run"]["llm_calls"] == 2 and db.get_snapshot(cluster_con, 1, "search") is None
    q1 = d["steps"][1]
    assert (q1["agent"], q1["prompt_version"]) == ("Planner", flow.planner.PROMPT_VERSION)
    assert q1["input"]["query"] == "sách về rồng" and q1["output"] == out["plan"] and d["run"]["input"]["query"]
    assert flow.check_flow_events(db.events(cluster_con, d["run"]["run_id"]), "search") == []


def test_search_planner_failure_still_returns_books(cluster_con, m):
    q2 = lambda d: next(s for s in d["steps"] if s["step"] == "Q2")["output"]["counts"]["0:tfidf_query"]
    en = db.run_detail(cluster_con, flow.run_search(cluster_con, m, 1, client=None, query="dragon wizard"))
    assert "không phân tích được yêu cầu" in en["output"]["labels"]
    assert [s["tool"] for s in en["output"]["plan"]["sources"]] == ["tfidf_query", *config.DEFAULT_SOURCES]
    assert q2(en) == 3 and len(en["output"]["items"]) == 10       # 3 sách fantasy chưa đọc: 4, 13, 15
    vi = db.run_detail(cluster_con, flow.run_search(cluster_con, m, 1, client=None, query="tiểu thuyết về rồng"))
    assert q2(vi) == 0                                            # tiếng Việt có dấu không khớp token TF-IDF nào
    assert [x["b"] for x in vi["output"]["items"]] == ids(cluster_con, flow.run_s3(cluster_con, m, 1))
    assert db.check_events(db.events(cluster_con, vi["run"]["run_id"])) == []


def test_search_zero_budget_falls_back_without_calls(cluster_con, m, monkeypatch):
    monkeypatch.setitem(config.STREAM_BUDGET_S, "search", 0.0)
    c = FakeClient()
    d = db.run_detail(cluster_con, flow.run_search(cluster_con, m, 1, client=c, query="dragon"))
    assert c.calls == [] and len(d["output"]["items"]) == 10
    assert {s["step"]: s["status"] for s in d["steps"]}["Q1"] == "fallback"


def test_search_empty_pool_skips_verifier(cluster_con, m, monkeypatch):
    monkeypatch.setattr(flow, "execute_plan", lambda *a: ([], {}))
    c = FakeClient(parse_result(PLAN))
    d = db.run_detail(cluster_con, flow.run_search(cluster_con, m, 1, client=c, query="dragon"))
    assert {s["step"]: s["status"] for s in d["steps"]}["Q3"] == "skipped" and len(c.calls) == 1
    assert d["output"]["items"] == []


def test_violates_avoid_matches_genre_or_tag_ignoring_case():
    card = {"genres": ["Romance"]}
    assert flow.violates_avoid(card, [], ["romance"]) and flow.violates_avoid({"genres": []}, ["Gore"], ["gore"])
    assert not flow.violates_avoid(card, ["x"], ["horror"])


F1 = ReaderProfile(facets=[Facet(id="f1", label="Fantasy", polarity="like", evidence_book_ids=[2, 7])],
                   anchors=[2], summary="s")


def web_client(*finds, verdicts=None):  # verdicts=None makes the Verifier return schema_error
    return FakeClient(search_response("Picks ...", ACTIONS, CITATIONS), parse_result(WebFinds(finds=list(finds))),
                      parse_result(verdicts))


def test_s2_happy_path_orders_by_fit(con):
    db.put_profile(con, 1, F1.model_dump(), "llm")
    vs = Verdicts(verdicts=[Verdict(book_id=1, fit="weak", matched_facets=[], violated=[], reason="tạm"),
                            Verdict(book_id=2, fit="strong", matched_facets=[], violated=[], reason="rất hợp")])
    c = web_client(find("First Pick"), find("Second Pick"), verdicts=vs)
    d = db.run_detail(con, flow.run_s2(con, None, 1, client=c, today=TODAY))
    assert [x["find"]["title"] for x in d["output"]["items"]] == ["Second Pick", "First Pick"]
    assert d["run"]["llm_calls"] == 3
    assert [s["step"] for s in d["steps"]] == ["W0", "W1", "W1.1", "W1.2", "W1.3", "W2", "W3", "W4", "W5"]
    assert [x["results_used"] for x in d["output"]["queries"]] == [2, 0, 1]
    w1, w3 = d["steps"][1], d["steps"][6]
    assert (w1["agent"], w1["prompt_version"], w1["input"]["today"]) == ("WebScout", "webscout-v1", "2026-11-15")
    assert (w3["agent"], w3["input"]["cards"] is not None) == ("Verifier", True)
    evs = db.events(con, d["run"]["run_id"])
    assert db.check_events(evs) == [] and flow.check_flow_events(evs, "s2") == []
    assert next(e["payload"]["from"] for e in evs if e["type"] == "step_started" and e["payload"]["step"] == "W2") == ["W1"]


def test_s2_drops_contradict_and_caps_at_web_top(con):
    db.put_profile(con, 1, F1.model_dump(), "llm")
    titles = [f"Pick {i}" for i in range(6)]
    vs = Verdicts(verdicts=[Verdict(book_id=1, fit="contradict", matched_facets=[], violated=[], reason="x")])
    d = db.run_detail(con, flow.run_s2(con, None, 1, client=web_client(*map(find, titles), verdicts=vs), today=TODAY))
    got = [x["find"]["title"] for x in d["output"]["items"]]
    assert got == titles[1:] and len(got) == config.WEB_TOP and "Pick 0" in "".join(d["output"]["dropped"])
    assert all(x["find"]["url"] == RIOT for x in d["output"]["items"])


def test_s2_falls_back_to_empty_then_to_saved(con):
    db.put_profile(con, 1, F1.model_dump(), "llm")
    d = db.run_detail(con, flow.run_s2(con, None, 1, client=None, today=TODAY))
    assert d["output"]["items"] == [] and d["run"]["status"] == "fallback"
    flow.run_s2(con, None, 1, client=web_client(find("Saved Pick")), today=TODAY)  # Verifier fails, WebScout order kept
    d = db.run_detail(con, flow.run_s2(con, None, 1, client=None, today=TODAY))
    assert [x["find"]["title"] for x in d["output"]["items"]] == ["Saved Pick"] and "kết quả lưu sẵn" in d["output"]["labels"]
    assert db.get_snapshot(con, 1, "s2")["output"]["items"][0]["find"]["title"] == "Saved Pick"
    assert db.get_snapshot(con, 1, "s2")["run_id"] != d["run"]["run_id"]


def test_s2_zero_budget_makes_no_calls_and_uses_saved(con, monkeypatch):
    db.put_profile(con, 1, F1.model_dump(), "llm")
    flow.run_s2(con, None, 1, client=web_client(find("Saved Pick")), today=TODAY)
    monkeypatch.setitem(config.STREAM_BUDGET_S, "s2", 0.0)
    c = FakeClient()
    d = db.run_detail(con, flow.run_s2(con, None, 1, client=c, today=TODAY))
    assert c.calls == [] and d["run"]["status"] == "fallback" and "kết quả lưu sẵn" in d["output"]["labels"]
    assert [x["find"]["title"] for x in d["output"]["items"]] == ["Saved Pick"]
    assert flow.check_flow_events(db.events(con, d["run"]["run_id"]), "s2") == []


def test_s2_zero_cards_skips_verifier_and_flag_off_keeps_snapshot(con):
    db.put_profile(con, 1, F1.model_dump(), "llm")
    c = web_client(find("Old Pick", year=1990))  # W2 drops it, so no cards remain
    d = db.run_detail(con, flow.run_s2(con, None, 1, client=c, today=TODAY))
    assert len(c.calls) == 2 and d["output"]["items"] == [] and d["steps"][6]["status"] == "skipped"
    flow.run_s2(con, None, 1, client=web_client(find("Off Pick")), today=TODAY, flags=Flags(use_verifier=False))
    assert db.get_snapshot(con, 1, "s2")["output"]["items"] == []


def test_feedback_removes_book_refills_and_reruns_s3(cluster_con, m):
    flow.run_s1(cluster_con, m, 1, client=None)
    before = db.get_snapshot(cluster_con, 1, "s1")["output"]
    gone, nxt = before["items"][0]["b"], before["reserve"][0]["b"]
    out = flow.on_feedback(cluster_con, m, 1, gone, "not_for_me", reason="off_taste")
    got = [x["b"] for x in out["s1"]["items"]]
    assert gone not in got and got[-1] == nxt and len(got) == 10 and out["feedback_version"] == 1
    assert gone not in [x["b"] for x in out["s3"]["items"]] and "đã cập nhật theo phản hồi" in out["s1"]["labels"]
    row = cluster_con.execute("SELECT run_id FROM runs WHERE stream = 'feedback'").fetchone()
    evs = db.events(cluster_con, row[0])
    assert db.check_events(evs) == [] and flow.check_flow_events(evs, "feedback") == []
    assert [e["payload"]["step"] for e in evs if e["type"] == "step_started"] == ["F0", "F1"]
    snap = db.get_snapshot(cluster_con, 1, "s1")
    assert snap["run_id"] == before["run_id"] and snap["feedback_version"] == 1
    again = flow.on_feedback(cluster_con, m, 1, gone, "not_for_me", reason="off_taste")
    assert len(again["s1"]["items"]) == 10 and str(nxt) in again["s1"]["books"]
    assert (again["s1"]["items"], again["s1"]["reserve"]) == (out["s1"]["items"], out["s1"]["reserve"])


def test_feedback_validates_input(cluster_con, m):
    for kw in ({"book_id": 9999, "kind": "not_for_me", "reason": "off_taste"}, {"book_id": 1, "kind": "rating"},
               {"book_id": 1, "kind": "rating", "rating": 6}, {"book_id": 1, "kind": "not_for_me", "reason": "x"}):
        with pytest.raises(ValueError):
            flow.on_feedback(cluster_con, m, 1, kw.pop("book_id"), kw.pop("kind"), **kw)
    assert db.feedback_version(cluster_con, 1) == 0
    assert flow.on_feedback(cluster_con, m, 1, 16, "rating", rating=5)["s1"] is None    # no s1 snapshot yet


def test_replay_step_reruns_one_agent_without_writing(cluster_con, m):
    vs = verdicts_for(cluster_con, m, 1)
    rid = flow.run_s1(cluster_con, m, 1, client=FakeClient(parse_result(vs)), flags=Flags(use_profiler=False))
    seq = next(s["seq"] for s in db.run_detail(cluster_con, rid)["steps"] if s["step"] == "S4")
    n = cluster_con.execute("SELECT count(*) FROM run_steps").fetchone()[0]
    r = flow.replay_step(cluster_con, rid, seq, client=FakeClient(parse_result(vs)))
    assert r["status"] == "ok" and r["same"] and cluster_con.execute("SELECT count(*) FROM run_steps").fetchone()[0] == n
    with pytest.raises(ValueError):
        flow.replay_step(cluster_con, rid, 0, client=None)


def test_saved_run_for_home_and_search(cluster_con, m):
    assert flow.saved_run(cluster_con, 1, "s3") is None
    rid = flow.run_s3(cluster_con, m, 1)
    assert flow.saved_run(cluster_con, 1, "s3") == rid
    q = flow.run_search(cluster_con, m, 1, client=None, query="Dragon wizard")
    assert flow.saved_run(cluster_con, 1, "search", query="  dragon WIZARD ") == q
    assert flow.saved_run(cluster_con, 1, "search", query="other") is None
    assert flow.saved_run(cluster_con, 1, "search") is None


def test_replay_window_reveals_events_by_time():
    evs = [{"seq": i, "type": "x", "t_ms": t, "payload": {}} for i, t in enumerate([0, 0, 120, 900])]
    assert flow.replay_window(evs, 0) == (evs[:2], False)
    assert flow.replay_window(evs, 500) == (evs[:3], False)
    assert flow.replay_window(evs, 900) == (evs, True) and flow.replay_window([], 0) == ([], True)
