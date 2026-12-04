import json

import pytest

from bookrec.db import (
    Trace,
    add_feedback,
    blocked_books,
    build,
    cards,
    catalog,
    check_events,
    connect,
    events,
    feedback_version,
    find_book,
    genre_vocab,
    get_profile,
    get_snapshot,
    history,
    history_hash,
    history_text,
    norm_title,
    put_profile,
    put_snapshot,
    recent_feedback,
    recent_runs,
    run_detail,
    tag_vocab,
)


def book(con, bid):
    return con.execute("SELECT * FROM books WHERE id = ?", (bid,)).fetchone()


def test_build_counts_and_no_tmp_left(mini_repo, tmp_path):
    db = tmp_path / "x.db"
    stats = build(mini_repo, db)
    assert {k: stats[k] for k in ("books", "users", "ratings")} == {"books": 12, "users": 3, "ratings": 15}
    assert stats["seconds"] >= 0
    assert db.exists() and not (tmp_path / "x.db.tmp").exists()


def test_build_refuses_existing_db(mini_repo, tmp_path):
    db = tmp_path / "x.db"
    db.write_text("keep me")
    with pytest.raises(FileExistsError):
        build(mini_repo, db)
    assert db.read_text() == "keep me"


def test_book_cleaning(con):
    hp = book(con, 2)
    assert hp["title"] == "Harry Potter & Co"
    assert hp["authors"] == "J.K. Rowling, Mary GrandPré"
    assert (hp["goodreads_id"], hp["year"], hp["avg_rating"], hp["ratings_count"], hp["crawled"]) == (1002, 1997, 4.02, 10000, 1)
    assert hp["description"] == "Book 2 is good."
    assert json.loads(hp["tags"]) == ["fantasy", "harry-potter", "magic", "young-adult", "series", "fiction",
                                      "adventure", "classics"]
    assert json.loads(book(con, 1)["genres"]) == ["Young Adult", "Dystopia", "Fiction", "Fantasy", "Science Fiction",
                                                  "Romance"]
    hobbit = book(con, 7)
    assert (hobbit["authors"], hobbit["pages"], json.loads(hobbit["genres"])) == (
        "J.R.R. Tolkien", None, ["Fantasy", "Classics", "Adventure"])
    assert book(con, 1)["pages"] == 374
    assert book(con, 12)["year"] is None


def test_csv_fallback_for_crawl_miss(con):
    huck = book(con, 6)
    assert (huck["title"], huck["authors"], huck["year"], huck["avg_rating"], huck["ratings_count"]) == (
        "The Adventures of Huckleberry Finn", "Mark Twain, John Seelye", 1884, 3.8, 953758)
    assert (huck["genres"], huck["tags"], huck["description"], huck["pages"], huck["crawled"]) == (
        "[]", '["classics", "adventure"]', "", None, 0)


def test_history_order_and_text(con):
    h = history(con, 1)
    assert [(r["book_id"], r["rating"]) for r in h] == [(2, 5), (7, 5), (1, 4), (6, 4), (8, 4), (9, 2)]
    assert h[0] == {"book_id": 2, "rating": 5, "title": "Harry Potter & Co", "authors": "J.K. Rowling, Mary GrandPré",
                    "genres": ["Fantasy", "Magic", "Young Adult", "Fiction"], "crawled": True}
    assert h[3]["crawled"] is False
    lines = history_text(con, 1).splitlines()
    assert lines[0] == "Reader #1 (6 ratings, mean 4.00). Format: rating | title | authors | genres"
    assert lines[1] == "5 | Harry Potter & Co | J.K. Rowling, Mary GrandPré | Fantasy, Magic, Young Adult, Fiction"
    assert lines[4] == "4 | The Adventures of Huckleberry Finn | Mark Twain, John Seelye | (no genres crawled)"
    assert len(lines) == 7
    assert history(con, 999) == []


def test_catalog_and_vocab(con):
    cat = catalog(con)
    assert len(cat) == 12
    assert cat[7] == {"title": "The Hobbit", "authors": "J.R.R. Tolkien", "year": 1937, "avg_rating": 4.07,
                      "ratings_count": 35000, "genres": ["Fantasy", "Classics", "Adventure"],
                      "tags": ["fantasy", "classics", "adventure"]}
    gv = genre_vocab(con)
    assert gv[:2] == [("Fantasy", 8), ("Young Adult", 6)]
    assert ("Vampires", 1) in gv and "...more" not in {g for g, _ in gv}
    assert tag_vocab(con) == []
    tv = tag_vocab(con, min_books=1)
    assert tv[:3] == [("fantasy", 7), ("classics", 6), ("adventure", 5)]
    assert not {"to-read", "favorites", "owned", "sci-fi/fantasy"} & {t for t, _ in tv}


def test_norm_title_and_find_book(con):
    assert norm_title("The Hunger Games (The Hunger Games, #1)") == "the hunger games"
    assert norm_title("Harry Potter & Co") == "harry potter co"
    assert find_book(con, "THE HUNGER GAMES", "Suzanne Collins") == 1
    assert find_book(con, "Harry Potter & Co", "j.k. rowling") == 2
    assert find_book(con, "The Hunger Games", "Someone Else") is None
    assert find_book(con, "Unknown Book", "Suzanne Collins") is None


def test_trace_steps_events_and_totals(con, tmp_path):
    flags = {"use_critic": False}
    t = Trace(con, 1, "s1", input={"user_id": 1}, flags=flags, feedback_version=0)
    a = t.start("S0", "code", component="sqlite", input={"user_id": 1})
    other = connect(tmp_path / "test.db")                       # the UI reads through its own connection
    assert other.execute("SELECT status FROM runs WHERE run_id = ?", (t.run_id,)).fetchone()[0] == "running"
    assert [e["type"] for e in events(other, t.run_id)] == ["run_started", "edge", "edge", "step_started", "edge"]
    t.finish(a, output={"ratings": 6}, ms=3)
    b = t.start("S4", "llm", component="verifier", agent="verifier", prompt_version="verifier-v1", input={"a": 1})
    t.finish(b, status="fallback", output={"b": 2}, tokens_in=10, tokens_out=5, calls=1, error="timeout")
    t.edge("S4", "S0", "vòng thử")
    t.end("fallback", "hồ sơ đơn giản")
    d = run_detail(con, t.run_id)
    assert (d["run"]["status"], d["run"]["llm_calls"], d["run"]["tokens_in"], d["run"]["tokens_out"]) == ("fallback", 1, 10, 5)
    assert [(s["step"], s["status"], s["ms"]) for s in d["steps"]][0] == ("S0", "ok", 3)
    assert d["steps"][1]["error"] == "timeout" and d["steps"][1]["input"] == {"a": 1}
    assert d["output"] == {"b": 2} and run_detail(con, "missing") is None
    evs = events(con, t.run_id)
    assert check_events(evs) == [] and [e["seq"] for e in evs] == list(range(len(evs)))
    assert evs[0]["payload"] == {"stream": "s1", "user_id": 1, "flags": flags}
    started = [e["payload"] for e in evs if e["type"] == "step_started"]
    assert started[1] == {"step": "S4", "kind": "llm", "agent": "verifier", "component": "verifier", "from": ["S0"]}
    assert [(e["payload"]["from"], e["payload"]["to"]) for e in evs if e["type"] == "edge"] == [
        ("ui", "api"), ("api", "controller"), ("controller", "sqlite"), ("controller", "verifier"),
        ("verifier", "openai"), ("S4", "S0")]
    done = [e["payload"] for e in evs if e["type"] == "step_finished"]
    assert done[1] == {"step": "S4", "status": "fallback", "ms": done[1]["ms"], "tokens_in": 10, "tokens_out": 5}
    last = evs[-1]
    assert last["type"] == "run_finished" and (last["payload"]["status"], last["payload"]["label"], last["payload"]["llm_calls"]) == ("fallback", "hồ sơ đơn giản", 1)
    assert events(con, t.run_id, after=evs[-2]["seq"]) == evs[-1:]
    other.close()


def test_trace_rejects_bad_component_status_and_duplicate_step(con):
    t = Trace(con, 1, "s3", input={}, flags={}, feedback_version=0)
    a = t.start("C0", "code", component="sqlite")
    for bad in (lambda: t.start("C1", "code", component="gpu"), lambda: t.start("C0", "code", component="tools"),
                lambda: t.finish(a, status="failed")):
        with pytest.raises(ValueError):
            bad()


def test_trace_start_rejects_non_hld_edges_and_bad_kind(con):
    t = Trace(con, 1, "s3", input={}, flags={}, feedback_version=0)
    n = len(events(con, t.run_id))
    for component, kind in (("api", "code"), ("ui", "code"), ("tools", "llm"), ("sqlite", "llm"),
                            ("openai", "llm"), ("controller", "llm"), ("sqlite", "bogus")):
        with pytest.raises(ValueError):
            t.start("X", kind, component=component)
    assert len(events(con, t.run_id)) == n                      # nothing emitted by rejected starts
    t.finish(t.start("X", "code", component="sqlite"))
    t.end("ok")
    assert check_events(events(con, t.run_id)) == []


def ev(seq, type, **payload):
    return {"seq": seq, "type": type, "t_ms": seq, "payload": payload}


def test_check_events_catches_broken_sequences():
    ok = [ev(0, "run_started", stream="s3", user_id=1, flags={}),
          ev(1, "step_started", step="C0", kind="code", agent=None, component="sqlite", **{"from": []}),
          ev(2, "edge", label="C0", **{"from": "controller", "to": "sqlite"}),
          ev(3, "step_finished", step="C0", status="ok", ms=1, tokens_in=0, tokens_out=0),
          ev(4, "run_finished", status="ok", label="", ms=5, llm_calls=0)]
    assert check_events(ok) == []
    assert check_events(ok[1:]) and check_events(ok[:-1]) and check_events(ok[:3] + ok[4:])     # missing head, tail, finish
    swap = lambda i, **kw: ok[:i] + [{**ok[i], "payload": {**ok[i]["payload"], **kw}}] + ok[i + 1:]
    assert check_events(swap(1, component="gpu")) and check_events(swap(1, **{"from": ["S9"]}))
    assert check_events(swap(3, status="failed")) and check_events(swap(3, step="C9"))
    assert check_events(swap(2, **{"from": "controller", "to": "api"}))          # edge outside the HLD
    assert check_events(swap(2, to="C0")) and check_events(swap(2, **{"from": "C0", "to": "S9"}))
    assert check_events([{**e, "seq": e["seq"] + 1} for e in ok])


def test_recent_runs_newest_first(con):
    ids = []
    for s in ("s3", "s1", "s2"):
        t = Trace(con, 1, s, input={}, flags={}, feedback_version=0); t.end("ok"); ids.append(t.run_id)
    got = recent_runs(con, 1, limit=2)
    assert [r["run_id"] for r in got] == ids[::-1][:2] and {"stream", "status", "started_at", "ms", "llm_calls"} <= set(got[0])
    assert recent_runs(con, 2) == []


def test_feedback_version_blocked_and_rating_upsert(con):
    assert feedback_version(con, 1) == 0
    assert add_feedback(con, 1, 9, "not_for_me", reason="off_taste") == 1
    assert add_feedback(con, 1, 3, "rating", rating=5) == 2
    assert blocked_books(con, 1) == {9}
    assert con.execute("SELECT rating FROM ratings WHERE user_id = 1 AND book_id = 3").fetchone()[0] == 5
    assert [e["book_id"] for e in recent_feedback(con, 1)] == [3, 9]


def test_profile_snapshot_roundtrip_and_hash(con):
    h = history_hash(con, 1)
    put_profile(con, 1, {"facets": [], "anchors": [], "summary": ""}, "code")
    assert get_profile(con, 1)["history_hash"] == h
    add_feedback(con, 1, 3, "rating", rating=5)
    assert history_hash(con, 1) != h
    put_snapshot(con, 1, "s1", 0, "r0", {"items": []}); put_snapshot(con, 1, "s1", 1, "r1", {"items": [1]})
    put_snapshot(con, 1, "s1", 1, "r2", {"items": [2]})                 # same key: overwritten, no error
    snap = get_snapshot(con, 1, "s1")
    assert set(snap) == {"run_id", "output", "feedback_version", "created_at"}
    assert (snap["run_id"], snap["output"], snap["feedback_version"]) == ("r2", {"items": [2]}, 1)
    assert get_snapshot(con, 1, "s1", 0)["run_id"] == "r0" and get_snapshot(con, 1, "s2") is None


def test_cards_have_five_fields_and_cut_description(con):
    c = cards(con, [1, 6])
    assert set(c[1]) == {"book_id", "title", "authors", "genres", "description"}
    assert len(c[1]["description"]) <= 300 and c[6]["description"] == "" and c[6]["genres"] == []
