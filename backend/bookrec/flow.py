"""Code state machine: step tracing helper and the run of each stream."""
import json
import re
import time
from contextlib import contextmanager
from datetime import date
from typing import Literal
from types import SimpleNamespace

from bookrec import config, db, ml, planner, profiler, rank, score, verifier, webscout
from bookrec.db import Trace
from bookrec.schemas import BookCard, Flags, Plan, ReaderProfile, RunState

# HLD component of every step, passed to Trace.start(component=...).
COMPONENT = {
    "C0": "sqlite", "C1": "tools", "C2": "controller", "C3": "sqlite",
    "S0": "sqlite", "S1": "profiler", "S2": "controller", "S3": "tools", "S4": "verifier", "S5": "controller",
    "S6": "critic", "S7": "verifier", "S8": "controller", "S9": "sqlite",
    "Q0": "controller", "Q1": "planner", "Q2": "tools", "Q3": "verifier", "Q4": "controller",
    "Q5": "critic", "Q6": "verifier", "Q7": "sqlite",
    "W0": "sqlite", "W1": "webscout", "W2": "controller", "W3": "verifier", "W4": "controller", "W5": "sqlite",
    "F0": "sqlite", "F1": "controller", "F2": "profiler", "F3": "controller"}

# Per stream: step -> steps it may follow, as drawn in the spec diagram.
STEP_EDGES = {"s3": {"C0": set(), "C1": {"C0"}, "C2": {"C1"}, "C3": {"C2"}},
              "s1": {"S0": set(), "S1": {"S0"}, "S2": {"S1"}, "S3": {"S2"}, "S4": {"S3"}, "S5": {"S4"},
                     "S8": {"S5"}, "S9": {"S8"}},
              "feedback": {"F0": set(), "F1": {"F0"}},
              "search": {"Q0": set(), "Q1": {"Q0"}, "Q2": {"Q1"}, "Q3": {"Q2"}, "Q4": {"Q3"}, "Q7": {"Q4"}},
              "s2": {"W0": set(), "W1": {"W0"}, "W1.*": {"W1"}, "W2": {"W1"}, "W3": {"W2"}, "W4": {"W3"},
                     "W5": {"W4"}}}


def check_flow_events(evs: list[dict], stream: str) -> list[str]:
    """db.check_events plus the stream's step-to-step edges; empty means valid."""
    errs = db.check_events(evs)
    allowed = STEP_EDGES[stream]
    for e in evs:
        if e["type"] != "step_started":
            continue
        p = e["payload"]
        name = re.sub(r"^W1\.\d+$", "W1.*", p["step"])  # one search sub-step per WebScout query
        if name not in allowed:
            errs.append(f"event {e['seq']}: step {p['step']!r} not in stream {stream}")
        elif bad := set(p["from"]) - allowed[name]:
            errs.append(f"event {e['seq']}: step {p['step']!r} cannot follow {sorted(bad)}")
    return errs


@contextmanager
def step(trace: Trace, name: str, kind: str = "code", *, agent: str | None = None, prompt_version: str | None = None,
         input: dict | None = None, from_steps: list[str] | None = None, component: str | None = None):
    """Trace.start before the block, Trace.finish after it; the block sets fields on the yielded box."""
    seq = trace.start(name, kind, component=component or COMPONENT[name], agent=agent, from_steps=from_steps,
                      prompt_version=prompt_version, input=input)
    box = SimpleNamespace(output=None, status="ok", tokens_in=0, tokens_out=0, calls=0, error=None, input=input)
    try:
        yield box
    except Exception as e:
        trace._steps[name]["input"] = box.input  # the block may only know its input after the step started
        trace.finish(seq, status="error", error=str(e), output=box.output, tokens_in=box.tokens_in,
                     tokens_out=box.tokens_out, calls=box.calls)
        raise
    trace._steps[name]["input"] = box.input
    trace.finish(seq, status=box.status, output=box.output, tokens_in=box.tokens_in, tokens_out=box.tokens_out,
                 calls=box.calls, error=box.error)


_step = step  # verify_and_score has a `step` parameter that shadows the helper


def classic_reason(labels: list[str], ranks: dict[str, int]) -> str:
    """Explanation text from TF-IDF labels, else the tools that voted for the book."""
    return "; ".join(labels) if labels else "Được bầu bởi: " + ", ".join(ranks)


def payload(st: RunState, con, *, feedback_version: int, items: list[dict], reserve: list[dict]) -> dict:
    """Final output of a run, also the snapshot content."""
    books = db.cards(con, [x["b"] for x in items + reserve])
    return {"stream": st.stream, "user_id": st.user_id, "run_id": st.run_id, "feedback_version": feedback_version,
            "labels": st.labels, "profile": st.profile and st.profile.model_dump(),
            "profile_kind": st.profile and st.profile_kind, "plan": st.plan and st.plan.model_dump(),
            "query": st.query, "items": items, "reserve": reserve, "books": {str(b): c for b, c in books.items()}}


def _end(trace: Trace, st: RunState) -> None:
    trace.end("fallback" if st.labels else "ok", "; ".join(st.labels))


def run_s3(con, m, user_id: int, *, client=None, flags: Flags | None = None, query: str | None = None,
           today: date | None = None, run_id: str | None = None) -> str:
    """Stream 3: classic ML only, no LLM call. Returns the run id."""
    flags = flags or Flags()
    fv = db.feedback_version(con, user_id)
    t = Trace(con, user_id, "s3", input={"user_id": user_id}, flags=flags.model_dump(), feedback_version=fv,
              run_id=run_id)
    st = RunState(t.run_id, user_id, "s3", flags, time.monotonic() + config.STREAM_BUDGET_S["s3"])
    try:
        with step(t, "C0") as box:
            st.ratings, st.blocked = ml.user_ratings(con, user_id), db.blocked_books(con, user_id)
            box.output = {"ratings": len(st.ratings), "blocked": len(st.blocked)}
        with step(t, "C1") as box:
            st.pool, lists, ms = rank.default_pool(m, st.ratings, user_id=user_id, blocked=frozenset(st.blocked))
            box.output = {"tools": {k: {"n": len(v), "ms": ms[k]} for k, v in lists.items()}}
        with step(t, "C2") as box:
            ranked = score.score(st.pool, {}, alpha=0.0)
            items, reserve, _ = score.final_check(ranked, valid_ids=set(m.books), blocked=st.blocked)
            box.output = {"pool": st.pool}
        with step(t, "C3") as box:
            ids = [x["b"] for x in items + reserve]
            labels = ml.explain(m, st.ratings, ids) if ids else {}
            for x in items + reserve:
                x["reason"] = classic_reason(labels.get(x["b"], []), x["ranks"])
            st.items = items
            box.output = payload(st, con, feedback_version=fv, items=items, reserve=reserve)
            if flags == Flags():  # a flag-off run must not replace the default snapshot
                db.put_snapshot(con, user_id, "s3", fv, t.run_id, box.output)
    except Exception:
        t.end("failed")
        raise
    _end(t, st)
    return t.run_id


def _agent_step(box, inp, r) -> None:
    """Record an agent call on its step: input, tokens and calls."""
    box.input = inp.model_dump(mode="json")
    box.tokens_in, box.tokens_out, box.calls = r.tokens_in, r.tokens_out, r.calls


def load_profile(con, st: RunState, client, box, *, refresh: bool) -> None:
    """Set st.profile inside the caller's step (box). refresh=False never calls the Profiler."""
    st.profile_kind = "code"
    stored = db.get_profile(con, st.user_id) if st.flags.use_profiler else None  # flag off must ignore LLM profiles
    if st.flags.use_profiler and refresh and profiler.is_stale(con, st.user_id):
        inp = profiler.build_input(con, st.user_id)
        r = profiler.run(client, inp, deadline=st.deadline)
        _agent_step(box, inp, r)
        if r.status == "ok":
            st.profile, _ = profiler.check(r.output, {h["book_id"] for h in db.history(con, st.user_id)})
            st.profile_kind = "llm"
            db.put_profile(con, st.user_id, st.profile.model_dump(), "llm")  # only checked LLM profiles persist
        else:
            box.status, box.error = "fallback", r.error or r.status
    elif stored:
        st.profile, st.profile_kind = ReaderProfile(**stored["profile"]), stored["kind"]
        box.status = "skipped"
    else:
        box.status = "skipped" if not st.flags.use_profiler else "fallback"
    if st.profile is None:
        st.profile = profiler.code_profile(con, st.user_id)
        if box.status == "fallback":
            st.labels.append("hồ sơ đơn giản")
    box.output = st.profile.model_dump()


def verify_and_score(st: RunState, con, m, trace: Trace, client, *, step: str, intent: dict | None) -> list[dict]:
    """Verifier step with the fallback ladder (no verdicts means alpha 0); returns the scored pool."""
    with _step(trace, step, "llm", agent="Verifier", prompt_version=verifier.PROMPT_VERSION) as box:
        st.verdicts = {}
        if not st.flags.use_verifier or not st.pool:
            box.status = "skipped"
        else:
            cards = db.cards(con, [c["b"] for c in st.pool])
            inp = verifier.build_input(st.profile, intent, [BookCard(**cards[c["b"]]) for c in st.pool])
            r = verifier.run(client, inp, deadline=st.deadline)
            _agent_step(box, inp, r)
            if r.status == "ok":
                st.verdicts = r.output
            else:
                box.status, box.error = "fallback", r.error or r.status
                st.labels.append("xếp hạng cổ điển")
        if not st.verdicts:
            st.alpha = 0.0
        box.output = {"verdicts": {str(b): v.model_dump() for b, v in st.verdicts.items()}}
    return score.score(st.pool, st.verdicts, alpha=st.alpha)


def finish(st: RunState, m, scored: list[dict], dropped: frozenset[int] = frozenset()) -> tuple[list, list, list]:
    """Final check, RRF top-up to 10 (spec:247), and classic reasons for items whose explanation fails."""
    items, reserve, notes = score.final_check(scored, valid_ids=set(m.books), blocked=st.blocked)
    if len(items) < config.TOP:
        have = {x["b"] for x in items}
        top = max((c["rrf"] for c in st.pool), default=0) or 1.0
        for c in st.pool:
            v = st.verdicts.get(c["b"])
            if len(items) >= config.TOP:
                break
            if c["b"] in have | st.blocked | dropped | set(st.ratings) or (v and v.fit == "contradict" and v.violated):
                continue
            items.append({"b": c["b"], "final": c["rrf"] / top, "rrf_norm": c["rrf"] / top, "fit": None,
                          "reason": "", "matched_facets": [], "ranks": c["ranks"]})
            have.add(c["b"])
        if len(items) >= config.TOP:
            notes = [n for n in notes if n != "thiếu sách"]
    ids = [x["b"] for x in items + reserve]
    labels = ml.explain(m, st.ratings, ids) if ids else {}
    facets = {f.id for f in st.profile.facets}
    for x in items + reserve:
        if not score.explanation_ok(x, facets):
            x["reason"], x["matched_facets"] = classic_reason(labels.get(x["b"], []), x["ranks"]), []
    return items, reserve, notes


def run_s1(con, m, user_id: int, *, client=None, flags: Flags | None = None, query: str | None = None,
           today: date | None = None, run_id: str | None = None, alpha: float | None = None) -> str:
    """Stream 1: profile, pool, verify, alpha score, final check. Returns the run id."""
    flags = flags or Flags()
    fv = db.feedback_version(con, user_id)
    t = Trace(con, user_id, "s1", input={"user_id": user_id}, flags=flags.model_dump(), feedback_version=fv,
              run_id=run_id)
    st = RunState(t.run_id, user_id, "s1", flags, time.monotonic() + config.STREAM_BUDGET_S["s1"],
                  alpha=config.ALPHA if alpha is None else alpha)
    try:
        with step(t, "S0") as box:
            st.ratings, st.blocked = ml.user_ratings(con, user_id), db.blocked_books(con, user_id)
            stored = db.get_profile(con, user_id)
            box.output = {"ratings": len(st.ratings), "blocked": len(st.blocked), "feedback_version": fv,
                          "stored_profile": stored and stored["kind"]}
        with step(t, "S1", "llm", agent="Profiler", prompt_version=profiler.PROMPT_VERSION) as box:
            load_profile(con, st, client, box, refresh=True)
        with step(t, "S2") as box:
            box.output = {"sources": list(config.DEFAULT_SOURCES), "n": config.SOURCE_N}
        with step(t, "S3") as box:
            st.pool, _, ms = rank.default_pool(m, st.ratings, user_id=user_id, blocked=frozenset(st.blocked))
            box.output = {"pool": st.pool, "ms": ms}
        scored = verify_and_score(st, con, m, t, client, step="S4", intent=None)
        with step(t, "S5") as box:
            box.output = {"alpha": st.alpha, "ranked": scored[:config.TOP]}
        with step(t, "S8", from_steps=["S5"]) as box:
            items, reserve, notes = finish(st, m, scored)
            st.items = items
            box.output = {"items": items, "reserve": reserve, "notes": notes}
        with step(t, "S9") as box:
            box.output = payload(st, con, feedback_version=fv, items=items, reserve=reserve)
            if flags == Flags():  # a flag-off run must not replace the default snapshot
                db.put_snapshot(con, user_id, "s1", fv, t.run_id, box.output)
    except Exception:
        t.end("failed", "kết quả lưu sẵn")
        raise
    _end(t, st)
    return t.run_id


def check_query(query: str | None) -> str:
    """Stripped query; ValueError when empty or longer than QUERY_MAX_CHARS."""
    q = (query or "").strip()
    if not q or len(q) > config.QUERY_MAX_CHARS:
        raise ValueError(f"query must be 1 to {config.QUERY_MAX_CHARS} characters")
    return q


def violates_avoid(card: dict, tags: list[str], avoid: list[str]) -> bool:
    """True when an avoid item equals, ignoring case, one of the book's genres or tags."""
    have = {x.lower() for x in [*card["genres"], *tags]}
    return any(a.lower() in have for a in avoid)


def execute_plan(m, st: RunState, plan: Plan) -> tuple[list[dict], dict[str, int]]:
    """Run each source call, fuse with the plan's weights; returns (pool, milliseconds by '<i>:<tool>')."""
    lists, ms = {}, {}
    for i, s in enumerate(plan.sources):
        key, t0 = f"{i}:{s.tool}", time.perf_counter()
        lists[key] = ml.TOOLS[s.tool](m, st.ratings, user_id=st.user_id, keywords=s.keywords, genres=s.genres,
                                      n=config.SOURCE_N)
        ms[key] = round((time.perf_counter() - t0) * 1000)
    weights = dict(zip(lists, planner.source_weights(plan)))
    return rank.fuse(lists, m.books, set(st.ratings) | st.blocked, weights=weights, pool=config.POOL), ms


def run_search(con, m, user_id: int, *, client=None, flags: Flags | None = None, query: str | None = None,
               today: date | None = None, run_id: str | None = None, alpha: float | None = None) -> str:
    """Search tab: plan, pool, verify against intent, alpha score, avoid check. Writes no snapshot."""
    q = check_query(query)
    flags = flags or Flags()
    fv = db.feedback_version(con, user_id)
    t = Trace(con, user_id, "search", input={"user_id": user_id, "query": q}, flags=flags.model_dump(),
              feedback_version=fv, run_id=run_id)
    st = RunState(t.run_id, user_id, "search", flags, time.monotonic() + config.STREAM_BUDGET_S["search"],
                  alpha=config.SEARCH_ALPHA if alpha is None else alpha, query=q)
    try:
        with step(t, "Q0") as box:
            st.ratings, st.blocked = ml.user_ratings(con, user_id), db.blocked_books(con, user_id)
            load_profile(con, st, client, box, refresh=False)
            box.output = {"query": q, "ratings": len(st.ratings), "blocked": len(st.blocked),
                          "profile_kind": st.profile_kind}
        with step(t, "Q1", "llm", agent="Planner", prompt_version=planner.PROMPT_VERSION) as box:
            inp = planner.PlannerInput(query=q, profile=st.profile, tools=list(ml.TOOLS),
                                       genres=[g for g, _ in db.genre_vocab(con)[:200]])
            box.input = inp.model_dump(mode="json")
            if not flags.use_planner:
                box.status = "skipped"
            else:
                r = planner.run(client, inp, deadline=st.deadline)
                _agent_step(box, inp, r)
                if r.status == "ok":
                    st.plan = planner.check(r.output, {g for g, _ in db.genre_vocab(con)[:200]})
                if st.plan is None:
                    box.status, box.error = "fallback", r.error or r.status if r.status != "ok" else "no usable source"
            if st.plan is None:
                st.plan = planner.fallback_plan(q)
                st.labels.append("không phân tích được yêu cầu")
            box.output = st.plan.model_dump()
        with step(t, "Q2") as box:
            st.pool, ms = execute_plan(m, st, st.plan)
            counts = {k: sum(k in c["ranks"] for c in st.pool) for k in ms}
            box.output = {"counts": counts, "pool": st.pool, "ms": ms}
        p = st.plan
        scored = verify_and_score(st, con, m, t, client, step="Q3",
                                  intent={"must": p.must, "should": p.should, "avoid": p.avoid})
        with step(t, "Q4") as box:
            bad = frozenset(x["b"] for x in scored if violates_avoid(m.books[x["b"]], m.books[x["b"]]["tags"], p.avoid))
            scored = [x for x in scored if x["b"] not in bad]
            items, reserve, notes = finish(st, m, scored, bad)
            st.items = items
            box.output = {"items": items, "reserve": reserve, "notes": notes, "dropped": sorted(bad)}
        with step(t, "Q7") as box:
            box.output = payload(st, con, feedback_version=fv, items=items, reserve=reserve)
    except Exception:
        t.end("failed")
        raise
    _end(t, st)
    return t.run_id


def run_s2(con, m, user_id: int, *, client=None, flags: Flags | None = None, query: str | None = None,
           today: date | None = None, run_id: str | None = None) -> str:
    """Stream 2: saved profile, WebScout, code filter, Verifier on web cards, fit rank. m is unused."""
    flags, today = flags or Flags(), today or date.today()
    fv = db.feedback_version(con, user_id)
    t = Trace(con, user_id, "s2", input={"user_id": user_id}, flags=flags.model_dump(), feedback_version=fv,
              run_id=run_id)
    st = RunState(t.run_id, user_id, "s2", flags, time.monotonic() + config.STREAM_BUDGET_S["s2"])
    saved = old = None  # saved: items of the latest snapshot, used when W1 fails
    finds, info, dropped, verdicts, items = [], {"queries": [], "seen_urls": []}, [], {}, []
    try:
        with step(t, "W0") as box:
            load_profile(con, st, client, box, refresh=False)
        with step(t, "W1", "llm", agent="WebScout", prompt_version=webscout.PROMPT_VERSION) as box:
            facets = webscout.top_facets(st.profile)
            inp = webscout.WebScoutInput(facets=facets, today=today)
            r, info = webscout.run(client, inp, deadline=st.deadline)
            _agent_step(box, inp, r)
            if r.status == "ok":
                finds = r.output
            else:
                box.status, box.error = "fallback", r.error or r.status
                old = db.get_snapshot(con, user_id, "s2")
                saved = old and old["output"]["items"]
                st.labels.append("kết quả lưu sẵn" if old else "chưa tìm được sách mới trên web")
            box.output = {"finds": [f.model_dump() for f in finds]}
        for i, q in enumerate(info["queries"], 1):
            with step(t, f"W1.{i}", "tool", input={"query": q["query"]}, from_steps=["W1"],
                      component="webscout") as box:
                box.output = q
        with step(t, "W2", from_steps=["W1"]) as box:
            if saved is None:
                finds, dropped = webscout.filter_finds(con, finds, seen_urls=set(info["seen_urls"]), today=today,
                                                       facet_ids={f.id for f in facets})
            else:
                box.status = "skipped"
            box.output = {"kept": [f.model_dump() for f in finds], "dropped": dropped}
        with step(t, "W3", "llm", agent="Verifier", prompt_version=verifier.PROMPT_VERSION) as box:
            if saved is not None or not flags.use_verifier or not finds:  # the Verifier raises on 0 cards
                box.status = "skipped"
            else:
                cards = [BookCard(book_id=i + 1, title=f.title, authors=f.author, genres=[], description=f.snippet)
                         for i, f in enumerate(finds)]
                inp = verifier.build_input(st.profile, None, cards)
                r = verifier.run(client, inp, deadline=st.deadline)
                _agent_step(box, inp, r)
                if r.status == "ok":
                    verdicts = r.output
                else:
                    box.status, box.error = "fallback", r.error or r.status
                    st.labels.append("chưa kiểm tra độ hợp")
            box.output = {"verdicts": {str(b): v.model_dump() for b, v in verdicts.items()}}
        with step(t, "W4") as box:
            if saved is not None:
                items, box.status = saved, "skipped"
            else:
                rows = [(f, verdicts.get(i + 1)) for i, f in enumerate(finds)]
                dropped += [f"{f.title}: không hợp với hồ sơ" for f, v in rows if v and v.fit == "contradict"]
                rows = sorted((x for x in rows if not (x[1] and x[1].fit == "contradict")),
                              key=lambda x: -score.FIT_VALUE[x[1].fit if x[1] else "ok"])  # stable on ties
                items = [{"find": f.model_dump(), "fit": v and v.fit, "reason": v.reason if v else ""}
                         for f, v in rows[:config.WEB_TOP]]
            st.items = items
            box.output = {"items": items}
        with step(t, "W5") as box:
            box.output = payload(st, con, feedback_version=fv, items=[], reserve=[])
            box.output.update(items=items, queries=info["queries"], dropped=dropped)
            if flags == Flags() and saved is None:  # keep real results over a failed run
                db.put_snapshot(con, user_id, "s2", fv, t.run_id, box.output)
    except Exception:
        t.end("failed", "kết quả lưu sẵn")
        raise
    _end(t, st)
    return t.run_id


REASONS = ("off_taste", "violates_request", "duplicate_feel", "already_known")


def on_feedback(con, m, user_id: int, book_id: int, kind: Literal["rating", "not_for_me"], *,
                rating: int | None = None, reason: str | None = None) -> dict:
    """Record feedback (F0), update the latest s1 snapshot and rerun s3 (F1). No LLM call."""
    if book_id not in m.col:
        raise ValueError(f"unknown book {book_id}")
    if kind == "rating" and rating not in range(1, 6):
        raise ValueError("rating must be 1 to 5")
    if kind == "not_for_me" and reason not in REASONS:
        raise ValueError(f"reason must be one of {REASONS}")
    if kind not in ("rating", "not_for_me"):
        raise ValueError(f"unknown kind {kind!r}")
    t = Trace(con, user_id, "feedback", input={"user_id": user_id, "book_id": book_id, "kind": kind},
              flags=Flags().model_dump(), feedback_version=db.feedback_version(con, user_id))
    try:
        with step(t, "F0", input={"book_id": book_id, "kind": kind, "rating": rating, "reason": reason}) as box:
            fv = db.add_feedback(con, user_id, book_id, kind, rating=rating, reason=reason)
            box.output = {"feedback_version": fv}
        s1 = None
        with step(t, "F1") as box:
            snap = db.get_snapshot(con, user_id, "s1")
            if snap:
                s1 = snap["output"]
                shown = any(x["b"] == book_id for x in s1["items"])
                s1["items"] = [x for x in s1["items"] if x["b"] != book_id]
                s1["reserve"] = [x for x in s1["reserve"] if x["b"] != book_id]
                if shown and s1["reserve"]:  # refill only when a shown book left, so repeats are idempotent
                    s1["items"].append(s1["reserve"].pop(0))
                if "đã cập nhật theo phản hồi" not in s1["labels"]:
                    s1["labels"].append("đã cập nhật theo phản hồi")
                s1["feedback_version"] = fv
                s1["books"] = {str(b): c for b, c in db.cards(con, [x["b"] for x in s1["items"] + s1["reserve"]]).items()}
                db.put_snapshot(con, user_id, "s1", fv, snap["run_id"], s1)
            box.output = {"s1_updated": s1 is not None}
    except Exception:
        t.end("failed")
        raise
    t.end("ok")
    run_s3(con, m, user_id)
    return {"feedback_version": fv, "s1": s1, "s3": db.get_snapshot(con, user_id, "s3")["output"]}


STREAMS = {"s3": run_s3, "s1": run_s1, "search": run_search, "s2": run_s2}


AGENTS = {"profiler": (profiler.ProfilerInput, profiler.run), "verifier": (verifier.VerifierInput, verifier.run),
          "planner": (planner.PlannerInput, planner.run)}


def replay_step(con, run_id: str, seq: int, *, client) -> dict:
    """Rerun one stored LLM step from its saved input; returns status, output, saved_output, same. Writes nothing."""
    row = con.execute("SELECT agent, input_json, output_json FROM run_steps WHERE run_id = ? AND seq = ?",
                      (run_id, seq)).fetchone()
    agent = row and row["agent"] and row["agent"].lower()
    if row is None or agent not in AGENTS or row["input_json"] is None:
        raise ValueError(f"step {seq} of run {run_id} cannot be replayed")
    cls, run = AGENTS[agent]
    inp = cls.model_validate_json(row["input_json"])
    r = run(client, inp)
    out = None
    if r.status == "ok":
        if agent == "verifier":
            out = {"verdicts": {str(b): v.model_dump() for b, v in r.output.items()}}
        elif agent == "planner":
            plan = planner.check(r.output, set(inp.genres))
            out = plan and plan.model_dump()
        else:
            uid = con.execute("SELECT user_id FROM runs WHERE run_id = ?", (run_id,)).fetchone()[0]
            out = profiler.check(r.output, {h["book_id"] for h in db.history(con, uid)})[0].model_dump()
    saved = row["output_json"] and json.loads(row["output_json"])
    return {"status": r.status, "output": out, "saved_output": saved, "same": out is not None and out == saved}


def saved_run(con, user_id: int, stream: str, *, query: str | None = None) -> str | None:
    """Run id of the stored result: the latest snapshot, or for search the latest ok/fallback run with this query."""
    if stream != "search":
        snap = db.get_snapshot(con, user_id, stream)
        return snap and snap["run_id"]
    if query is None:
        return None
    want = query.strip().casefold()
    for r in con.execute("SELECT run_id, input_json FROM runs WHERE user_id = ? AND stream = 'search'"
                         " AND status IN ('ok', 'fallback') ORDER BY rowid DESC", (user_id,)):
        if json.loads(r["input_json"]).get("query", "").strip().casefold() == want:
            return r["run_id"]
    return None


def replay_window(evs: list[dict], elapsed_ms: float) -> tuple[list[dict], bool]:
    """Events with t_ms <= elapsed_ms, and whether all of them are shown."""
    shown = [e for e in evs if e["t_ms"] <= elapsed_ms]
    return shown, len(shown) == len(evs)
