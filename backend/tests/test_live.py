"""Real OpenAI probes; skipped unless BOOKREC_LIVE=1."""
import os
from datetime import date
from pathlib import Path

import pytest

from bookrec import db, llm, profiler, verifier, webscout
from bookrec.schemas import BookCard, WebFinds

pytestmark = pytest.mark.skipif(os.environ.get("BOOKREC_LIVE") != "1", reason="set BOOKREC_LIVE=1 for real API calls")
USER = 2043


@pytest.fixture(scope="module")
def con():
    c = db.connect(Path(__file__).resolve().parent.parent / "bookrec.db")
    yield c
    c.close()


def test_live_verifier_enum(con):
    ids = [r[0] for r in con.execute(
        "SELECT id FROM books WHERE id NOT IN (SELECT book_id FROM ratings WHERE user_id = ?)"
        " ORDER BY ratings_count DESC LIMIT 30", (USER,))]
    cards = db.cards(con, ids)
    inp = verifier.build_input(profiler.code_profile(con, USER), None, [BookCard(**cards[i]) for i in ids])
    r = verifier.run(llm.make_client(), inp)
    print(f"\nverifier: status={r.status} ms={r.ms} tokens_in={r.tokens_in} tokens_out={r.tokens_out} "
          f"verdicts={len(r.output or {})} error={r.error}")
    assert r.status == "ok"
    assert set(r.output) <= set(ids)


def test_live_webscout(con):
    facets = webscout.top_facets(profiler.code_profile(con, USER))
    today = date.today()
    r, info = webscout.run(llm.make_client(timeout=25), webscout.WebScoutInput(facets=facets, today=today))
    kept, drops = webscout.filter_finds(con, r.output or [], seen_urls=set(info["seen_urls"]), today=today,
                                        facet_ids={f.id for f in facets})
    print(f"\nwebscout: status={r.status} ms={r.ms} searches={len(info['queries'])} finds={len(r.output or [])} "
          f"kept={len(kept)} drops={drops} tokens_in={r.tokens_in} tokens_out={r.tokens_out} error={r.error}")
    assert r.status == "ok"
    assert kept


def test_live_single_call_web_schema():
    try:
        resp = llm.make_client(timeout=25).responses.parse(
            model=llm.MODEL, input="Find one book published in 2026 and give its title, author, year and source URL.",
            tools=[{"type": "web_search"}], text_format=WebFinds, max_output_tokens=4000)
        print(f"\nsingle call web+schema: ok, status={resp.status} parsed={resp.output_parsed is not None}")
    except Exception as e:
        print(f"\nsingle call web+schema: error {type(e).__name__}: {e}")
