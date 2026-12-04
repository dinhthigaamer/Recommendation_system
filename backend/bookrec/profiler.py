"""Profiler agent: distills a reader's history into an evidenced ReaderProfile, with a code fallback."""
from pydantic import BaseModel

from bookrec import db
from bookrec.config import CALL_TIMEOUT_S, PROFILE_REFRESH_AFTER
from bookrec.llm import AgentOut, call
from bookrec.schemas import BookCard, Facet, ReaderProfile, clip_profile

PROMPT_VERSION = "profiler-v1"

INSTRUCTIONS = """\
You extract a reader's book preference profile for a book recommender demo. The profile is shown on screen, so every
facet must be backed by the reader's own ratings.
Input is JSON: "top" (the reader's highest-rated books), "low" (the lowest-rated books), "feedback" (the most recent
reader actions: ratings and "not_for_me" marks) and "old_profile" (the previous profile or null). Every book has a
"book_id", title, authors, genres, description and the reader's "rating" from 1 to 5.
Return:
- facets: at most 8. Each has a short id, a short English label, a polarity ("like" or "avoid") and
  evidence_book_ids. Evidence rule: evidence_book_ids may only contain book_id values that appear in the input,
  never ids you recall or guess. Use "like" for patterns in highly rated books and "avoid" for patterns in low
  rated books or "not_for_me" feedback. Every facet needs at least one evidence id.
- anchors: at most 5 book_ids from the input that best represent the reader's taste.
- summary: Vietnamese, at most 60 words, describing the reader's taste.
Keep facets from old_profile that the new data still supports. Never invent titles, authors or ids. Code checks every
id against the reader's history and drops what does not match."""


class RatedCard(BookCard):
    rating: int


class ProfilerInput(BaseModel):
    top: list[RatedCard]  # 10 highest-rated books
    low: list[RatedCard]  # 5 lowest-rated books, never in top
    feedback: list[dict]  # at most 10 most recent events
    old_profile: ReaderProfile | None


def build_input(con, user_id: int) -> ProfilerInput:
    h = db.history(con, user_id)  # rating desc, then book_id
    top, low = h[:10], h[10:][-5:]
    cards = db.cards(con, [r["book_id"] for r in top + low])
    rated = lambda rows: [RatedCard(**cards[r["book_id"]], rating=r["rating"]) for r in rows]
    old = db.get_profile(con, user_id)
    return ProfilerInput(top=rated(top), low=rated(low), feedback=db.recent_feedback(con, user_id, 10),
                         old_profile=old and ReaderProfile(**old["profile"]))


def run(client, inp: ProfilerInput, *, timeout: float = CALL_TIMEOUT_S, deadline: float | None = None) -> AgentOut:
    """One LLM call; writes nothing. The flow calls check and put_profile."""
    return call(client, instructions=INSTRUCTIONS, input=inp.model_dump_json(), schema=ReaderProfile,
                timeout=timeout, deadline=deadline)


def check(profile: ReaderProfile, history_ids: set[int]) -> tuple[ReaderProfile, list[str]]:
    """Drop evidence, facets and anchors outside the history; one note per dropped item."""
    notes, facets = [], []
    for f in profile.facets:
        keep = [b for b in f.evidence_book_ids if b in history_ids]
        notes += [f"facet {f.id}: dropped evidence id {b}" for b in f.evidence_book_ids if b not in history_ids]
        if keep:
            facets.append(f.model_copy(update={"evidence_book_ids": keep}))
        else:
            notes.append(f"facet {f.id}: dropped, no evidence left")
    anchors = [b for b in profile.anchors if b in history_ids]
    notes += [f"anchor {b}: not in history" for b in profile.anchors if b not in history_ids]
    return clip_profile(ReaderProfile(facets=facets, anchors=anchors, summary=profile.summary)), notes


def code_profile(con, user_id: int) -> ReaderProfile:
    """Fallback profile from genre counts: top 5 genres of books rated 4+ like; genres seen only at 2 or less avoid."""
    h = db.history(con, user_id)
    cnt: dict[str, int] = {}
    for r in h:
        if r["rating"] >= 4:
            for g in r["genres"]:
                cnt[g] = cnt.get(g, 0) + 1
    likes = sorted(cnt, key=lambda g: (-cnt[g], g))[:5]
    high = {g for r in h if r["rating"] >= 3 for g in r["genres"]}
    avoids = sorted({g for r in h if r["rating"] <= 2 for g in r["genres"]} - high)
    ev = lambda g, ok: [r["book_id"] for r in h if g in r["genres"] and ok(r["rating"])][:3]
    facets = ([Facet(id=g, label=g, polarity="like", evidence_book_ids=ev(g, lambda x: x >= 4)) for g in likes]
              + [Facet(id=g, label=g, polarity="avoid", evidence_book_ids=ev(g, lambda x: x <= 2)) for g in avoids])
    return clip_profile(ReaderProfile(facets=facets, anchors=[r["book_id"] for r in h[:5]],
                                      summary="Hồ sơ đơn giản dựng từ thể loại."))


def is_stale(con, user_id: int) -> bool:
    """Whether the stored profile needs a rebuild: none, a new not_for_me, 3+ new events, or a foreign history."""
    p = db.get_profile(con, user_id)
    if p is None:
        return True
    new = db.feedback_version(con, user_id) - p["feedback_version"]
    if new > 0:
        return new >= PROFILE_REFRESH_AFTER or any(
            e["kind"] == "not_for_me" for e in db.recent_feedback(con, user_id, new))
    return p["history_hash"] != db.history_hash(con, user_id)
