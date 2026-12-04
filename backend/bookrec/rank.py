"""Candidate pool: weighted reciprocal-rank fusion of the default tool lists."""
from bookrec import config, ml

MAX_PER_AUTHOR = 2  # keeps the pool from becoming one series


def fuse(lists: dict[str, list[dict]], books: dict[int, dict], read: set[int], *,
         weights: dict[str, float] | None = None, avoid: set[str] = frozenset(),
         nb_likes: dict[int, int] | None = None, k: int = config.RRF_K, pool: int = config.POOL,
         max_per_author: int = MAX_PER_AUTHOR) -> list[dict]:
    """Weighted reciprocal-rank fusion of tool lists into at most `pool` cards."""
    cards: dict[int, dict] = {}
    for tool, items in lists.items():
        w = (weights or {}).get(tool, 1.0)
        if not w:
            continue
        for rank, x in enumerate(items, 1):
            c = cards.setdefault(x["b"], {"b": x["b"], "rrf": 0.0, "ranks": {},
                                          "nb_likes": (nb_likes or {}).get(x["b"], 0)})
            c["rrf"] += w / (k + rank)
            c["ranks"][tool] = rank
    per_author, out = {}, []
    # rounded so sums added in different orders still tie and fall back to the id
    for c in sorted(cards.values(), key=lambda c: (-round(c["rrf"], 9), c["b"])):
        if len(out) >= pool:
            break
        x = books[c["b"]]
        first = x["authors"].split(", ")[0].lower()
        if c["b"] in read or avoid & set(x["genres"]) or per_author.get(first, 0) >= max_per_author:
            continue
        per_author[first] = per_author.get(first, 0) + 1
        out.append(c)
    return out


def default_pool(m: ml.Models, ratings: dict[int, int], *, user_id: int | None = None,
                 blocked: frozenset[int] = frozenset(), weights: dict[str, float] | None = None,
                 pool: int = config.POOL, avoid: frozenset[str] = frozenset(),
                 max_per_author: int = MAX_PER_AUTHOR) -> tuple[list[dict], dict[str, list[dict]], dict[str, int]]:
    """(candidate cards, lists by tool, milliseconds by tool) from DEFAULT_SOURCES; weights default to config.RRF_WEIGHTS."""
    lists, ms = ml.run_tools(m, ratings, user_id=user_id, names=config.DEFAULT_SOURCES, n=config.SOURCE_N)
    cards = fuse(lists, m.books, set(ratings) | blocked, weights=config.RRF_WEIGHTS if weights is None else weights,
                 avoid=avoid, pool=pool, max_per_author=max_per_author)
    return cards, lists, ms
