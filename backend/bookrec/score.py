"""Alpha scorer: blends fused rank with Verifier fit, then the final id check."""
from bookrec import config
from bookrec.schemas import Verdict

FIT_VALUE = {"strong": 1.0, "ok": 0.6, "weak": 0.3, "contradict": 0.0}


def score(pool: list[dict], verdicts: dict[int, Verdict], *, alpha: float,
          rejected: frozenset[int] = frozenset()) -> list[dict]:
    """Rank the pool by (1-alpha)*rrf_norm + alpha*fit; a missing verdict counts as ok."""
    top_rrf = max((c["rrf"] for c in pool), default=0) or 1.0
    out = []
    for c in pool:
        v = verdicts.get(c["b"])
        if c["b"] in rejected or (v and v.fit == "contradict" and v.violated):
            continue
        rrf_norm = c["rrf"] / top_rrf
        out.append({"b": c["b"], "final": (1 - alpha) * rrf_norm + alpha * FIT_VALUE[v.fit if v else "ok"],
                    "rrf_norm": rrf_norm, "fit": v.fit if v else None, "reason": v.reason if v else "",
                    "matched_facets": list(v.matched_facets) if v else [], "ranks": c["ranks"], "_rrf": c["rrf"]})
    out.sort(key=lambda x: (-round(x["final"], 9), -x["_rrf"], x["b"]))
    for x in out:
        del x["_rrf"]
    return out


def final_check(ranked: list[dict], *, valid_ids: set[int], blocked: set[int], top: int = config.TOP
                ) -> tuple[list[dict], list[dict], list[str]]:
    """Drop unknown, blocked and duplicate ids; return (top, up to 10 reserve, notes)."""
    seen: set[int] = set()
    kept = []
    for x in ranked:
        if x["b"] in valid_ids and x["b"] not in blocked and x["b"] not in seen:
            seen.add(x["b"])
            kept.append(x)
    notes = []
    if len(ranked) > len(kept):
        notes.append(f"đã bỏ {len(ranked) - len(kept)} cuốn không hợp lệ")
    if len(kept) < top:
        notes.append("thiếu sách")
    return kept[:top], kept[top:top + 10], notes


def explanation_ok(item: dict, facet_ids: set[str]) -> bool:
    """True when the item has a reason and every matched facet is a known facet id."""
    return bool(item["reason"]) and set(item["matched_facets"]) <= facet_ids
