"""Offline evaluation: eval.db with held-out ratings, arms B1-B5t scored on the full catalog."""
import dataclasses
import sqlite3
import time
from collections import Counter
from pathlib import Path

import numpy as np

from bookrec import config, ml, rank

COLD_KEEP = 5
SVD_KS = (50, 100, 200)
FUSED = ("svd", "item_cf", "user_cf", "tfidf_anchor", "popularity")
GRID = {"k_neighbours_ucf": (10, 25, 50), "k_neighbours_icf": (10, 25, 50), "svd_k": (50, 100, 200),
        "soup_repeat": (1, 2, 3), "rrf_k": (10, 60, 100), "source_n": (50, 100)}


def make_eval_db(src: Path, dst: Path, *, n_val=300, n_test=700, n_cold=300, frac=0.2, seed=42,
                 order: str = "random") -> dict:
    """Copy src to dst and move frac of each sampled user's ratings into a heldout table."""
    t0 = time.perf_counter()
    dst = Path(dst)
    if dst.exists():
        raise FileExistsError(dst)
    if order not in ("random", "time"):
        raise ValueError(order)
    tmp = dst.with_name(dst.name + ".tmp")
    tmp.unlink(missing_ok=True)
    src_con = sqlite3.connect(Path(src).resolve().as_uri() + "?mode=ro", uri=True)
    con = sqlite3.connect(tmp)
    try:
        src_con.backup(con)
        rng = np.random.default_rng(seed)
        users = [u for (u,) in con.execute("SELECT DISTINCT user_id FROM ratings ORDER BY user_id")]
        splits = ["validation"] * n_val + ["test"] * n_test + ["cold"] * n_cold
        heldout, drop = [], []
        for uid, split in zip(rng.choice(users, len(splits), replace=False).tolist(), splits):
            rows = con.execute("SELECT book_id, rating FROM ratings WHERE user_id = ? ORDER BY rowid",
                               (uid,)).fetchall()
            n_hold = max(1, round(frac * len(rows)))
            # ratings.rowid follows ratings.csv order, so reversed rowid puts the latest rows first
            idx = rng.permutation(len(rows)) if order == "random" else np.arange(len(rows))[::-1]
            hold, train = idx[:n_hold], idx[n_hold:]
            heldout += [(uid, rows[j][0], rows[j][1], split) for j in hold]
            drop += [(uid, rows[j][0]) for j in hold]
            if split == "cold":
                drop += [(uid, rows[j][0]) for j in rng.permutation(train)[COLD_KEEP:]]
        with con:
            for t in ("run_events", "run_steps", "runs", "profiles", "feedback_events", "snapshots"):
                con.execute(f"DELETE FROM {t}")  # copied traces and profiles would carry test data into the eval
            con.execute("CREATE TABLE heldout (user_id INTEGER NOT NULL, book_id INTEGER NOT NULL,"
                        " rating INTEGER NOT NULL, split TEXT NOT NULL, PRIMARY KEY (user_id, book_id))")
            con.executemany("INSERT INTO heldout VALUES (?, ?, ?, ?)", heldout)
            con.executemany("DELETE FROM ratings WHERE user_id = ? AND book_id = ?", drop)
    finally:
        con.close()
        src_con.close()
    tmp.rename(dst)
    return {"validation": n_val, "test": n_test, "cold": n_cold, "heldout": len(heldout),
            "seconds": round(time.perf_counter() - t0, 1)}


def load_users(con: sqlite3.Connection, split: str) -> dict[int, dict]:
    """uid -> {"train": {b: r}, "pos": held-out rated 4+, "neg": held-out rated 2 or less}; no positives, skipped."""
    pos: dict[int, set[int]] = {}
    neg: dict[int, set[int]] = {}
    for u, b, r in con.execute("SELECT user_id, book_id, rating FROM heldout WHERE split = ?", (split,)):
        if r >= 4:
            pos.setdefault(u, set()).add(b)
        elif r <= 2:
            neg.setdefault(u, set()).add(b)
    return {u: {"train": ml.user_ratings(con, u), "pos": p, "neg": neg.get(u, set())} for u, p in sorted(pos.items())}


def length_groups(users: dict[int, dict]) -> dict[int, str]:
    """Equal thirds by (train rating count, user id): short, medium, long."""
    order = sorted(users, key=lambda u: (len(users[u]["train"]), u))
    return {u: ("short", "medium", "long")[i * 3 // len(order)] for i, u in enumerate(order)}


def llm_users(users: dict[int, dict], n: int = 300, seed: int = 42) -> list[int]:
    """n // 3 users per length group, drawn with a fixed seed, sorted by id."""
    rng, g, picked = np.random.default_rng(seed), length_groups(users), []
    for name in ("short", "medium", "long"):
        members = sorted(u for u in users if g[u] == name)
        picked += rng.choice(members, min(n // 3, len(members)), replace=False).tolist()
    return sorted(picked)


def recall_at(ranked: list[int], pos: set[int], k: int = 10) -> float:
    return len(set(ranked[:k]) & pos) / len(pos)


def ndcg_at(ranked: list[int], pos: set[int], k: int = 10) -> float:
    dcg = sum(1 / np.log2(i + 2) for i, b in enumerate(ranked[:k]) if b in pos)
    return float(dcg / sum(1 / np.log2(i + 2) for i in range(min(k, len(pos)))))


def hit_at(ranked: list[int], pos: set[int], k: int = 10) -> float:
    return float(bool(set(ranked[:k]) & pos))


def pop_share(lists: list[list[int]], pop: dict[int, int]) -> float:
    """Share of recommended books that sit in the 10% most-rated train books; 0.0 when nothing was recommended."""
    top = set(sorted(pop, key=lambda b: (-pop[b], b))[:max(1, len(pop) // 10)])
    recs = [b for x in lists for b in x]
    return sum(b in top for b in recs) / len(recs) if recs else 0.0


def genre_count(ranked: list[int], books: dict[int, dict]) -> int:
    return len({g for b in ranked[:10] for g in books[b]["genres"]})


def disliked_rate(ranked: list[int], neg: set[int], k: int = 10) -> float:
    return len(set(ranked[:k]) & neg) / len(ranked[:k]) if ranked else 0.0


def coverage(lists: list[list[int]], n_items: int) -> float:
    return len(set().union(*lists)) / n_items


def novelty(lists: list[list[int]], pop: dict[int, int], n_users: int) -> float:
    """Mean self-information of recommended books; 0.0 when nothing was recommended."""
    v = [-np.log2((pop[b] + 1) / (n_users + 1)) for x in lists for b in x]
    return float(np.mean(v)) if v else 0.0


def paired_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 1000, seed: int = 42) -> tuple[float, float, float]:
    """Mean of b - a and its 95% bootstrap interval, resampling users with replacement."""
    d = np.asarray(b, float) - np.asarray(a, float)
    boot = d[np.random.default_rng(seed).integers(0, len(d), (n_boot, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def _fused(tool_lists, users, books, weights=None, k: int | None = None) -> dict[int, list[int]]:
    return {u: [c["b"] for c in rank.fuse(tool_lists[u], books, set(x["train"]), weights=weights, k=k or config.RRF_K)]
            for u, x in users.items()}


def _mean_ndcg(ranked: dict[int, list[int]], users: dict[int, dict]) -> float:
    return float(np.mean([ndcg_at(ranked[u], x["pos"]) for u, x in users.items()]))


def tune_rrf(tool_lists: dict[int, dict[str, list[dict]]], users: dict[int, dict], books: dict[int, dict],
             grid=(0.0, 0.5, 1.0, 2.0), passes: int = 2, k: int | None = None) -> dict[str, float]:
    """Coordinate ascent on tool weights from all 1.0, maximising mean NDCG@10 of the fused list."""
    w = dict.fromkeys(next(iter(tool_lists.values())), 1.0)
    best = _mean_ndcg(_fused(tool_lists, users, books, w, k), users)
    for _ in range(passes):
        for t in w:
            for g in grid:
                s = _mean_ndcg(_fused(tool_lists, users, books, {**w, t: g}, k), users)
                if s > best:  # strict, so ties keep the current weight
                    best, w = s, {**w, t: g}
    return w


def _max_author(ranked: list[int], books: dict[int, dict]) -> int:
    return max(Counter(books[b]["authors"].split(", ")[0].lower() for b in ranked[:10]).values(), default=0)


def evaluate(m: ml.Models, users: dict[int, dict], *, svd_ks=SVD_KS, groups: dict[int, str] | None = None,
             tune: bool = False) -> dict:
    """Score arms B1-B5t per group (length thirds unless `groups` is given); `m` needs at least max(svd_ks) factors.

    tune=True fits the B5t weights on these users (validation only); the default tune=False scores B5t with config.RRF_WEIGHTS.
    """
    if max(svd_ks) > len(m.Q):
        raise ValueError(f"svd_ks {svd_ks} needs a model fitted with k >= {max(svd_ks)}, got {len(m.Q)}")
    tool_lists, ranked = {}, {}
    for u, x in users.items():
        tr = x["train"]
        tool_lists[u] = ml.run_tools(m, tr, user_id=u, names=FUSED, n=config.SOURCE_N)[0]
        arms = {"B1 popularity": ml.popular_topk(m, tr, n=10), "B2 user_cf": tool_lists[u]["user_cf"],
                "B2 item_cf": tool_lists[u]["item_cf"],
                **{f"B3 svd@{k}": ml.svd_topk(m, tr, n=10, k=k) for k in svd_ks}, "B4 tfidf": tool_lists[u]["tfidf_anchor"]}
        ranked[u] = {a: [y["b"] for y in v] for a, v in arms.items()}
    weights = tune_rrf(tool_lists, users, m.books) if tune else dict(config.RRF_WEIGHTS)
    for arm, w in (("B5 rrf", None), ("B5t rrf tuned", weights)):
        for u, pool in _fused(tool_lists, users, m.books, w).items():
            ranked[u][arm] = pool
    pop, by_group = dict(zip(m.ids.tolist(), m.pop.tolist())), {}
    for u, name in (groups or length_groups(users)).items():
        by_group.setdefault(name, []).append(u)
    out = {}
    for g, us in sorted(by_group.items()):
        arms, nd = {}, {}
        for arm in ranked[us[0]]:
            lists = [ranked[u][arm] for u in us]
            nd[arm] = np.array([ndcg_at(r, users[u]["pos"]) for u, r in zip(us, lists)])
            arms[arm] = {"ndcg10": nd[arm].mean(),
                         "recall10": np.mean([recall_at(r, users[u]["pos"]) for u, r in zip(us, lists)]),
                         "hit10": np.mean([hit_at(r, users[u]["pos"]) for u, r in zip(us, lists)]),
                         "coverage": coverage([r[:10] for r in lists], len(m.ids)),
                         "novelty": novelty([r[:10] for r in lists], pop, len(m.users)),
                         "pop_share": pop_share([r[:10] for r in lists], pop),
                         "genres": np.mean([genre_count(r, m.books) for r in lists]),
                         "disliked": np.mean([disliked_rate(r, users[u]["neg"]) for u, r in zip(us, lists)]),
                         "max_author": np.mean([_max_author(r, m.books) for r in lists])}
            if arm.startswith("B5"):
                arms[arm]["pool_recall30"] = np.mean([recall_at(r, users[u]["pos"], 30) for u, r in zip(us, lists)])
            arms[arm] = {k: round(float(v), 4) for k, v in arms[arm].items()}
        best = max((a for a in arms if a[:2] in ("B2", "B3", "B4")), key=lambda a: arms[a]["ndcg10"])
        out[g] = {"n": len(us), "arms": arms, "best_ml": best,
                  "b5_vs_best": [round(v, 4) for v in paired_ci(nd[best], nd["B5 rrf"])]}
    return {"weights": weights, "weights_source": "tuned on this split" if tune else "config.RRF_WEIGHTS, tuned on validation",
            "groups": out}


def report(result: dict) -> str:
    """Markdown: one arm table per group."""
    lines = [f"B5t weights ({result['weights_source']}): {result['weights']}"]
    cols = ("ndcg10", "recall10", "hit10", "pool_recall30", "coverage", "novelty", "pop_share", "genres", "disliked",
            "max_author")
    for g, x in result["groups"].items():
        d, lo, hi = x["b5_vs_best"]
        lines += ["", f"## {g} (n = {x['n']})", "",
                  ("| arm | NDCG@10 | Recall@10 | Hit@10 | Pool R@30 | coverage | novelty | pop share | genres | disliked |"
                   " max author |"), "|---|---|---|---|---|---|---|---|---|---|---|"]
        lines += [f"| {a} | " + " | ".join(f"{v[c]:.4f}" if c in v else "-" for c in cols) + " |"
                  for a, v in x["arms"].items()]
        lines += ["", f"B5 rrf minus best single tool ({x['best_ml']}): NDCG@10 {d:+.4f}, 95% CI [{lo:+.4f}, {hi:+.4f}]"]
    return "\n".join(lines)


def _pick(scores: dict, current):
    """Value with the best score; a tie keeps `current`."""
    return max(scores, key=lambda v: (scores[v], v == current))


def tune_baselines(con: sqlite3.Connection, users: dict[int, dict], *, grid: dict = GRID) -> dict:
    """Tune B2-B5 one parameter at a time on `users` (validation), others held at their current values.

    Model parameters maximise the mean NDCG@10 of that model's own list; rrf_k and source_n that of the fused list
    under the tuned weights. Returns {"params", "weights", "table": [{"param", "value", "ndcg10"}]}.
    """
    t0, table, params = time.perf_counter(), [], {}
    cur = {"k_neighbours_ucf": ml.K_NEIGHBOURS, "k_neighbours_icf": ml.K_NEIGHBOURS_ICF, "svd_k": ml.SVD_K,
           "soup_repeat": ml.SOUP_REPEAT, "rrf_k": config.RRF_K, "source_n": config.SOURCE_N}

    def run(param, values, score):
        scores = {}
        for v in values:
            scores[v] = score(v)
            table.append({"param": param, "value": v, "ndcg10": round(scores[v], 4)})
        params[param] = _pick(scores, cur[param])
        print(f"{param}: {params[param]} ({time.perf_counter() - t0:.0f}s)", flush=True)

    def own(m, tool, **kw):
        return float(np.mean([ndcg_at([y["b"] for y in tool(m, x["train"], user_id=u, n=10, **kw)], x["pos"])
                              for u, x in users.items()]))

    m = ml.fit(con, k=max(grid.get("svd_k", (cur["svd_k"],))), repeat=cur["soup_repeat"])
    for p, tool in (("k_neighbours_ucf", ml.ucf_topk), ("k_neighbours_icf", ml.icf_topk)):
        if p in grid:
            run(p, grid[p], lambda v, tool=tool: own(m, tool, k_neighbours=v))
    if "svd_k" in grid:
        run("svd_k", grid["svd_k"], lambda v: own(m, ml.svd_topk, k=v))
    if "soup_repeat" in grid:
        def tf(v):
            X, vec, feat = ml.tfidf(con, m.books, m.ids, v)
            return own(dataclasses.replace(m, X=X, vec=vec, feat=feat), ml.tfidf_topk)
        run("soup_repeat", grid["soup_repeat"], tf)
        X, vec, feat = ml.tfidf(con, m.books, m.ids, params["soup_repeat"])
        m = dataclasses.replace(m, X=X, vec=vec, feat=feat)
    n_max = max((*grid.get("source_n", ()), cur["source_n"]))
    kw = {"k_neighbours_ucf": params.get("k_neighbours_ucf", cur["k_neighbours_ucf"]),
          "k_neighbours_icf": params.get("k_neighbours_icf", cur["k_neighbours_icf"])}
    svd_k = params.get("svd_k", min(cur["svd_k"], len(m.Q)))
    tool_lists = {}
    for u, x in users.items():
        tr = x["train"]
        tool_lists[u] = {"svd": ml.svd_topk(m, tr, user_id=u, n=n_max, k=svd_k),
                         "item_cf": ml.icf_topk(m, tr, user_id=u, n=n_max, k_neighbours=kw["k_neighbours_icf"]),
                         "user_cf": ml.ucf_topk(m, tr, user_id=u, n=n_max, k_neighbours=kw["k_neighbours_ucf"]),
                         "tfidf_anchor": ml.tfidf_topk(m, tr, user_id=u, n=n_max),
                         "popularity": ml.popular_in_genres(m, tr, user_id=u, n=n_max)}

    def cut(n):
        return {u: {t: v[:n] for t, v in ls.items()} for u, ls in tool_lists.items()}

    n0, k0 = cur["source_n"], cur["rrf_k"]
    weights = tune_rrf(cut(n0), users, m.books, k=k0)
    if "rrf_k" in grid:
        run("rrf_k", grid["rrf_k"], lambda v: _mean_ndcg(_fused(cut(n0), users, m.books, weights, v), users))
    k1 = params.get("rrf_k", k0)
    if "source_n" in grid:
        run("source_n", grid["source_n"], lambda v: _mean_ndcg(_fused(cut(v), users, m.books, weights, k1), users))
    n1 = params.get("source_n", n0)
    weights = tune_rrf(cut(n1), users, m.books, k=k1)
    table.append({"param": "rrf_weights", "value": weights,
                  "ndcg10": round(_mean_ndcg(_fused(cut(n1), users, m.books, weights, k1), users), 4)})
    return {"params": params, "weights": weights, "table": table}


def tune_report(res: dict, n_users: int) -> str:
    """Markdown: one table per tuned parameter, the chosen values, and the parameters left untuned."""
    lines = [f"# Baseline tuning (validation, n = {n_users})", "", "Chosen: " + ", ".join(f"{k} = {v}" for k, v in res["params"].items()),
             "", f"RRF weights: {res['weights']}"]
    for p in dict.fromkeys(r["param"] for r in res["table"] if r["param"] != "rrf_weights"):
        lines += ["", f"## {p}", "", "| value | NDCG@10 |", "|---|---|"]
        lines += [f"| {r['value']}{' (chosen)' if r['value'] == res['params'][p] else ''} | {r['ndcg10']:.4f} |"
                  for r in res["table"] if r["param"] == p]
    lines += ["", "## Not tuned", "",
              "- svd_k only: TruncatedSVD has no regularisation or epochs.",
              "- B2 similarity measure: the code has only cosine, so there is nothing to compare.",
              "- B4 tag weight: tag tokens keep a fixed weight of 1 in the TF-IDF soup.",
              "- popularity, UCF_SHRINK, UCF_MIN_CO, MIN_CNT, ICF_MIN_SUPPORT and the author cap keep their set values."]
    return "\n".join(lines)
