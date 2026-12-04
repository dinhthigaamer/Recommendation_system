"""Stream 3 and the agent's retrieval tools: classic recommenders fitted once per process from the ratings table.

Formulas are ports of app_demo/pipeline/prep.py (ucf_recs, icf_recs, mf_recs, cbf_recs), vectorised with scipy.sparse.
Every tool takes (m, ratings, *, user_id, keywords, genres, n) and returns [{"b", "score", ...evidence}], best first.
"""
import re
import sqlite3
import time
import unicodedata
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from bookrec import db

SVD_K = 200  # best NDCG@10 on validation, eval 2026-11-13
# tuned on validation by `python -m bookrec tune`, 2026-11-15
K_NEIGHBOURS = 10
K_NEIGHBOURS_ICF = 10
SOUP_REPEAT = 3
UCF_MIN_CO = 8
UCF_SHRINK = 30
MIN_CNT = 3
ICF_MIN_SUPPORT = 0.5  # sum-of-sim floor: without it, books reached only through near-zero similarities top the list


@dataclass
class Models:
    ids: np.ndarray        # catalog book ids, sorted; column j is book ids[j]
    col: dict[int, int]    # book id -> column
    users: np.ndarray      # user ids with ratings, sorted; row i is user users[i]
    row: dict[int, int]
    R: sp.csr_matrix       # raw ratings, 0 = unrated
    B: sp.csr_matrix       # 1 where rated
    Rc: sp.csr_matrix      # R minus the row mean, on rated cells only
    umean: np.ndarray
    Mn: sp.csc_matrix      # Rc with L2-normalised columns (empty columns stay 0)
    Q: np.ndarray          # TruncatedSVD components_, shape (k, n_books)
    X: sp.csr_matrix       # TF-IDF rows, one per column
    vec: TfidfVectorizer
    feat: np.ndarray
    books: dict[int, dict] # db.catalog(con)
    pop: np.ndarray        # train rating count per column


def user_ratings(con: sqlite3.Connection, user_id: int) -> dict[int, int]:
    return {b: r for b, r in con.execute("SELECT book_id, rating FROM ratings WHERE user_id = ?", (user_id,))}


def author_token(a: str) -> str:
    """ASCII-fold so the token pattern keeps names like García Márquez or Saint-Exupéry."""
    folded = unicodedata.normalize("NFKD", a).encode("ascii", "ignore").decode().lower()
    name = re.sub(r"[^a-z0-9]+", "_", folded).strip("_")
    return "author_" + name if name else ""  # non-Latin scripts fold to nothing; one shared token would fake similarity


def soup(book: dict, desc: str, repeat: int = SOUP_REPEAT) -> str:
    """TF-IDF document of a db.catalog book: genre and author tokens `repeat` times, tag tokens, lowercased description."""
    toks = [f"genre_{g.lower().replace(' ', '_')}" for g in book["genres"]] * repeat
    toks += [t for t in map(author_token, book["authors"].split(",")) if t] * repeat
    toks += [f"tag_{t.replace('-', '_')}" for t in book["tags"][:6]]  # prep.py used 6 of the 8 stored tags
    return " ".join(toks) + " " + desc.lower()


def label(w: str) -> str:
    for p, name in (("genre_", "Thể loại"), ("author_", "Tác giả"), ("tag_", "Tag")):
        if w.startswith(p):
            return f"{name}: {w[len(p):].replace('_', ' ').title() if p != 'tag_' else w[len(p):].replace('_', ' ')}"
    return f"Từ khoá: {w}"


def why(m: Models, prof: np.ndarray, i: int, k: int = 3) -> list[str]:
    """Labels of the k features that add most to the profile's similarity with book row i."""
    lo, hi = m.X.indptr[i], m.X.indptr[i + 1]
    f, prod = m.X.indices[lo:hi], prof[m.X.indices[lo:hi]] * m.X.data[lo:hi]
    return [label(m.feat[f[t]]) for t in np.argsort(-prod, kind="stable")[:k] if prod[t] > 0.001]


def tfidf(con: sqlite3.Connection, books: dict[int, dict], ids: np.ndarray, repeat: int = SOUP_REPEAT):
    """(X, vec, feat): TF-IDF over the soup of every catalog book in `ids` order."""
    desc = {b: d for b, d in con.execute("SELECT id, description FROM books")}
    vec = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=2, max_features=40000,
                          token_pattern=r"(?u)\b[a-z_][a-z0-9_]{2,}\b")
    X = vec.fit_transform([soup(books[b], desc[b], repeat) for b in ids.tolist()])  # rows are already L2-normalised
    return X, vec, vec.get_feature_names_out()


def fit(con: sqlite3.Connection, k: int = SVD_K, seed: int = 42, repeat: int = SOUP_REPEAT) -> Models:
    books = db.catalog(con)
    ids = np.array(sorted(books))
    cur = con.cursor()
    cur.row_factory = None  # plain tuples: sqlite3.Row objects for ~6M ratings cost too much memory
    a = np.fromiter(cur.execute("SELECT user_id, book_id, rating FROM ratings"),
                    dtype=[("u", np.int64), ("b", np.int64), ("r", np.float64)])
    users = np.unique(a["u"])
    R = sp.csr_matrix((a["r"], (np.searchsorted(users, a["u"]), np.searchsorted(ids, a["b"]))),
                      shape=(len(users), len(ids)))
    cnt = np.diff(R.indptr)
    umean = np.asarray(R.sum(1)).ravel() / cnt
    # B and Rc share R's sparsity, so the 0 that a rating equal to the user mean centres to stays a stored cell
    B, Rc = R.copy(), R.copy()
    B.data[:] = 1
    Rc.data -= np.repeat(umean, cnt)
    pop = np.asarray(B.sum(0)).ravel()
    X, vec, feat = tfidf(con, books, ids, repeat)
    return Models(
        ids=ids, col={int(b): j for j, b in enumerate(ids)}, users=users, row={int(u): i for i, u in enumerate(users)},
        R=R, B=B, Rc=Rc, umean=umean, Mn=normalize(Rc.tocsc(), axis=0),
        # arpack is exact: the randomized default changes the top 10 with the seed, and Q[:k] equals a k-factor fit
        Q=TruncatedSVD(k, algorithm="arpack", random_state=seed).fit(Rc).components_,
        X=X, vec=vec, feat=feat, books=books, pop=pop)


def _cols(m: Models, ratings: dict[int, int]) -> tuple[np.ndarray, np.ndarray, float]:
    """Rated columns in book id order, their ratings and the mean; ids outside the catalog are ignored."""
    bs = sorted(b for b in ratings if b in m.col)
    r = np.array([ratings[b] for b in bs], dtype=np.float64)
    return np.array([m.col[b] for b in bs], dtype=np.int64), r, r.mean() if len(r) else 0.0


def _top(sc: np.ndarray, n: int, tie: np.ndarray | None = None) -> np.ndarray:
    """Columns of the n best finite scores; ties by `tie` desc, then by column, which is book id order."""
    j = np.lexsort((-sc,) if tie is None else (-tie, -sc))[:n]
    return j[np.isfinite(sc[j])]


def svd_topk(m: Models, ratings: dict[int, int], *, user_id=None, keywords=(), genres=(), n=50, k: int | None = None) -> list[dict]:
    """prep.mf_recs with the reader folded in: p = (r - mean) @ Q.T on the rated columns."""
    cols, r, mu = _cols(m, ratings)
    Q = m.Q[:k or SVD_K]
    p = (r - mu) @ Q[:, cols].T
    if not p.any():
        return []
    sc = p @ Q
    sc[cols] = -np.inf
    sc[m.pop == 0] = -np.inf
    rated, orders, recs = set(cols.tolist()), {}, []
    for j in _top(sc, n):
        contrib = p * Q[:, j]
        f = int(np.argmax(contrib))
        if f not in orders:
            orders[f] = np.argsort(-(Q[f] * np.sign(p[f])))
        reps = [int(m.ids[i]) for i in orders[f][:len(rated) + 3] if i != j and i not in rated][:2]
        recs.append({"b": int(m.ids[j]), "score": round(float(sc[j]), 3), "f": f, "term": round(float(contrib[f]), 3),
                     "reps": reps})
    return recs


def popular_topk(m: Models, ratings, *, user_id=None, n=50, genres: list[str] | None = None) -> list[dict]:
    """Books by train rating count; with `genres`, only books carrying one of them."""
    sc = m.pop.astype(float)
    sc[m.pop == 0] = -np.inf
    sc[_cols(m, ratings)[0]] = -np.inf
    hit = [None] * len(m.ids)
    if genres is not None:
        for j, b in enumerate(m.ids.tolist()):
            hit[j] = next((g for g in genres if g in m.books[b]["genres"]), None)
            if hit[j] is None:
                sc[j] = -np.inf
    return [{"b": int(m.ids[j]), "score": float(sc[j]), "genre": hit[j], "count": int(m.pop[j])} for j in _top(sc, n)]


def popular_in_genres(m: Models, ratings, *, user_id=None, keywords=(), genres=(), n=50) -> list[dict]:
    """popular_topk over the reader's top 3 genres among books rated 4 or more."""
    cnt: dict[str, int] = {}
    for b, r in ratings.items():
        if r >= 4 and b in m.books:
            for g in m.books[b]["genres"]:
                cnt[g] = cnt.get(g, 0) + 1
    top = sorted(cnt, key=lambda g: (-cnt[g], g))[:3]
    # shortcut: no liked book with genres falls back to global popularity; revisit if eval shows it hurts cold users
    return popular_topk(m, ratings, n=n, genres=top or None)


def neighbours(m: Models, ratings: dict[int, int], user_id: int | None = None, k_neighbours: int = K_NEIGHBOURS
               ) -> list[tuple[int, float]]:
    """prep.ucf_recs neighbours: top `k_neighbours` train users by shrunk mean-centred cosine on co-rated books."""
    cols, r, mu = _cols(m, ratings)
    e, v = np.zeros(len(m.ids)), np.zeros(len(m.ids))
    e[cols], v[cols] = 1, r - mu
    co = m.B @ e
    n2 = sp.csr_matrix((m.Rc.data ** 2, m.Rc.indices, m.Rc.indptr), shape=m.Rc.shape) @ e
    # cosine over co-rated books, shrunk so neighbours with few shared books count less
    sim = (m.Rc @ v) / (np.sqrt(n2) * np.sqrt(m.B @ v ** 2) + 1e-9) * np.minimum(co, UCF_SHRINK) / UCF_SHRINK
    sim[co < UCF_MIN_CO] = 0
    if user_id in m.row:
        sim[m.row[user_id]] = 0
    return [(int(m.users[i]), float(sim[i])) for i in _top(np.where(sim > 0, sim, -np.inf), k_neighbours)]


def neighbour_likes(m: Models, nb: list[tuple[int, float]], min_rating: int = 4) -> dict[int, int]:
    c = np.asarray((m.R[[m.row[u] for u, _ in nb]] >= min_rating).sum(0)).ravel()
    return {int(m.ids[j]): int(c[j]) for j in np.flatnonzero(c)}


def ucf_topk(m: Models, ratings, *, user_id=None, keywords=(), genres=(), n=50, k_neighbours=K_NEIGHBOURS) -> list[dict]:
    """prep.ucf_recs: r_hat = mean + sum(sim * dev) / sum(sim) over neighbours who rated the book, >= MIN_CNT of them."""
    nb = neighbours(m, ratings, user_id, k_neighbours)
    if not nb:
        return []
    cols, _, mu = _cols(m, ratings)
    rows, s = [m.row[u] for u, _ in nb], np.array([x for _, x in nb])
    cnt = np.asarray(m.B[rows].sum(0)).ravel()
    den = m.B[rows].T @ s  # sims are > 0, so this is sum |sim|
    pred = np.where(cnt >= MIN_CNT, mu + (m.Rc[rows].T @ s) / np.where(den > 0, den, 1), -np.inf)
    pred[cols] = -np.inf
    top = _top(pred, n, tie=cnt)
    Rn = m.R[rows][:, top].toarray()
    return [{"b": int(m.ids[j]), "score": round(float(min(pred[j], 5)), 2), "cnt": int(cnt[j]),
             "nb": [{"u": u, "sim": round(x, 2), "r": int(v)} for (u, x), v in zip(nb, Rn[:, i]) if v][:3]}
            for i, j in enumerate(top)]


def icf_topk(m: Models, ratings, *, user_id=None, keywords=(), genres=(), n=50, k_neighbours=K_NEIGHBOURS_ICF
             ) -> list[dict]:
    """prep.icf_recs: r_hat = mean + sum(sim * dev) / sum(sim) over the `k_neighbours` most similar rated books."""
    cols, r, mu = _cols(m, ratings)
    S = (m.Mn[:, cols].T @ m.Mn).toarray()  # (rated, books)
    S[S <= 0] = 0
    top = np.argsort(-S, axis=0, kind="stable")[:k_neighbours]
    St = np.take_along_axis(S, top, 0)
    num, den, cnt = (St * (r - mu)[top]).sum(0), St.sum(0), (St > 0).sum(0)
    pred = mu + np.divide(num, den, out=np.zeros_like(num), where=den > 0)
    pred[(cnt < MIN_CNT) | (den < ICF_MIN_SUPPORT)] = -np.inf
    pred[cols] = -np.inf
    recs = []
    for j in _top(pred, n, tie=den):
        via = np.argsort(-S[:, j], kind="stable")[:2]
        recs.append({"b": int(m.ids[j]), "score": round(float(min(pred[j], 5)), 2), "support": round(float(den[j]), 2),
                     "cnt": int(cnt[j]),
                     "via": [{"b": int(m.ids[cols[i]]), "sim": round(float(S[i, j]), 2), "r": int(r[i])} for i in via]})
    return recs


def tfidf_topk(m: Models, ratings, *, user_id=None, keywords=(), genres=(), n=50) -> list[dict]:
    """prep.cbf_recs: mean-centred weighted centroid (Rocchio) of TF-IDF rows, explained by shared features + anchor."""
    cols, r, mu = _cols(m, ratings)
    w = r - mu if (r != mu).any() else np.ones_like(r)  # equal ratings centre to zero: count every rated book as liked
    prof = m.X[cols].T @ w
    if not prof.any():
        return []
    prof /= np.linalg.norm(prof)
    s = m.X @ prof
    s[cols] = -np.inf
    top, pos = _top(s, n), cols[r >= 4]
    anchor = (m.X[pos] @ m.X[top].T).toarray().argmax(0) if len(pos) else [None] * len(top)
    return [{"b": int(m.ids[j]), "score": round(float(s[j]), 3), "why": why(m, prof, j),
             "anchor": None if a is None else int(m.ids[pos[a]])} for j, a in zip(top, anchor)]


def tfidf_query(m: Models, ratings, *, user_id=None, keywords=(), genres=(), n=50) -> list[dict]:
    """Books closest to a query built from `soup` tokens: keyword k gives k and tag_k, genre g gives genre_g."""
    toks = [t for k in keywords for t in (k.lower(), "tag_" + k.lower().replace("-", "_").replace(" ", "_"))]
    toks += [f"genre_{g.lower().replace(' ', '_')}" for g in genres]
    q = m.vec.transform([" ".join(toks)])
    if not q.nnz:
        return []
    s = (m.X @ q.T).toarray().ravel()
    s[_cols(m, ratings)[0]] = -np.inf
    s[s <= 0] = -np.inf
    top = _top(s, n)
    prof = q.toarray().ravel()
    return [{"b": int(m.ids[j]), "score": round(float(s[j]), 3), "why": why(m, prof, j)} for j in top]


def tag_filter(m: Models, ratings, *, user_id=None, keywords=(), genres=(), n=50) -> list[dict]:
    """Most-rated books carrying one of `genres`."""
    return popular_topk(m, ratings, n=n, genres=list(genres))


def explain(m: Models, ratings: dict[int, int], book_ids: list[int]) -> dict[int, list[str]]:
    """TF-IDF feature labels per book, against the reader's profile built as in tfidf_topk."""
    cols, r, mu = _cols(m, ratings)
    w = r - mu if (r != mu).any() else np.ones_like(r)
    prof = m.X[cols].T @ w
    if not prof.any():
        return {}
    prof /= np.linalg.norm(prof)
    return {b: why(m, prof, m.col[b]) for b in book_ids if b in m.col}


TOOLS = {"user_cf": ucf_topk, "item_cf": icf_topk, "svd": svd_topk, "tfidf_anchor": tfidf_topk,
         "popularity": popular_in_genres, "tfidf_query": tfidf_query, "tag_filter": tag_filter}


def run_tools(m: Models, ratings, *, user_id=None, keywords=(), genres=(), names=tuple(TOOLS), n=50
              ) -> tuple[dict[str, list[dict]], dict[str, int]]:
    """(lists by tool name, milliseconds by tool name)."""
    lists, ms = {}, {}
    for name in names:
        t0 = time.perf_counter()
        lists[name] = TOOLS[name](m, ratings, user_id=user_id, keywords=keywords, genres=genres, n=n)
        ms[name] = round((time.perf_counter() - t0) * 1000)
    return lists, ms
