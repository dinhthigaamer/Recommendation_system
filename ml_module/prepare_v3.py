"""Build the serving matrices and measure paired, fixed-weight ablations."""
import json
import re
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits
from .classic_models import SparseUserCF, SparseItemCF, ContentBasedModel
from .data_loader import load_and_split_data, build_tfidf_matrix
from .ml_models import BiasedMFModel
from .study_metrics import paired

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "ml_module/results"
NAMES = ("UCF", "Item-CF", "MF", "CBF")


def export(models, x, weights):
    u, i, m, c = models
    assert all(np.array_equal(u.all_book_ids, a.all_book_ids) for a in models)
    arrays = dict(ids=np.asarray(m.all_book_ids, dtype=int), mu=m.mu, Q=m.Q, bias=m.b_i,
                  users=np.asarray(sorted(u.user2idx, key=u.user2idx.get), dtype=int),
                  weights=weights)
    for key, matrix in zip("RBSX", (u.R_centered, u.B, i.S_topk, x)):
        matrix = matrix.tocsr()
        for prop in ("data", "indices", "indptr", "shape"):
            arrays[key + prop] = getattr(matrix, prop)
    np.savez_compressed(ROOT / "backend/live_v3.npz", **arrays)


def metrics(ids, truth):
    hit = np.array([b in truth for b in ids])
    k = len(ids)
    discount = 1 / np.log2(np.arange(2, k+2))
    return dict(ndcg=float(hit @ discount / discount[:len(truth)].sum()),
                recall=float(hit.sum()/len(truth)), precision=float(hit.mean()),
                hr=float(hit.any()))


def diversity(ids, meta):
    def series(book):
        match = re.search(r"\(([^()#]+?)[, ]+#\s*\d", book.title)
        return match.group(1).strip().casefold() if match else None
    rows = [meta[b] for b in ids]
    series_ids = [s for b in rows if (s := series(b))]
    return dict(authors=len({b.authors.split(",")[0].strip() for b in rows}),
                genres=len({g for b in rows for g in b.genres}),
                repeat_series=len(series_ids)-len(set(series_ids)))


def run(seed, x):
    print("seed", seed, flush=True)
    ref = json.loads((RESULT / f"quick_{seed}.json").read_text(encoding="utf-8"))
    train, val, test, books = load_and_split_data(ROOT, max_users=2000, seed=seed)
    if x is None:
        x, _ = build_tfidf_matrix(books)
    models = [SparseUserCF(k_neighbors=25, min_common=3, shrinkage=30.0),
              SparseItemCF(k_neighbors=25, min_support=0.5),
              BiasedMFModel(n_factors=50, lr=.01, reg=1e-4, epochs=12, seed=seed),
              ContentBasedModel(tfidf_matrix=x)]
    for model in models:
        print(model.name, flush=True)
        model.fit(train, books_df=books)
    w = np.array([ref["weighted_hybrid_weights"][k] for k in NAMES])
    if seed == 42:
        export(models, x, w)
    variants = {"full": w, "equal": np.ones(4)/4}
    for j, key in enumerate(NAMES):
        reduced = w.copy()
        reduced[j] = 0
        variants["minus_"+key] = reduced / reduced.sum()
    meta = {int(b.book_id): b for b in books.itertuples()}
    truth = test[test.rating >= 4].groupby("user_id").book_id.agg(set).to_dict()
    ids = np.asarray(models[0].all_book_ids)
    out = {name: [] for name in variants}
    pred = [m.predict_batch(test.user_id.to_numpy(), test.book_id.to_numpy()) for m in models]
    def mix(v, scores):
        return sum(float(a) * p for a,p in zip(v, scores))
    for uid in ref["study"]["users"]:
        scores = [m.score_all_items(uid) for m in models]
        seen = np.isin(ids, list(models[0].user_seen[uid]))
        for key, v in variants.items():
            a = mix(v, scores)
            a = np.clip(a[~seen], 1, 5)
            p = np.argpartition(a, -10)[-10:]
            top = ids[~seen][p[np.argsort(a[p])[::-1]]].tolist()
            out[key].append(dict(user=uid, ids=top, **metrics(top, truth[uid]), **diversity(top, meta)))
    result = {}
    for key,v in variants.items():
        rows = out[key]
        summary = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k not in ("ids","user")}
        summary["rmse"] = float(np.sqrt(np.mean((mix(v, pred)-test.rating.to_numpy())**2)))
        print(key, summary["ndcg"], summary["rmse"])
        result[key] = dict(weights=v.tolist(), mean=summary, paired_full_minus=paired(out["full"],rows,seed), rows=rows)
    original = ref["study"]["per_user"]["WeightedHybrid"]
    result["full"]["identical_top10"] = sum(a["ids"] == b["ids"] for a,b in zip(original,out["full"]))
    print("Same rankings",result["full"]["identical_top10"])
    return result, x


if __name__ == "__main__":
    x, data = None, {}
    with threadpool_limits(limits=2):
        for seed in [42, 43, 44]:
            data[seed], x = run(seed, x)
            (RESULT / "ablation_v3.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
