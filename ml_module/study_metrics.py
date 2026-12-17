"""Controlled quick-run diagnostics. No access to the live demo database."""
import numpy as np
from .data_loader import load_books_metadata, build_tfidf_matrix
from .classic_models import ContentBasedModel
from .ml_models import XGBoostRecommender


class Popularity:
    def __init__(self, train):
        # groupby sorts book IDs and a stable second sort resolves equal counts.
        self.order = train.groupby("book_id").size().sort_values(
            ascending=False, kind="stable").index.tolist()
        self.user_seen = train.groupby("user_id").book_id.agg(set).to_dict()

    def recommend(self, user_id, top_k=10, exclude_seen=True):
        seen = self.user_seen.get(user_id, set()) if exclude_seen else set()
        out = []
        for b in self.order:
            if len(out) >= top_k:
                break
            if b not in seen:
                out.append({"book_id": int(b)})
        return out


def paired(a, b, seed=42, n=10000):
    if not a or [x["user"] for x in a] != [x["user"] for x in b]:
        raise ValueError("Expected aligned, nonempty user pairs")
    d = np.array([x["ndcg"] - y["ndcg"] for x, y in zip(a, b)])
    idx = np.random.default_rng(seed).integers(len(d), size=(n, len(d)))
    lo, hi = np.quantile(d[idx].mean(axis=1), [.025, .975])
    return [float(d.mean()), float(lo), float(hi)]


def diagnostics(repo, train, val, test, books, relevant, users, details, mf, k, seed):
    from .evaluate import compute_rating_metrics, compute_ranking_metrics
    keys = [set(zip(x.user_id, x.book_id)) for x in (train, val, test)]
    if any(keys[i] & keys[j] for i, j in [(0,1),(0,2),(1,2)]):
        raise ValueError("Split overlap")
    history = train.groupby("user_id").size()
    pop = compute_ranking_metrics(Popularity(train), relevant, users, k,
                                  details=details.setdefault("Popularity", []))
    out = {"popularity": pop, "eligible": len(relevant), "min_history": int(history.min()),
           "history_bins": [int((history < 5).sum()), int(history.between(5,19).sum()),
                            int((history >= 20).sum())],
           "unrated_books": len(books) - train.book_id.nunique(),
           "paired_ndcg_weighted_minus": {key: paired(details["WeightedHybrid"], details[key], seed)
               for key in ("CBF", "StackingHybrid", "XGBoost", "Popularity")},
           "users": users, "by_model": {}, "per_user": details}
    catalog = set(books.book_id)
    for model, rows in details.items():
        ids = set(i for row in rows for i in row["ids"])
        if not ids <= catalog or any(len(r["ids"]) != k for r in rows):
            raise ValueError("Unknown item or incomplete ranking")
        out["by_model"][model] = {"distinct_books":len(ids),
            "users_hit":sum(r["hits"] > 0 for r in rows), "hits":sum(r["hits"] for r in rows)}
    retrieved = [{i["book_id"] for i in mf.recommend(u,top_k=100)} for u in users]
    out["retrieval100"] = { "users_hit":sum(bool(s & relevant[u]) for s,u in zip(retrieved,users)),
        "recall":float(np.mean([len(s & relevant[u])/len(relevant[u]) for s,u in zip(retrieved,users)]))}
    if seed == 42:
        # Same training rows, filters, metadata and hyperparameters. Disable only
        # synonym folding and compound expansion in both TF-IDF inputs.
        raw = load_books_metadata(repo, canonical=False)
        x, _ = build_tfidf_matrix(raw, canonical=False)
        out["without_label_mapping"] = {}
        for m in (ContentBasedModel(tfidf_matrix=x),
                  XGBoostRecommender(n_estimators=220,max_depth=6,learning_rate=0.08,
                                     svd_factors=20,tfidf_matrix=x,seed=seed)):
            m.fit(train,books_df=raw,**({"val_df":val} if isinstance(m,XGBoostRecommender) else {}))
            rmse, mae = compute_rating_metrics(m, test)
            out["without_label_mapping"][m.name] = dict(RMSE=rmse,MAE=mae,
                **compute_ranking_metrics(m,relevant,users,k))
    return out
