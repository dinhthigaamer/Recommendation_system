"""Bridge between `ml_module` (XGBoost, WeightedHybrid, StackingHybrid) and the Web K3 backend."""
from __future__ import annotations

import json
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from bookrec import config, db


def load_cache(path: Path) -> dict[str, Any]:
    """Load precomputed ML/Hybrid recommendations JSON if present, else empty dict."""
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def build_cache(
    repo_dir: Path,
    out_path: Path,
    users: Iterable[int] = config.DEMO_USERS,
    top_k: int = 30,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit ml_module models on mode=quick anchored on demo users and export Top-K per user."""
    repo_str = str(repo_dir.resolve())
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)

    from ml_module.classic_models import ContentBasedModel, SparseItemCF, SparseUserCF
    from ml_module.data_loader import build_tfidf_matrix, load_and_split_data
    from ml_module.hybrid_models import StackingHybridRecommender, WeightedHybridRecommender
    from ml_module.ml_models import BiasedMFModel, XGBoostRecommender

    t0 = time.perf_counter()
    target_users = [int(u) for u in users]
    train_df, val_df, _test_df, books_df = load_and_split_data(
        repo_dir, max_users=2000, val_ratio=0.1, test_ratio=0.1, seed=seed, anchor_users=target_users
    )
    tfidf_matrix, _ = build_tfidf_matrix(books_df, max_features=12000)

    ucf = SparseUserCF(k_neighbors=25, min_common=3, shrinkage=30.0).fit(train_df, books_df=books_df)
    item_cf = SparseItemCF(k_neighbors=25, min_support=0.5).fit(train_df, books_df=books_df)
    cbf = ContentBasedModel(tfidf_matrix=tfidf_matrix).fit(train_df, books_df=books_df)
    mf = BiasedMFModel(n_factors=50, lr=0.01, reg=1e-4, epochs=12, seed=seed).fit(
        train_df, books_df=books_df, val_df=val_df
    )
    xgb_model = XGBoostRecommender(
        n_estimators=220,
        max_depth=6,
        learning_rate=0.08,
        svd_factors=20,
        tfidf_matrix=tfidf_matrix,
        seed=seed,
    ).fit(train_df, books_df=books_df, val_df=val_df)

    base_dict = {"UCF": ucf, "Item-CF": item_cf, "MF": mf, "CBF": cbf}
    weighted = WeightedHybridRecommender(models=base_dict).fit(train_df, books_df=books_df, val_df=val_df)
    stacking = StackingHybridRecommender(models=base_dict).fit(train_df, books_df=books_df, val_df=val_df)

    # Read full ratings.csv for the target users so val/test books never leak into demo recs.
    ratings_full = pd.read_csv(
        repo_dir / "data" / "ratings.csv",
        usecols=["user_id", "book_id"],
        dtype={"user_id": np.int32, "book_id": np.int32},
    )
    full_seen: dict[int, set[int]] = {
        uid: set(ratings_full.loc[ratings_full["user_id"] == uid, "book_id"].tolist())
        for uid in target_users
    }

    genres_by_bid: dict[int, list[str]] = {
        int(row["book_id"]): list(row["genres"] or []) for _, row in books_df.iterrows()
    }
    all_bids = weighted.all_book_ids

    stack_w = stacking.meta_weights()
    models_meta = {
        "weighted": {
            "label": "WeightedHybrid",
            "subtitle": (
                "Tổ hợp tuyến tính: "
                + " + ".join(f"{w:.2f}·{k}" for k, w in weighted.weights.items() if w > 0)
            ),
            "metric": "Top-30 tính sẵn · lọc theo phản hồi",
            "weights": {k: round(float(v), 4) for k, v in weighted.weights.items()},
        },
        "stacking": {
            "label": "StackingHybrid",
            "subtitle": (
                "Meta-model Ridge ("
                + ", ".join(f"{k}: {v:.3f}" for k, v in stack_w.items() if k != "intercept")
                + f", intercept: {stack_w.get('intercept', 0.0):.3f})"
            ),
            "metric": "Top-30 tính sẵn · lọc theo phản hồi",
            "weights": {k: round(float(v), 4) for k, v in stack_w.items()},
        },
        "xgboost": {
            "label": "XGBoost",
            "subtitle": "Gradient Boosted Trees (13 đặc trưng: cbf_cosine, genre_affinity, svd_score...)",
            "metric": "Top-30 tính sẵn · lọc theo phản hồi",
        },
    }

    users_out: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for uid in target_users:
        seen = full_seen.get(uid, set())
        seen_mask = np.array([int(b) in seen for b in all_bids], dtype=bool)

        s_cbf = cbf.score_all_items(uid)
        s_icf = item_cf.score_all_items(uid)
        s_ucf = ucf.score_all_items(uid)
        s_mf = mf.score_all_items(uid)

        def _top_indices(scores: np.ndarray) -> np.ndarray:
            masked = np.where(seen_mask, -np.inf, scores)
            return np.argsort(-masked, kind="stable")[:top_k]

        # 1) WeightedHybrid
        w_scores = weighted.score_all_items(uid)
        w_items = []
        for idx in _top_indices(w_scores):
            bid = int(all_bids[idx])
            g_str = ", ".join(genres_by_bid.get(bid, [])[:3])
            reason = (
                f"CBF {s_cbf[idx]:.2f} · Item-CF {s_icf[idx]:.2f} · UCF {s_ucf[idx]:.2f} · MF {s_mf[idx]:.2f}"
                + (f" ({g_str})" if g_str else "")
            )
            w_items.append({
                "b": bid,
                "score": round(float(np.clip(w_scores[idx], 1.0, 5.0)), 3),
                "components": {
                    "CBF": round(float(s_cbf[idx]), 2),
                    "Item-CF": round(float(s_icf[idx]), 2),
                    "UCF": round(float(s_ucf[idx]), 2),
                    "MF": round(float(s_mf[idx]), 2),
                },
                "reason": reason,
            })

        # 2) StackingHybrid
        st_scores = stacking.score_all_items(uid)
        st_items = []
        for idx in _top_indices(st_scores):
            bid = int(all_bids[idx])
            g_str = ", ".join(genres_by_bid.get(bid, [])[:3])
            reason = (
                f"Ridge(CBF {s_cbf[idx]:.2f}, Item-CF {s_icf[idx]:.2f}, UCF {s_ucf[idx]:.2f}, MF {s_mf[idx]:.2f})"
                + (f" ({g_str})" if g_str else "")
            )
            st_items.append({
                "b": bid,
                "score": round(float(np.clip(st_scores[idx], 1.0, 5.0)), 3),
                "components": {
                    "CBF": round(float(s_cbf[idx]), 2),
                    "Item-CF": round(float(s_icf[idx]), 2),
                    "UCF": round(float(s_ucf[idx]), 2),
                    "MF": round(float(s_mf[idx]), 2),
                },
                "reason": reason,
            })

        # 3) XGBoost (13 features)
        x_scores = xgb_model.score_all_items(uid)
        x_top = _top_indices(x_scores)
        u_internal = xgb_model.user2idx.get(uid, -1)
        b_internal = np.array([xgb_model.book2idx[int(all_bids[i])] for i in x_top], dtype=np.int32)
        feats = xgb_model._build_features(np.full(len(x_top), u_internal, dtype=np.int32), b_internal)
        x_items = []
        for pos, idx in enumerate(x_top):
            bid = int(all_bids[idx])
            cbf_cos = float(feats[pos, 9])
            g_aff = float(feats[pos, 10])
            auth_cnt = int(round(float(feats[pos, 11])))
            svd_sc = float(feats[pos, 12])
            g_str = ", ".join(genres_by_bid.get(bid, [])[:3])
            parts = [f"TF-IDF {cbf_cos:.3f}", f"thể loại {g_aff:.2f}★", f"SVD {svd_sc:.2f}"]
            if auth_cnt > 0:
                parts.append(f"cùng tác giả đã đọc ({auth_cnt})")
            reason = " · ".join(parts) + (f" ({g_str})" if g_str else "")
            x_items.append({
                "b": bid,
                "score": round(float(np.clip(x_scores[idx], 1.0, 5.0)), 3),
                "features": {
                    "cbf_cosine": round(cbf_cos, 3),
                    "genre_affinity": round(g_aff, 2),
                    "svd_score": round(svd_sc, 2),
                    "author_match": auth_cnt,
                },
                "reason": reason,
            })

        users_out[str(uid)] = {"weighted": w_items, "stacking": st_items, "xgboost": x_items}

    payload = {
        "mode": "quick",
        "n_train_users": int(train_df["user_id"].nunique()),
        "models": models_meta,
        "users": users_out,
        "built_seconds": round(time.perf_counter() - t0, 2),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"path": str(out_path), "users": len(users_out), "seconds": payload["built_seconds"]}


def for_user(con: sqlite3.Connection, cache: dict[str, Any], user_id: int, top_k: int = 10) -> dict[str, Any]:
    """Return filtered Top-K ML/Hybrid lists plus BookCard metadata for `user_id`."""
    raw_user = (cache.get("users") or {}).get(str(user_id))
    if not raw_user:
        return {"available": False, "models": {}, "streams": {}, "books": {}}

    blocked = db.blocked_books(con, user_id)
    feedback_rated = {
        r[0] for r in con.execute("SELECT book_id FROM feedback_events WHERE user_id = ?", (user_id,))
    }
    excluded = blocked | feedback_rated

    streams: dict[str, list[dict[str, Any]]] = {}
    book_ids: set[int] = set()
    for key in ("weighted", "stacking", "xgboost"):
        kept = [item for item in raw_user.get(key, []) if item["b"] not in excluded][:top_k]
        streams[key] = kept
        book_ids.update(item["b"] for item in kept)

    cards = db.cards(con, sorted(book_ids)) if book_ids else {}
    return {
        "available": True,
        "mode": cache.get("mode", "quick"),
        "n_train_users": cache.get("n_train_users", 2000),
        "models": cache.get("models", {}),
        "streams": streams,
        "books": {str(b): card for b, card in cards.items()},
    }
