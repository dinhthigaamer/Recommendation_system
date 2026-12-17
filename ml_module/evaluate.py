"""Unified benchmark evaluator for Classic Baselines, Track 1 (ML), and Track 2 (Hybrid)."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd

from .base import BaseRecommender
from .classic_models import ContentBasedModel, SparseItemCF, SparseUserCF
from .data_loader import DEMO_USER_IDS, build_tfidf_matrix, load_and_split_data
from .hybrid_models import (
    CascadeHybridRecommender,
    StackingHybridRecommender,
    SwitchingHybridRecommender,
    WeightedHybridRecommender,
)
from .ml_models import BiasedMFModel, NCFRecommender, XGBoostRecommender


def compute_rating_metrics(
    model: BaseRecommender,
    test_df: pd.DataFrame,
    max_eval_rows: int = 200000,
    seed: int = 42,
) -> Tuple[float, float]:
    """Compute RMSE and MAE on test_df."""
    eval_df = test_df
    if len(eval_df) > max_eval_rows:
        eval_df = eval_df.sample(n=max_eval_rows, random_state=seed)
    u_arr = eval_df["user_id"].to_numpy(dtype=np.int64)
    b_arr = eval_df["book_id"].to_numpy(dtype=np.int64)
    y_true = eval_df["rating"].to_numpy(dtype=np.float32)

    y_pred = model.predict_batch(u_arr, b_arr)
    err = y_true - y_pred
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    return rmse, mae


def compute_ranking_metrics(
    model: BaseRecommender,
    user_relevant: Dict[int, set],
    eval_users: List[int],
    top_k: int = 10,
    *, details=None,
) -> Dict[str, float]:
    """Compute Precision@K, Recall@K, NDCG@K, HitRate@K over eval_users."""
    precisions: List[float] = []
    recalls: List[float] = []
    ndcgs: List[float] = []
    hits: List[float] = []

    discounts = np.array([1.0 / math.log2(r + 2) for r in range(top_k)], dtype=np.float64)

    for uid in eval_users:
        rel = user_relevant.get(uid)
        if not rel:
            continue
        recs = model.recommend(uid, top_k=top_k, exclude_seen=True)
        rec_ids = [int(item["book_id"]) for item in recs]

        rel_hits = np.array([1.0 if bid in rel else 0.0 for bid in rec_ids], dtype=np.float64)
        n_hit = float(rel_hits.sum())
        precisions.append(n_hit / float(top_k))
        recalls.append(n_hit / float(len(rel)))
        hits.append(1.0 if n_hit > 0 else 0.0)

        if len(rel_hits) < top_k:
            padded = np.zeros(top_k, dtype=np.float64)
            padded[: len(rel_hits)] = rel_hits
            rel_hits = padded
        dcg = float(np.sum(rel_hits * discounts))
        ideal_len = min(len(rel), top_k)
        idcg = float(np.sum(discounts[:ideal_len]))
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)
        if details is not None:
            if len(rec_ids) != len(set(rec_ids)) or len(rec_ids) > top_k:
                raise ValueError("Invalid Top-K length or repeated IDs")
            if set(rec_ids) & getattr(model, "user_seen", {}).get(uid, set()):
                raise ValueError("A training item leaked into recommendations")
            details.append({"user": int(uid), "ids": rec_ids, "ndcg": ndcgs[-1],
                            "hits": int(n_hit), "relevant": len(rel)})

    return {
        f"Precision@{top_k}": float(np.mean(precisions)) if precisions else 0.0,
        f"Recall@{top_k}": float(np.mean(recalls)) if recalls else 0.0,
        f"NDCG@{top_k}": float(np.mean(ndcgs)) if ndcgs else 0.0,
        f"HitRate@{top_k}": float(np.mean(hits)) if hits else 0.0,
    }


def run_benchmark(
    repo_dir: str | Path,
    mode: str = "quick",
    eval_users_limit: int = 150,
    top_k: int = 10,
    relevance_threshold: float = 4.0,
    save_models_dir: Optional[str | Path] = None,
    seed: int = 42,
    collect_study: bool = False,
) -> Dict[str, object]:
    """Train and evaluate all 10 models across Classic, ML, and Hybrid tracks."""
    max_users = 2000 if mode == "quick" else None
    print(f"[*] Loading & splitting dataset (mode={mode}, max_users={max_users})...")
    t0 = time.perf_counter()
    train_df, val_df, test_df, books_df = load_and_split_data(
        repo_dir, max_users=max_users, val_ratio=0.1, test_ratio=0.1, seed=seed
    )
    print(
        f"    Train={len(train_df):,}, Val={len(val_df):,}, Test={len(test_df):,}, "
        f"Books={len(books_df):,} ({time.perf_counter() - t0:.1f}s)"
    )

    print("[*] Building shared TF-IDF matrix (12,000 features)...")
    t0 = time.perf_counter()
    tfidf_matrix, _ = build_tfidf_matrix(books_df, max_features=12000)
    print(f"    TF-IDF shape={tfidf_matrix.shape} ({time.perf_counter() - t0:.1f}s)")

    # Prepare ranking ground-truth sets on test_df
    rel_df = test_df[test_df["rating"] >= relevance_threshold]
    user_relevant: Dict[int, set] = (
        rel_df.groupby("user_id")["book_id"].apply(set).to_dict()
    )
    candidate_eval_users = sorted(user_relevant.keys())
    rng = np.random.default_rng(seed)
    if len(candidate_eval_users) > eval_users_limit:
        eval_users = [
            int(u)
            for u in rng.choice(candidate_eval_users, size=eval_users_limit, replace=False)
        ]
    else:
        eval_users = [int(u) for u in candidate_eval_users]

    # --- Fit Classic Baselines ---
    ucf = SparseUserCF(k_neighbors=25, min_common=3, shrinkage=30.0)
    item_cf = SparseItemCF(k_neighbors=25, min_support=0.5)
    cbf = ContentBasedModel(tfidf_matrix=tfidf_matrix)

    # --- Fit Track 1: Model-Based ML ---
    mf_epochs = 12 if mode == "quick" else 8
    mf = BiasedMFModel(n_factors=50, lr=0.01, reg=1e-4, epochs=mf_epochs, seed=seed)
    xgb_model = XGBoostRecommender(
        n_estimators=220 if mode == "quick" else 300,
        max_depth=6,
        learning_rate=0.08,
        svd_factors=20,
        tfidf_matrix=tfidf_matrix,
        seed=seed,
    )
    ncf_epochs = 6 if mode == "quick" else 5
    ncf = NCFRecommender(
        embedding_dim=32,
        mlp_layers=(64, 32),
        dropout=0.2,
        lr=2e-3,
        epochs=ncf_epochs,
        max_train_samples=300000 if mode == "quick" else 800000,
        seed=seed,
    )

    fitted_times: Dict[str, float] = {}
    base_sequence: List[Tuple[str, BaseRecommender]] = [
        ("Classic Baselines", ucf),
        ("Classic Baselines", item_cf),
        ("Classic Baselines", cbf),
        ("Track 1 (ML)", mf),
        ("Track 1 (ML)", xgb_model),
        ("Track 1 (ML)", ncf),
    ]

    for track, mdl in base_sequence:
        print(f"[*] Training [{track}] {mdl.name}...")
        ts = time.perf_counter()
        if isinstance(mdl, (BiasedMFModel, XGBoostRecommender, NCFRecommender)):
            mdl.fit(train_df, books_df=books_df, val_df=val_df)
        else:
            mdl.fit(train_df, books_df=books_df)
        fitted_times[mdl.name] = time.perf_counter() - ts
        print(f"    Done in {fitted_times[mdl.name]:.2f}s")

    # --- Fit Track 2: Hybrid Filtering ---
    user_counts = train_df.groupby("user_id")["book_id"].count().to_dict()
    base_dict = {"UCF": ucf, "Item-CF": item_cf, "MF": mf, "CBF": cbf}

    weighted = WeightedHybridRecommender(models=base_dict)
    switching = SwitchingHybridRecommender(
        cbf_model=cbf,
        mf_model=mf,
        item_cf_model=item_cf,
        user_counts=user_counts,
    )
    cascade = CascadeHybridRecommender(
        retrieval_model=mf,
        rerank_model=cbf,
        candidate_k=100,
        alpha=0.7,
    )
    stacking = StackingHybridRecommender(models=base_dict, alpha=10.0)

    hybrid_sequence: List[Tuple[str, BaseRecommender]] = [
        ("Track 2 (Hybrid)", weighted),
        ("Track 2 (Hybrid)", switching),
        ("Track 2 (Hybrid)", cascade),
        ("Track 2 (Hybrid)", stacking),
    ]

    for track, mdl in hybrid_sequence:
        print(f"[*] Fitting [{track}] {mdl.name}...")
        ts = time.perf_counter()
        if isinstance(mdl, (WeightedHybridRecommender, StackingHybridRecommender)):
            mdl.fit(train_df, books_df=books_df, val_df=val_df)
        else:
            mdl.fit(train_df, books_df=books_df)
        fitted_times[mdl.name] = time.perf_counter() - ts
        print(f"    Done in {fitted_times[mdl.name]:.2f}s")

    if save_models_dir is not None:
        sdir = Path(save_models_dir)
        mf.save(sdir / "biased_mf.npz")
        xgb_model.save(sdir / "xgboost_rec.pkl")
        ncf.save(sdir / "ncf_rec.pt")
        print(f"[*] Saved Track 1 ML checkpoints to {sdir}")

    # --- Evaluate all 10 models ---
    all_models = base_sequence + hybrid_sequence
    results: List[dict] = []
    details = {}
    for track, mdl in all_models:
        te = time.perf_counter()
        rmse, mae = compute_rating_metrics(mdl, test_df, seed=seed)
        rank_metrics = compute_ranking_metrics(
            mdl, user_relevant=user_relevant, eval_users=eval_users, top_k=top_k,
            details=details.setdefault(mdl.name, []) if collect_study else None,
        )
        eval_sec = time.perf_counter() - te
        row = {
            "track": track,
            "model": mdl.name,
            "RMSE": round(rmse, 4),
            "MAE": round(mae, 4),
            f"Precision@{top_k}": round(rank_metrics[f"Precision@{top_k}"], 4),
            f"Recall@{top_k}": round(rank_metrics[f"Recall@{top_k}"], 4),
            f"NDCG@{top_k}": round(rank_metrics[f"NDCG@{top_k}"], 4),
            f"HitRate@{top_k}": round(rank_metrics[f"HitRate@{top_k}"], 4),
            "fit_sec": round(fitted_times[mdl.name], 2),
            "eval_sec": round(eval_sec, 2),
        }
        results.append(row)

    # Sample recommendations for demo user
    sample_user = next(
        (u for u in DEMO_USER_IDS if u in set(train_df["user_id"].unique())),
        int(eval_users[0]) if eval_users else int(train_df["user_id"].iloc[0]),
    )
    sample_recs = {
        "XGBoost": xgb_model.recommend(sample_user, top_k=5),
        "WeightedHybrid": weighted.recommend(sample_user, top_k=5),
        "CascadeHybrid": cascade.recommend(sample_user, top_k=5),
    }

    summary = {
        "mode": mode,
        "n_train": int(len(train_df)),
        "n_val": int(len(val_df)),
        "n_test": int(len(test_df)),
        "n_eval_users_ranking": int(len(eval_users)),
        "top_k": int(top_k),
        "weighted_hybrid_weights": {k: round(v, 3) for k, v in weighted.weights.items()},
        "stacking_meta_weights": {k: round(v, 4) for k, v in stacking.meta_weights().items()},
        "xgboost_feature_importances": {
            k: round(v, 4)
            for k, v in sorted(
                xgb_model.feature_importances().items(),
                key=lambda kv: kv[1],
                reverse=True,
            )
        },
        "metrics": results,
        "sample_user_id": sample_user,
        "sample_recommendations": sample_recs,
    }
    summary["seed"] = seed
    if collect_study:
        from .study_metrics import diagnostics
        summary["study"] = diagnostics(repo_dir, train_df, val_df, test_df, books_df,
            user_relevant, eval_users, details, mf, top_k, seed)
    return summary


def _format_markdown_report(summary: Dict[str, object]) -> str:
    k = summary["top_k"]
    lines = [
        f"# Benchmark Results (`mode={summary['mode']}`)",
        "",
        f"- **Split:** Train `{summary['n_train']:,}` | Val `{summary['n_val']:,}` | Test `{summary['n_test']:,}`",
        f"- **Ranking eval users:** `{summary['n_eval_users_ranking']}` (cutoff `K={k}`, relevant `rating >= 4.0`)",
        "",
        f"| Track | Model | RMSE | MAE | Precision@{k} | Recall@{k} | NDCG@{k} | HitRate@{k} | Fit (s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary["metrics"]:
        lines.append(
            f"| {r['track']} | {r['model']} | {r['RMSE']:.4f} | {r['MAE']:.4f} | "
            f"{r[f'Precision@{k}']:.4f} | {r[f'Recall@{k}']:.4f} | "
            f"{r[f'NDCG@{k}']:.4f} | {r[f'HitRate@{k}']:.4f} | {r['fit_sec']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## Learned Hybrid & ML Diagnostics",
            f"- **WeightedHybrid weights:** `{summary['weighted_hybrid_weights']}`",
            f"- **StackingHybrid Ridge weights:** `{summary['stacking_meta_weights']}`",
            f"- **XGBoost feature importances:** `{summary['xgboost_feature_importances']}`",
            "",
            f"## Sample Top-5 Recommendations (User `#{summary['sample_user_id']}`)",
        ]
    )
    for model_name, recs in summary["sample_recommendations"].items():
        lines.append(f"\n### {model_name}")
        for idx, item in enumerate(recs, start=1):
            lines.append(
                f"{idx}. **{item['title']}** ({item['authors']}) — `{item['score']:.3f}★` — _{item['reason']}_"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Classic, ML, and Hybrid recommenders.")
    parser.add_argument("--repo-dir", type=str, default=".", help="Path to Recommendation_system root")
    parser.add_argument("--mode", choices=["quick", "full"], default="quick")
    parser.add_argument("--eval-users", type=int, default=150)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--save-models", action="store_true", help="Save Track 1 ML checkpoints")
    args = parser.parse_args()

    repo_path = Path(args.repo_dir).resolve()
    save_dir = (repo_path / "ml_module" / "checkpoints") if args.save_models else None

    summary = run_benchmark(
        repo_dir=repo_path,
        mode=args.mode,
        eval_users_limit=args.eval_users,
        top_k=args.top_k,
        save_models_dir=save_dir,
    )

    out_dir = repo_path / "ml_module"
    json_path = out_dir / "benchmark_results.json"
    md_path = out_dir / "benchmark_results.md"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    md_text = _format_markdown_report(summary)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_text)

    print("\n" + md_text)
    print(f"[*] Saved benchmark outputs to:\n    - {json_path}\n    - {md_path}")


if __name__ == "__main__":
    main()
