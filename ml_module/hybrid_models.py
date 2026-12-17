"""Track 2 — Hybrid Filtering recommenders combining UCF, Item-CF, MF, and CBF."""

from __future__ import annotations

from itertools import product
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from .base import BaseRecommender


def _copy_catalog_from(target: BaseRecommender, source: BaseRecommender) -> None:
    target.books_meta = source.books_meta
    target.all_book_ids = source.all_book_ids
    target.user_seen = source.user_seen
    target.global_mean = source.global_mean


class WeightedHybridRecommender(BaseRecommender):
    """Weighted Hybrid combining multiple fitted recommenders (tuned on val_df)."""

    def __init__(
        self,
        models: Dict[str, BaseRecommender],
        weights: Optional[Dict[str, float]] = None,
    ) -> None:
        super().__init__(name="WeightedHybrid")
        if not models:
            raise ValueError("WeightedHybridRecommender requires at least one base model.")
        self.models = models
        if weights is None:
            uniform = 1.0 / len(models)
            self.weights = {k: uniform for k in models}
        else:
            total = sum(max(0.0, float(v)) for v in weights.values())
            self.weights = (
                {k: max(0.0, float(weights.get(k, 0.0))) / total for k in models}
                if total > 0
                else {k: 1.0 / len(models) for k in models}
            )
        first_model = next(iter(models.values()))
        _copy_catalog_from(self, first_model)

    def fit(
        self,
        train_df: pd.DataFrame,
        books_df: Optional[pd.DataFrame] = None,
        val_df: Optional[pd.DataFrame] = None,
        **kwargs: Any,
    ) -> "WeightedHybridRecommender":
        self._register_catalog(train_df, books_df)
        if val_df is not None and len(val_df):
            self.tune_weights(val_df)
        return self

    def tune_weights(self, val_df: pd.DataFrame, step: float = 0.1) -> Dict[str, float]:
        """Grid-search simplex weights minimizing validation RMSE."""
        keys = list(self.models.keys())
        u_arr = val_df["user_id"].to_numpy(dtype=np.int64)
        b_arr = val_df["book_id"].to_numpy(dtype=np.int64)
        y_true = val_df["rating"].to_numpy(dtype=np.float32)

        preds_mat = np.column_stack(
            [self.models[k].predict_batch(u_arr, b_arr) for k in keys]
        )

        # Generate simplex grid points (sum to 10 for step=0.1)
        scale = max(1, round(1.0 / step))
        m = len(keys)
        best_rmse = float("inf")
        best_w = np.full(m, 1.0 / m, dtype=np.float32)

        for combo in product(range(scale + 1), repeat=m):
            if sum(combo) != scale:
                continue
            w = np.array(combo, dtype=np.float32) / float(scale)
            pred = np.clip(preds_mat @ w, 1.0, 5.0)
            rmse = float(np.sqrt(np.mean((y_true - pred) ** 2)))
            if rmse < best_rmse:
                best_rmse = rmse
                best_w = w

        self.weights = {k: float(w) for k, w in zip(keys, best_w)}
        return self.weights

    def score_all_items(self, user_id: int) -> np.ndarray:
        total = np.zeros(len(self.all_book_ids), dtype=np.float32)
        for key, model in self.models.items():
            w = self.weights.get(key, 0.0)
            if w > 0:
                total += w * model.score_all_items(int(user_id))
        return np.clip(total, 1.0, 5.0).astype(np.float32)

    def predict_batch(
        self,
        user_ids: Sequence[int] | np.ndarray,
        book_ids: Sequence[int] | np.ndarray,
    ) -> np.ndarray:
        total = np.zeros(len(user_ids), dtype=np.float32)
        for key, model in self.models.items():
            w = self.weights.get(key, 0.0)
            if w > 0:
                total += w * model.predict_batch(user_ids, book_ids)
        return np.clip(total, 1.0, 5.0).astype(np.float32)

    def predict_rating(self, user_id: int, book_id: int) -> float:
        return float(self.predict_batch([user_id], [book_id])[0])

    def _explain_item(self, user_id: int, book_id: int, score: float) -> str:
        top_sources = sorted(self.weights.items(), key=lambda kv: kv[1], reverse=True)
        parts = [f"{k}:{w:.2f}" for k, w in top_sources if w > 0][:3]
        return f"Lai có trọng số ({', '.join(parts)}) · {score:.2f}★"


class SwitchingHybridRecommender(BaseRecommender):
    """Switching Hybrid selecting strategy by user history count (cold-start aware)."""

    def __init__(
        self,
        cbf_model: BaseRecommender,
        mf_model: BaseRecommender,
        item_cf_model: BaseRecommender,
        user_counts: Optional[Dict[int, int]] = None,
        cold_threshold: int = 5,
        warm_threshold: int = 20,
    ) -> None:
        super().__init__(name="SwitchingHybrid")
        self.cbf_model = cbf_model
        self.mf_model = mf_model
        self.item_cf_model = item_cf_model
        self.user_counts: Dict[int, int] = user_counts or {}
        self.cold_threshold = cold_threshold
        self.warm_threshold = warm_threshold
        _copy_catalog_from(self, mf_model)

    def fit(
        self,
        train_df: pd.DataFrame,
        books_df: Optional[pd.DataFrame] = None,
        **kwargs: Any,
    ) -> "SwitchingHybridRecommender":
        self._register_catalog(train_df, books_df)
        self.user_counts = train_df.groupby("user_id")["book_id"].count().to_dict()
        return self

    def _regime(self, user_id: int) -> Tuple[str, float, float, float]:
        cnt = self.user_counts.get(int(user_id), 0)
        if cnt < self.cold_threshold:
            return ("Cold-Start (<5)", 1.0, 0.0, 0.0)
        if cnt < self.warm_threshold:
            return ("Warm (5-19)", 0.5, 0.5, 0.0)
        return ("Rich (>=20)", 0.0, 0.6, 0.4)

    def score_all_items(self, user_id: int) -> np.ndarray:
        _, w_cbf, w_mf, w_icf = self._regime(int(user_id))
        total = np.zeros(len(self.all_book_ids), dtype=np.float32)
        if w_cbf > 0:
            total += w_cbf * self.cbf_model.score_all_items(int(user_id))
        if w_mf > 0:
            total += w_mf * self.mf_model.score_all_items(int(user_id))
        if w_icf > 0:
            total += w_icf * self.item_cf_model.score_all_items(int(user_id))
        return np.clip(total, 1.0, 5.0).astype(np.float32)

    def predict_batch(
        self,
        user_ids: Sequence[int] | np.ndarray,
        book_ids: Sequence[int] | np.ndarray,
    ) -> np.ndarray:
        u_arr = np.asarray(user_ids, dtype=np.int64)
        b_arr = np.asarray(book_ids, dtype=np.int64)
        counts = np.array([self.user_counts.get(int(u), 0) for u in u_arr], dtype=np.int32)

        out = np.full(len(u_arr), self.global_mean, dtype=np.float32)
        cold = counts < self.cold_threshold
        warm = (counts >= self.cold_threshold) & (counts < self.warm_threshold)
        rich = counts >= self.warm_threshold

        if np.any(cold):
            out[cold] = self.cbf_model.predict_batch(u_arr[cold], b_arr[cold])
        if np.any(warm):
            out[warm] = 0.5 * self.cbf_model.predict_batch(u_arr[warm], b_arr[warm]) + 0.5 * self.mf_model.predict_batch(u_arr[warm], b_arr[warm])
        if np.any(rich):
            out[rich] = 0.6 * self.mf_model.predict_batch(u_arr[rich], b_arr[rich]) + 0.4 * self.item_cf_model.predict_batch(u_arr[rich], b_arr[rich])
        return np.clip(out, 1.0, 5.0).astype(np.float32)

    def predict_rating(self, user_id: int, book_id: int) -> float:
        return float(self.predict_batch([user_id], [book_id])[0])

    def _explain_item(self, user_id: int, book_id: int, score: float) -> str:
        label, _, _, _ = self._regime(int(user_id))
        return f"Switching [{label}] · {score:.2f}★"


class CascadeHybridRecommender(BaseRecommender):
    """Two-stage Cascade Hybrid: Stage 1 retrieval (MF) -> Stage 2 rerank (CBF)."""

    def __init__(
        self,
        retrieval_model: BaseRecommender,
        rerank_model: BaseRecommender,
        candidate_k: int = 100,
        alpha: float = 0.7,
    ) -> None:
        super().__init__(name="CascadeHybrid")
        self.retrieval_model = retrieval_model
        self.rerank_model = rerank_model
        self.candidate_k = candidate_k
        self.alpha = alpha
        _copy_catalog_from(self, retrieval_model)

    def fit(
        self,
        train_df: pd.DataFrame,
        books_df: Optional[pd.DataFrame] = None,
        **kwargs: Any,
    ) -> "CascadeHybridRecommender":
        self._register_catalog(train_df, books_df)
        return self

    def predict_batch(
        self,
        user_ids: Sequence[int] | np.ndarray,
        book_ids: Sequence[int] | np.ndarray,
    ) -> np.ndarray:
        s1 = self.retrieval_model.predict_batch(user_ids, book_ids)
        s2 = self.rerank_model.predict_batch(user_ids, book_ids)
        return np.clip(self.alpha * s1 + (1.0 - self.alpha) * s2, 1.0, 5.0).astype(np.float32)

    def predict_rating(self, user_id: int, book_id: int) -> float:
        return float(self.predict_batch([user_id], [book_id])[0])

    def recommend(
        self,
        user_id: int,
        top_k: int = 10,
        exclude_seen: bool = True,
    ) -> List[Dict[str, Any]]:
        uid = int(user_id)
        seen = self.user_seen.get(uid, set()) if exclude_seen else set()
        s1_all = self.retrieval_model.score_all_items(uid)

        if seen:
            mask = np.fromiter(
                (int(b) not in seen for b in self.all_book_ids),
                dtype=bool,
                count=len(self.all_book_ids),
            )
            cand_ids = self.all_book_ids[mask]
            s1_vals = s1_all[mask]
        else:
            cand_ids = self.all_book_ids
            s1_vals = s1_all

        if len(cand_ids) == 0:
            return []

        k1 = min(max(self.candidate_k, top_k), len(cand_ids))
        top_idx = np.argpartition(s1_vals, -k1)[-k1:]
        stage1_ids = cand_ids[top_idx]
        stage1_scores = s1_vals[top_idx]

        # Stage 2: rerank ONLY the Top-candidate_k items with rerank_model (CBF)
        u_rep = np.full(len(stage1_ids), uid, dtype=np.int64)
        stage2_scores = self.rerank_model.predict_batch(u_rep, stage1_ids)
        final_scores = np.clip(
            self.alpha * stage1_scores + (1.0 - self.alpha) * stage2_scores,
            1.0,
            5.0,
        ).astype(np.float32)

        reasons = {
            int(bid): f"Cascade (MF->CBF): {self.rerank_model._explain_item(uid, int(bid), float(sc))}"
            for bid, sc in zip(stage1_ids, final_scores)
        }
        return self._format_top_k(
            user_id=uid,
            candidate_ids=stage1_ids,
            scores=final_scores,
            top_k=top_k,
            exclude_seen=False,
            reasons=reasons,
        )


class StackingHybridRecommender(BaseRecommender):
    """Stacking Hybrid learning optimal meta-weights via Ridge Regression on val_df."""

    def __init__(
        self,
        models: Dict[str, BaseRecommender],
        alpha: float = 10.0,
    ) -> None:
        super().__init__(name="StackingHybrid")
        if not models:
            raise ValueError("StackingHybridRecommender requires at least one base model.")
        self.models = models
        self.alpha = alpha
        self.keys = list(models.keys())
        self.meta_model = Ridge(alpha=alpha, positive=True)
        first_model = next(iter(models.values()))
        _copy_catalog_from(self, first_model)
        self._is_fitted = False

    def fit(
        self,
        train_df: pd.DataFrame,
        books_df: Optional[pd.DataFrame] = None,
        val_df: Optional[pd.DataFrame] = None,
        **kwargs: Any,
    ) -> "StackingHybridRecommender":
        self._register_catalog(train_df, books_df)
        fit_df = val_df if (val_df is not None and len(val_df)) else train_df.sample(
            n=min(50000, len(train_df)), random_state=42
        )
        u_arr = fit_df["user_id"].to_numpy(dtype=np.int64)
        b_arr = fit_df["book_id"].to_numpy(dtype=np.int64)
        y = fit_df["rating"].to_numpy(dtype=np.float32)
        X_meta = np.column_stack(
            [self.models[k].predict_batch(u_arr, b_arr) for k in self.keys]
        )
        self.meta_model.fit(X_meta, y)
        self._is_fitted = True
        return self

    def meta_weights(self) -> Dict[str, float]:
        if not self._is_fitted:
            return {}
        out = {k: float(c) for k, c in zip(self.keys, self.meta_model.coef_)}
        out["intercept"] = float(self.meta_model.intercept_)
        return out

    def score_all_items(self, user_id: int) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError("StackingHybridRecommender must be fitted on val_df first.")
        X_meta = np.column_stack(
            [self.models[k].score_all_items(int(user_id)) for k in self.keys]
        )
        preds = self.meta_model.predict(X_meta)
        return np.clip(preds, 1.0, 5.0).astype(np.float32)

    def predict_batch(
        self,
        user_ids: Sequence[int] | np.ndarray,
        book_ids: Sequence[int] | np.ndarray,
    ) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError("StackingHybridRecommender must be fitted on val_df first.")
        X_meta = np.column_stack(
            [self.models[k].predict_batch(user_ids, book_ids) for k in self.keys]
        )
        preds = self.meta_model.predict(X_meta)
        return np.clip(preds, 1.0, 5.0).astype(np.float32)

    def predict_rating(self, user_id: int, book_id: int) -> float:
        return float(self.predict_batch([user_id], [book_id])[0])

    def _explain_item(self, user_id: int, book_id: int, score: float) -> str:
        mw = {k: v for k, v in self.meta_weights().items() if k != "intercept" and v > 0.01}
        top_parts = [f"{k}:{v:.2f}" for k, v in sorted(mw.items(), key=lambda x: x[1], reverse=True)[:3]]
        return f"Stacking Ridge ({', '.join(top_parts)}) · {score:.2f}★"
