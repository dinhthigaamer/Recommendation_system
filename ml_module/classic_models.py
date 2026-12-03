"""Fast sparse-matrix implementations of classic course filtering algorithms."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize

from .base import BaseRecommender
from .data_loader import build_tfidf_matrix


def _build_interaction_matrices(
    train_df: pd.DataFrame,
    all_book_ids: np.ndarray,
) -> Tuple[
    Dict[int, int],
    Dict[int, int],
    csr_matrix,
    csr_matrix,
    np.ndarray,
    np.ndarray,
]:
    """Build CSR raw and user-mean-centered matrices from train_df."""
    unique_users = np.sort(train_df["user_id"].unique().astype(np.int64))
    user2idx = {int(u): idx for idx, u in enumerate(unique_users)}
    book2idx = {int(b): idx for idx, b in enumerate(all_book_ids)}

    valid_mask = train_df["book_id"].isin(book2idx)
    df_valid = train_df[valid_mask]

    u_idx = df_valid["user_id"].map(user2idx).to_numpy(dtype=np.int32)
    b_idx = df_valid["book_id"].map(book2idx).to_numpy(dtype=np.int32)
    ratings = df_valid["rating"].to_numpy(dtype=np.float32)

    n_users = len(unique_users)
    n_items = len(all_book_ids)

    R = csr_matrix((ratings, (u_idx, b_idx)), shape=(n_users, n_items), dtype=np.float32)

    counts = np.bincount(u_idx, minlength=n_users).astype(np.float32)
    sums = np.bincount(u_idx, weights=ratings, minlength=n_users).astype(np.float32)
    global_mean = float(ratings.mean()) if len(ratings) else 3.86
    user_means = np.where(counts > 0, sums / np.maximum(counts, 1.0), global_mean).astype(
        np.float32
    )

    centered_vals = (ratings - user_means[u_idx]).astype(np.float32)
    R_centered = csr_matrix(
        (centered_vals, (u_idx, b_idx)), shape=(n_users, n_items), dtype=np.float32
    )
    return user2idx, book2idx, R, R_centered, user_means, counts


class SparseUserCF(BaseRecommender):
    """Memory-based User-Based Collaborative Filtering using sparse CSR matrices."""

    def __init__(
        self,
        k_neighbors: int = 25,
        min_common: int = 3,
        shrinkage: float = 30.0,
    ) -> None:
        super().__init__(name="UCF")
        self.k_neighbors = k_neighbors
        self.min_common = min_common
        self.shrinkage = shrinkage

    def fit(
        self,
        train_df: pd.DataFrame,
        books_df: Optional[pd.DataFrame] = None,
        **kwargs: Any,
    ) -> "SparseUserCF":
        self._register_catalog(train_df, books_df)
        (
            self.user2idx,
            self.book2idx,
            self.R,
            self.R_centered,
            self.user_means,
            _,
        ) = _build_interaction_matrices(train_df, self.all_book_ids)

        self.R_norm = normalize(self.R_centered, norm="l2", axis=1, copy=True)
        self.B = csr_matrix(
            (np.ones_like(self.R.data, dtype=np.float32), self.R.indices, self.R.indptr),
            shape=self.R.shape,
        )
        self._score_cache: Dict[int, np.ndarray] = {}
        return self

    def score_all_items(self, user_id: int) -> np.ndarray:
        uid = int(user_id)
        if uid in self._score_cache:
            return self._score_cache[uid]
        if uid not in self.user2idx:
            return np.full(len(self.all_book_ids), self.global_mean, dtype=np.float32)

        u = self.user2idx[uid]
        u_mean = float(self.user_means[u])

        sims = self.R_norm.dot(self.R_norm[u].T).toarray().ravel()
        common = self.B.dot(self.B[u].T).toarray().ravel()
        sims[u] = 0.0
        if self.shrinkage > 0:
            sims *= np.minimum(common, self.shrinkage) / self.shrinkage
        sims[common < self.min_common] = 0.0
        sims[sims <= 0.0] = 0.0

        pos_idx = np.flatnonzero(sims)
        if len(pos_idx) == 0:
            preds = np.full(len(self.all_book_ids), u_mean, dtype=np.float32)
            self._score_cache[uid] = preds
            return preds

        if len(pos_idx) > self.k_neighbors:
            top_local = np.argpartition(sims[pos_idx], -self.k_neighbors)[-self.k_neighbors :]
            nbr_idx = pos_idx[top_local]
        else:
            nbr_idx = pos_idx

        nbr_sims = sims[nbr_idx]
        # Numerator: weighted sum of centered ratings on each item
        num = (nbr_sims @ self.R_centered[nbr_idx]).ravel()
        # Denominator: sum of similarities of neighbors who actually rated each item
        denom = (nbr_sims @ self.B[nbr_idx]).ravel()

        preds = np.full(len(self.all_book_ids), u_mean, dtype=np.float32)
        valid = denom > 1e-8
        preds[valid] = u_mean + num[valid] / denom[valid]
        preds = np.clip(preds, 1.0, 5.0).astype(np.float32)
        if len(self._score_cache) < 2500:
            self._score_cache[uid] = preds
        return preds

    def predict_rating(self, user_id: int, book_id: int) -> float:
        bid = int(book_id)
        if bid not in self.book2idx:
            return float(self.global_mean)
        scores = self.score_all_items(int(user_id))
        return float(scores[self.book2idx[bid]])

    def predict_batch(
        self,
        user_ids: Sequence[int] | np.ndarray,
        book_ids: Sequence[int] | np.ndarray,
    ) -> np.ndarray:
        u_arr = np.asarray(user_ids, dtype=np.int64)
        b_arr = np.asarray(book_ids, dtype=np.int64)
        out = np.full(len(u_arr), self.global_mean, dtype=np.float32)

        order = np.argsort(u_arr, kind="mergesort")
        sorted_u = u_arr[order]
        _, start_idx, counts = np.unique(sorted_u, return_index=True, return_counts=True)

        for start, cnt in zip(start_idx, counts):
            uid = int(sorted_u[start])
            scores = self.score_all_items(uid)
            pos = order[start : start + cnt]
            for p in pos:
                b_idx = self.book2idx.get(int(b_arr[p]))
                if b_idx is not None:
                    out[p] = scores[b_idx]
        return out


class SparseItemCF(BaseRecommender):
    """Memory-based Item-Based Collaborative Filtering (Adjusted Cosine, sparse top-K)."""

    def __init__(
        self,
        k_neighbors: int = 25,
        min_support: float = 0.5,
        chunk_size: int = 500,
    ) -> None:
        super().__init__(name="Item-CF")
        self.k_neighbors = k_neighbors
        self.min_support = min_support
        self.chunk_size = chunk_size

    def fit(
        self,
        train_df: pd.DataFrame,
        books_df: Optional[pd.DataFrame] = None,
        **kwargs: Any,
    ) -> "SparseItemCF":
        self._register_catalog(train_df, books_df)
        (
            self.user2idx,
            self.book2idx,
            self.R,
            self.R_centered,
            self.user_means,
            _,
        ) = _build_interaction_matrices(train_df, self.all_book_ids)

        # Item vectors are columns of R_centered -> rows of R_item
        R_item = self.R_centered.T.tocsr()
        R_item_norm = normalize(R_item, norm="l2", axis=1, copy=True)
        n_items = R_item_norm.shape[0]

        rows_list: List[np.ndarray] = []
        cols_list: List[np.ndarray] = []
        vals_list: List[np.ndarray] = []

        for start in range(0, n_items, self.chunk_size):
            end = min(start + self.chunk_size, n_items)
            block = (R_item_norm[start:end] @ R_item_norm.T).toarray()
            for r_off in range(end - start):
                item_i = start + r_off
                row = block[r_off]
                row[item_i] = 0.0
                row[row <= 0.0] = 0.0
                pos = np.flatnonzero(row)
                if len(pos) == 0:
                    continue
                if len(pos) > self.k_neighbors:
                    top_local = np.argpartition(row[pos], -self.k_neighbors)[-self.k_neighbors :]
                    pos = pos[top_local]
                rows_list.append(np.full(len(pos), item_i, dtype=np.int32))
                cols_list.append(pos.astype(np.int32))
                vals_list.append(row[pos].astype(np.float32))

        if rows_list:
            self.S_topk = csr_matrix(
                (
                    np.concatenate(vals_list),
                    (np.concatenate(rows_list), np.concatenate(cols_list)),
                ),
                shape=(n_items, n_items),
                dtype=np.float32,
            )
        else:
            self.S_topk = csr_matrix((n_items, n_items), dtype=np.float32)

        self.B = csr_matrix(
            (np.ones_like(self.R.data, dtype=np.float32), self.R.indices, self.R.indptr),
            shape=self.R.shape,
        )
        self._score_cache: Dict[int, np.ndarray] = {}
        return self

    def score_all_items(self, user_id: int) -> np.ndarray:
        uid = int(user_id)
        if uid in self._score_cache:
            return self._score_cache[uid]
        if uid not in self.user2idx:
            return np.full(len(self.all_book_ids), self.global_mean, dtype=np.float32)

        u = self.user2idx[uid]
        u_mean = float(self.user_means[u])
        r_u = self.R_centered[u].T  # (n_items, 1)
        b_u = self.B[u].T  # (n_items, 1)

        num = self.S_topk.dot(r_u).toarray().ravel()
        denom = self.S_topk.dot(b_u).toarray().ravel()

        preds = np.full(len(self.all_book_ids), u_mean, dtype=np.float32)
        valid = denom >= self.min_support
        preds[valid] = u_mean + num[valid] / denom[valid]
        preds = np.clip(preds, 1.0, 5.0).astype(np.float32)
        if len(self._score_cache) < 2500:
            self._score_cache[uid] = preds
        return preds

    def predict_rating(self, user_id: int, book_id: int) -> float:
        bid = int(book_id)
        if bid not in self.book2idx:
            return float(self.global_mean)
        scores = self.score_all_items(int(user_id))
        return float(scores[self.book2idx[bid]])

    def predict_batch(
        self,
        user_ids: Sequence[int] | np.ndarray,
        book_ids: Sequence[int] | np.ndarray,
    ) -> np.ndarray:
        u_arr = np.asarray(user_ids, dtype=np.int64)
        b_arr = np.asarray(book_ids, dtype=np.int64)
        out = np.full(len(u_arr), self.global_mean, dtype=np.float32)

        order = np.argsort(u_arr, kind="mergesort")
        sorted_u = u_arr[order]
        _, start_idx, counts = np.unique(sorted_u, return_index=True, return_counts=True)

        for start, cnt in zip(start_idx, counts):
            uid = int(sorted_u[start])
            scores = self.score_all_items(uid)
            pos = order[start : start + cnt]
            for p in pos:
                b_idx = self.book2idx.get(int(b_arr[p]))
                if b_idx is not None:
                    out[p] = scores[b_idx]
        return out


class ContentBasedModel(BaseRecommender):
    """TF-IDF + Cosine Similarity Content-Based Recommender with weighted user centroids."""

    def __init__(
        self,
        tfidf_matrix: Optional[csr_matrix] = None,
        max_features: int = 12000,
    ) -> None:
        super().__init__(name="CBF")
        self.tfidf_matrix = tfidf_matrix
        self.max_features = max_features

    def fit(
        self,
        train_df: pd.DataFrame,
        books_df: Optional[pd.DataFrame] = None,
        **kwargs: Any,
    ) -> "ContentBasedModel":
        if books_df is None:
            raise ValueError("ContentBasedModel requires books_df.")
        self._register_catalog(train_df, books_df)

        if self.tfidf_matrix is None:
            self.tfidf_matrix, _ = build_tfidf_matrix(
                books_df, max_features=self.max_features
            )

        self.book2idx = {int(b): idx for idx, b in enumerate(self.all_book_ids)}
        unique_users = np.sort(train_df["user_id"].unique().astype(np.int64))
        self.user2idx = {int(u): idx for idx, u in enumerate(unique_users)}

        df_valid = train_df[train_df["book_id"].isin(self.book2idx)]
        u_idx = df_valid["user_id"].map(self.user2idx).to_numpy(dtype=np.int32)
        b_idx = df_valid["book_id"].map(self.book2idx).to_numpy(dtype=np.int32)
        ratings = df_valid["rating"].to_numpy(dtype=np.float32)

        n_users = len(unique_users)
        counts = np.bincount(u_idx, minlength=n_users).astype(np.float32)
        sums = np.bincount(u_idx, weights=ratings, minlength=n_users).astype(np.float32)
        self.user_means = np.where(
            counts > 0, sums / np.maximum(counts, 1.0), self.global_mean
        ).astype(np.float32)

        sq_sums = np.bincount(u_idx, weights=ratings ** 2, minlength=n_users).astype(
            np.float32
        )
        vars_u = np.maximum(
            sq_sums / np.maximum(counts, 1.0) - self.user_means ** 2, 0.0
        )
        self.user_stds = np.maximum(np.sqrt(vars_u), 0.5).astype(np.float32)

        weights = (ratings - self.user_means[u_idx]).astype(np.float32)
        # If a user gave constant ratings (all weights 0), keep positive weight 1.0
        abs_sum = np.bincount(u_idx, weights=np.abs(weights), minlength=n_users)
        zero_var_mask = abs_sum[u_idx] < 1e-6
        weights = np.where(zero_var_mask, 1.0, weights).astype(np.float32)

        W_sparse = csr_matrix(
            (weights, (u_idx, b_idx)),
            shape=(n_users, len(self.all_book_ids)),
            dtype=np.float32,
        )
        # User profiles matrix (n_users, n_features), L2 normalized
        self.user_profiles = normalize(
            W_sparse.dot(self.tfidf_matrix), norm="l2", axis=1, copy=False
        ).tocsr()

        # Store top liked genres/authors per user for explanations
        self.user_top_genres: Dict[int, set] = {}
        liked = df_valid[df_valid["rating"] >= 4.0]
        for uid, grp in liked.groupby("user_id"):
            gset: set = set()
            for bid in grp["book_id"].head(20):
                gset.update(self.books_meta.get(int(bid), {}).get("genres", []))
            self.user_top_genres[int(uid)] = gset

        self._score_cache: Dict[int, np.ndarray] = {}
        return self

    def score_all_items(self, user_id: int) -> np.ndarray:
        uid = int(user_id)
        if uid in self._score_cache:
            return self._score_cache[uid]
        if uid not in self.user2idx:
            return np.full(len(self.all_book_ids), self.global_mean, dtype=np.float32)

        u = self.user2idx[uid]
        u_mean = float(self.user_means[u])
        u_std = float(self.user_stds[u])
        sims = self.tfidf_matrix.dot(self.user_profiles[u].T).toarray().ravel()
        preds = np.clip(u_mean + sims * u_std * 2.0, 1.0, 5.0).astype(np.float32)
        if len(self._score_cache) < 2500:
            self._score_cache[uid] = preds
        return preds

    def predict_rating(self, user_id: int, book_id: int) -> float:
        uid = int(user_id)
        bid = int(book_id)
        if uid not in self.user2idx or bid not in self.book2idx:
            return float(self.global_mean)
        u = self.user2idx[uid]
        b = self.book2idx[bid]
        sim = float(self.tfidf_matrix[b].dot(self.user_profiles[u].T).toarray()[0, 0])
        pred = float(self.user_means[u] + sim * self.user_stds[u] * 2.0)
        return float(np.clip(pred, 1.0, 5.0))

    def predict_batch(
        self,
        user_ids: Sequence[int] | np.ndarray,
        book_ids: Sequence[int] | np.ndarray,
    ) -> np.ndarray:
        u_arr = np.asarray(user_ids, dtype=np.int64)
        b_arr = np.asarray(book_ids, dtype=np.int64)
        out = np.full(len(u_arr), self.global_mean, dtype=np.float32)

        u_idx = np.array([self.user2idx.get(int(u), -1) for u in u_arr], dtype=np.int32)
        b_idx = np.array([self.book2idx.get(int(b), -1) for b in b_arr], dtype=np.int32)
        valid = (u_idx >= 0) & (b_idx >= 0)
        if not np.any(valid):
            return out

        uv = u_idx[valid]
        bv = b_idx[valid]
        # Vectorized row-wise dot product on CSR matrices
        sims = np.asarray(
            self.tfidf_matrix[bv].multiply(self.user_profiles[uv]).sum(axis=1)
        ).ravel()
        preds = self.user_means[uv] + sims * self.user_stds[uv] * 2.0
        out[valid] = np.clip(preds, 1.0, 5.0).astype(np.float32)
        return out

    def _explain_item(self, user_id: int, book_id: int, score: float) -> str:
        item_genres = set(self.books_meta.get(int(book_id), {}).get("genres", []))
        user_genres = self.user_top_genres.get(int(user_id), set())
        overlap = sorted(item_genres & user_genres)[:3]
        if overlap:
            return f"Khớp nội dung & thể loại ({', '.join(overlap)}) · {score:.2f}★"
        return f"Tương đồng cao về nội dung TF-IDF · {score:.2f}★"
