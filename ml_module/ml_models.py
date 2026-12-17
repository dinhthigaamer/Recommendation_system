"""Track 1 — Model-Based Machine Learning recommenders (BiasedMF, XGBoost, PyTorch NCF)."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import xgboost as xgb
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

from .base import BaseRecommender
from .data_loader import build_tfidf_matrix


class BiasedMFModel(BaseRecommender):
    """Biased Matrix Factorization trained with PyTorch Adam on rating residuals."""

    def __init__(
        self,
        n_factors: int = 50,
        lr: float = 0.01,
        reg: float = 1e-4,
        epochs: int = 12,
        batch_size: int = 8192,
        seed: int = 42,
    ) -> None:
        super().__init__(name="BiasedMF")
        self.n_factors = n_factors
        self.lr = lr
        self.reg = reg
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed

        self.mu: float = 3.86
        self.user2idx: Dict[int, int] = {}
        self.book2idx: Dict[int, int] = {}
        self.P: np.ndarray = np.empty((0, n_factors), dtype=np.float32)
        self.Q: np.ndarray = np.empty((0, n_factors), dtype=np.float32)
        self.b_u: np.ndarray = np.empty(0, dtype=np.float32)
        self.b_i: np.ndarray = np.empty(0, dtype=np.float32)

    def fit(
        self,
        train_df: pd.DataFrame,
        books_df: Optional[pd.DataFrame] = None,
        val_df: Optional[pd.DataFrame] = None,
        **kwargs: Any,
    ) -> "BiasedMFModel":
        self._register_catalog(train_df, books_df)
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        unique_users = np.sort(train_df["user_id"].unique().astype(np.int64))
        self.user2idx = {int(u): idx for idx, u in enumerate(unique_users)}
        self.book2idx = {int(b): idx for idx, b in enumerate(self.all_book_ids)}

        df_valid = train_df[train_df["book_id"].isin(self.book2idx)]
        u_arr = df_valid["user_id"].map(self.user2idx).to_numpy(dtype=np.int64)
        i_arr = df_valid["book_id"].map(self.book2idx).to_numpy(dtype=np.int64)
        r_arr = df_valid["rating"].to_numpy(dtype=np.float32)

        n_users = len(unique_users)
        n_items = len(self.all_book_ids)
        self.mu = float(r_arr.mean()) if len(r_arr) else 3.86

        u_emb = nn.Embedding(n_users, self.n_factors)
        i_emb = nn.Embedding(n_items, self.n_factors)
        bu_emb = nn.Embedding(n_users, 1)
        bi_emb = nn.Embedding(n_items, 1)

        nn.init.normal_(u_emb.weight, std=0.05)
        nn.init.normal_(i_emb.weight, std=0.05)
        nn.init.zeros_(bu_emb.weight)
        nn.init.zeros_(bi_emb.weight)

        params = list(u_emb.parameters()) + list(i_emb.parameters()) + list(bu_emb.parameters()) + list(bi_emb.parameters())
        optimizer = torch.optim.AdamW(params, lr=self.lr, weight_decay=self.reg)
        loss_fn = nn.MSELoss()

        u_t = torch.from_numpy(u_arr.copy())
        i_t = torch.from_numpy(i_arr.copy())
        r_t = torch.from_numpy(r_arr.copy())
        n_samples = len(r_arr)

        for _ in range(self.epochs):
            perm = torch.randperm(n_samples)
            for start in range(0, n_samples, self.batch_size):
                idx = perm[start : start + self.batch_size]
                ub = u_t[idx]
                ib = i_t[idx]
                rb = r_t[idx]

                pred = (
                    self.mu
                    + bu_emb(ub).squeeze(-1)
                    + bi_emb(ib).squeeze(-1)
                    + (u_emb(ub) * i_emb(ib)).sum(dim=-1)
                )
                loss = loss_fn(pred, rb)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        with torch.no_grad():
            self.P = u_emb.weight.detach().cpu().numpy().astype(np.float32)
            self.Q = i_emb.weight.detach().cpu().numpy().astype(np.float32)
            self.b_u = bu_emb.weight.detach().cpu().numpy().ravel().astype(np.float32)
            self.b_i = bi_emb.weight.detach().cpu().numpy().ravel().astype(np.float32)
        return self

    def score_all_items(self, user_id: int) -> np.ndarray:
        uid = int(user_id)
        if uid not in self.user2idx:
            preds = self.mu + self.b_i
            return np.clip(preds, 1.0, 5.0).astype(np.float32)
        u = self.user2idx[uid]
        preds = self.mu + self.b_u[u] + self.b_i + self.Q @ self.P[u]
        return np.clip(preds, 1.0, 5.0).astype(np.float32)

    def predict_rating(self, user_id: int, book_id: int) -> float:
        uid = int(user_id)
        bid = int(book_id)
        u = self.user2idx.get(uid)
        i = self.book2idx.get(bid)
        if u is None and i is None:
            return float(self.mu)
        if u is None:
            return float(np.clip(self.mu + self.b_i[i], 1.0, 5.0))
        if i is None:
            return float(np.clip(self.mu + self.b_u[u], 1.0, 5.0))
        pred = self.mu + self.b_u[u] + self.b_i[i] + float(np.dot(self.P[u], self.Q[i]))
        return float(np.clip(pred, 1.0, 5.0))

    def predict_batch(
        self,
        user_ids: Sequence[int] | np.ndarray,
        book_ids: Sequence[int] | np.ndarray,
    ) -> np.ndarray:
        u_arr = np.asarray(user_ids, dtype=np.int64)
        b_arr = np.asarray(book_ids, dtype=np.int64)
        u_idx = np.array([self.user2idx.get(int(u), -1) for u in u_arr], dtype=np.int64)
        i_idx = np.array([self.book2idx.get(int(b), -1) for b in b_arr], dtype=np.int64)

        out = np.full(len(u_arr), self.mu, dtype=np.float32)
        u_valid = u_idx >= 0
        i_valid = i_idx >= 0
        both = u_valid & i_valid

        out[u_valid] += self.b_u[u_idx[u_valid]]
        out[i_valid] += self.b_i[i_idx[i_valid]]
        if np.any(both):
            out[both] += np.sum(self.P[u_idx[both]] * self.Q[i_idx[both]], axis=1)
        return np.clip(out, 1.0, 5.0).astype(np.float32)

    def save(self, path: str | Path) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_path,
            mu=np.array([self.mu], dtype=np.float32),
            P=self.P,
            Q=self.Q,
            b_u=self.b_u,
            b_i=self.b_i,
            user_ids=np.array(sorted(self.user2idx, key=self.user2idx.get), dtype=np.int64),
            book_ids=self.all_book_ids,
        )

    @classmethod
    def load(cls, path: str | Path) -> "BiasedMFModel":
        data = np.load(path)
        model = cls(n_factors=int(data["P"].shape[1]))
        model.mu = float(data["mu"][0])
        model.global_mean = model.mu
        model.P = data["P"]
        model.Q = data["Q"]
        model.b_u = data["b_u"]
        model.b_i = data["b_i"]
        model.all_book_ids = data["book_ids"].astype(np.int64)
        model.user2idx = {int(u): idx for idx, u in enumerate(data["user_ids"])}
        model.book2idx = {int(b): idx for idx, b in enumerate(model.all_book_ids)}
        return model


class XGBoostRecommender(BaseRecommender):
    """Feature-engineered Gradient Boosted Trees (XGBoost) trained strictly on train_df."""

    FEATURE_NAMES = [
        "user_mean",
        "user_std",
        "user_count",
        "book_mean",
        "book_std",
        "book_count",
        "pub_year",
        "num_pages",
        "log_ratings_count",
        "cbf_cosine",
        "genre_affinity",
        "author_match_count",
        "svd_score",
    ]

    def __init__(
        self,
        n_estimators: int = 250,
        max_depth: int = 6,
        learning_rate: float = 0.08,
        svd_factors: int = 20,
        tfidf_matrix: Optional[csr_matrix] = None,
        seed: int = 42,
    ) -> None:
        super().__init__(name="XGBoost")
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.svd_factors = svd_factors
        self.tfidf_matrix = tfidf_matrix
        self.seed = seed
        self.model: Optional[xgb.XGBRegressor] = None

    def _prepare_feature_stores(self, train_df: pd.DataFrame, books_df: pd.DataFrame) -> None:
        if self.tfidf_matrix is None:
            self.tfidf_matrix, _ = build_tfidf_matrix(books_df, max_features=12000)

        self.book2idx = {int(b): idx for idx, b in enumerate(self.all_book_ids)}
        unique_users = np.sort(train_df["user_id"].unique().astype(np.int64))
        self.user2idx = {int(u): idx for idx, u in enumerate(unique_users)}
        n_users = len(unique_users)
        n_items = len(self.all_book_ids)

        df_valid = train_df[train_df["book_id"].isin(self.book2idx)]
        u_idx = df_valid["user_id"].map(self.user2idx).to_numpy(dtype=np.int32)
        b_idx = df_valid["book_id"].map(self.book2idx).to_numpy(dtype=np.int32)
        ratings = df_valid["rating"].to_numpy(dtype=np.float32)

        # User stats from train_df
        u_cnt = np.bincount(u_idx, minlength=n_users).astype(np.float32)
        u_sum = np.bincount(u_idx, weights=ratings, minlength=n_users).astype(np.float32)
        self.user_mean = np.where(u_cnt > 0, u_sum / np.maximum(u_cnt, 1.0), self.global_mean).astype(np.float32)
        u_sq = np.bincount(u_idx, weights=ratings ** 2, minlength=n_users).astype(np.float32)
        self.user_std = np.sqrt(np.maximum(u_sq / np.maximum(u_cnt, 1.0) - self.user_mean ** 2, 0.0)).astype(np.float32)
        self.user_count = u_cnt

        # Book stats strictly from train_df (shrunk slightly toward global_mean)
        b_cnt = np.bincount(b_idx, minlength=n_items).astype(np.float32)
        b_sum = np.bincount(b_idx, weights=ratings, minlength=n_items).astype(np.float32)
        self.book_mean = ((b_sum + 5.0 * self.global_mean) / (b_cnt + 5.0)).astype(np.float32)
        b_sq = np.bincount(b_idx, weights=ratings ** 2, minlength=n_items).astype(np.float32)
        b_raw_mean = np.where(b_cnt > 0, b_sum / np.maximum(b_cnt, 1.0), self.global_mean)
        self.book_std = np.sqrt(np.maximum(b_sq / np.maximum(b_cnt, 1.0) - b_raw_mean ** 2, 0.0)).astype(np.float32)
        self.book_count = b_cnt

        # Static book metadata aligned with all_book_ids
        years = pd.to_numeric(books_df["year"], errors="coerce").fillna(2000).to_numpy(dtype=np.float32)
        pages = pd.to_numeric(books_df["num_pages"], errors="coerce").fillna(300).to_numpy(dtype=np.float32)
        rcount = pd.to_numeric(books_df["ratings_count"], errors="coerce").fillna(1000).to_numpy(dtype=np.float32)
        self.pub_year = years
        self.num_pages = pages
        self.log_ratings_count = np.log1p(np.maximum(rcount, 0.0)).astype(np.float32)

        # User TF-IDF profile from train_df
        weights = (ratings - self.user_mean[u_idx]).astype(np.float32)
        abs_sum = np.bincount(u_idx, weights=np.abs(weights), minlength=n_users)
        weights = np.where(abs_sum[u_idx] < 1e-6, 1.0, weights).astype(np.float32)
        W_sparse = csr_matrix((weights, (u_idx, b_idx)), shape=(n_users, n_items), dtype=np.float32)
        self.user_profiles = normalize(W_sparse.dot(self.tfidf_matrix), norm="l2", axis=1, copy=False).tocsr()

        # Genre affinity matrix: user's mean rating per genre strictly from train_df
        all_genres = sorted({g for glist in books_df["genres"] for g in (glist or [])})
        g2idx = {g: i for i, g in enumerate(all_genres)}
        g_rows, g_cols = [], []
        for bi, glist in enumerate(books_df["genres"]):
            for g in (glist or []):
                if g in g2idx:
                    g_rows.append(bi)
                    g_cols.append(g2idx[g])
        n_genres = max(1, len(all_genres))
        self.book_genre_mat = csr_matrix(
            (np.ones(len(g_rows), dtype=np.float32), (g_rows, g_cols)),
            shape=(n_items, n_genres),
            dtype=np.float32,
        )
        R_train = csr_matrix((ratings, (u_idx, b_idx)), shape=(n_users, n_items), dtype=np.float32)
        B_train = csr_matrix((np.ones_like(ratings), (u_idx, b_idx)), shape=(n_users, n_items), dtype=np.float32)
        ug_sum = R_train.dot(self.book_genre_mat).toarray()
        ug_cnt = B_train.dot(self.book_genre_mat).toarray()
        # Bayesian smoothed user genre affinity
        self.user_genre_aff = ((ug_sum + 2.0 * self.user_mean[:, None]) / (ug_cnt + 2.0)).astype(np.float32)
        self.book_genre_count = np.maximum(np.asarray(self.book_genre_mat.sum(axis=1)).ravel(), 1.0).astype(np.float32)

        # Primary author match count matrix
        primary_authors = [str(a).split(",")[0].strip().lower() for a in books_df["authors"]]
        unique_authors = sorted(set(primary_authors))
        a2idx = {a: i for i, a in enumerate(unique_authors)}
        b_author_idx = np.array([a2idx[a] for a in primary_authors], dtype=np.int32)
        book_author_mat = csr_matrix(
            (np.ones(n_items, dtype=np.float32), (np.arange(n_items, dtype=np.int32), b_author_idx)),
            shape=(n_items, len(unique_authors)),
            dtype=np.float32,
        )
        self.user_author_counts = B_train.dot(book_author_mat).tocsr()
        self.b_author_idx = b_author_idx

        # TruncatedSVD strictly on train centered matrix
        centered = (ratings - self.user_mean[u_idx]).astype(np.float32)
        R_centered = csr_matrix((centered, (u_idx, b_idx)), shape=(n_users, n_items), dtype=np.float32)
        k = min(self.svd_factors, min(n_users, n_items) - 1)
        k = max(2, k)
        svd = TruncatedSVD(n_components=k, random_state=self.seed)
        self.svd_U = svd.fit_transform(R_centered).astype(np.float32)
        self.svd_V = svd.components_.T.astype(np.float32)

    def _build_features(self, u_idx: np.ndarray, b_idx: np.ndarray) -> np.ndarray:
        n = len(u_idx)
        X = np.empty((n, len(self.FEATURE_NAMES)), dtype=np.float32)

        u_valid = u_idx >= 0
        b_valid = b_idx >= 0
        both = u_valid & b_valid

        u_safe = np.where(u_valid, u_idx, 0)
        b_safe = np.where(b_valid, b_idx, 0)

        X[:, 0] = np.where(u_valid, self.user_mean[u_safe], self.global_mean)
        X[:, 1] = np.where(u_valid, self.user_std[u_safe], 0.8)
        X[:, 2] = np.where(u_valid, self.user_count[u_safe], 0.0)

        X[:, 3] = np.where(b_valid, self.book_mean[b_safe], self.global_mean)
        X[:, 4] = np.where(b_valid, self.book_std[b_safe], 0.8)
        X[:, 5] = np.where(b_valid, self.book_count[b_safe], 0.0)
        X[:, 6] = np.where(b_valid, self.pub_year[b_safe], 2000.0)
        X[:, 7] = np.where(b_valid, self.num_pages[b_safe], 300.0)
        X[:, 8] = np.where(b_valid, self.log_ratings_count[b_safe], 7.0)

        # cbf_cosine
        cbf_cos = np.zeros(n, dtype=np.float32)
        if np.any(both):
            uv = u_idx[both]
            bv = b_idx[both]
            cbf_cos[both] = np.asarray(
                self.tfidf_matrix[bv].multiply(self.user_profiles[uv]).sum(axis=1)
            ).ravel()
        X[:, 9] = cbf_cos

        # genre_affinity
        g_aff = X[:, 0].copy()
        if np.any(both):
            uv = u_idx[both]
            bv = b_idx[both]
            # Multiply user genre affinity rows with book genre rows in chunks to stay memory-light
            aff_vals = np.empty(len(uv), dtype=np.float32)
            for s in range(0, len(uv), 20000):
                e = min(s + 20000, len(uv))
                bg = self.book_genre_mat[bv[s:e]]
                ug = self.user_genre_aff[uv[s:e]]
                aff_vals[s:e] = np.asarray(bg.multiply(ug).sum(axis=1)).ravel() / self.book_genre_count[bv[s:e]]
            g_aff[both] = aff_vals
        X[:, 10] = g_aff

        # author_match_count
        a_cnt = np.zeros(n, dtype=np.float32)
        if np.any(both):
            uv = u_idx[both]
            av = self.b_author_idx[b_idx[both]]
            a_cnt[both] = np.asarray(self.user_author_counts[uv, av]).ravel()
        X[:, 11] = a_cnt

        # svd_score
        svd_sc = X[:, 0].copy()
        if np.any(both):
            uv = u_idx[both]
            bv = b_idx[both]
            svd_sc[both] = self.user_mean[uv] + np.sum(self.svd_U[uv] * self.svd_V[bv], axis=1)
        X[:, 12] = np.clip(svd_sc, 1.0, 5.0)
        return X

    def fit(
        self,
        train_df: pd.DataFrame,
        books_df: Optional[pd.DataFrame] = None,
        val_df: Optional[pd.DataFrame] = None,
        max_train_samples: Optional[int] = 400000,
        **kwargs: Any,
    ) -> "XGBoostRecommender":
        if books_df is None:
            raise ValueError("XGBoostRecommender requires books_df.")
        self._register_catalog(train_df, books_df)
        self._prepare_feature_stores(train_df, books_df)

        fit_df = train_df[train_df["book_id"].isin(self.book2idx)]
        if max_train_samples is not None and len(fit_df) > max_train_samples:
            fit_df = fit_df.sample(n=max_train_samples, random_state=self.seed)

        u_tr = fit_df["user_id"].map(self.user2idx).fillna(-1).to_numpy(dtype=np.int32)
        b_tr = fit_df["book_id"].map(self.book2idx).fillna(-1).to_numpy(dtype=np.int32)
        X_tr = self._build_features(u_tr, b_tr)
        y_tr = fit_df["rating"].to_numpy(dtype=np.float32)

        eval_set = None
        early_stop = None
        if val_df is not None and len(val_df):
            v_df = val_df[val_df["book_id"].isin(self.book2idx)]
            if len(v_df) > 100000:
                v_df = v_df.sample(n=100000, random_state=self.seed)
            u_va = np.array([self.user2idx.get(int(u), -1) for u in v_df["user_id"]], dtype=np.int32)
            b_va = np.array([self.book2idx.get(int(b), -1) for b in v_df["book_id"]], dtype=np.int32)
            X_va = self._build_features(u_va, b_va)
            y_va = v_df["rating"].to_numpy(dtype=np.float32)
            eval_set = [(X_va, y_va)]
            early_stop = 20

        self.model = xgb.XGBRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=2.0,
            tree_method="hist",
            n_jobs=-1,
            random_state=self.seed,
            early_stopping_rounds=early_stop,
        )
        self.model.fit(X_tr, y_tr, eval_set=eval_set, verbose=False)
        return self

    def score_all_items(self, user_id: int) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("XGBoostRecommender must be fitted first.")
        uid = int(user_id)
        u = self.user2idx.get(uid, -1)
        u_arr = np.full(len(self.all_book_ids), u, dtype=np.int32)
        b_arr = np.arange(len(self.all_book_ids), dtype=np.int32)
        X = self._build_features(u_arr, b_arr)
        preds = self.model.predict(X)
        return np.clip(preds, 1.0, 5.0).astype(np.float32)

    def predict_batch(
        self,
        user_ids: Sequence[int] | np.ndarray,
        book_ids: Sequence[int] | np.ndarray,
    ) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("XGBoostRecommender must be fitted first.")
        u_idx = np.array([self.user2idx.get(int(u), -1) for u in user_ids], dtype=np.int32)
        b_idx = np.array([self.book2idx.get(int(b), -1) for b in book_ids], dtype=np.int32)
        X = self._build_features(u_idx, b_idx)
        preds = self.model.predict(X)
        return np.clip(preds, 1.0, 5.0).astype(np.float32)

    def predict_rating(self, user_id: int, book_id: int) -> float:
        return float(self.predict_batch([user_id], [book_id])[0])

    def feature_importances(self) -> Dict[str, float]:
        if self.model is None:
            return {}
        return {
            name: float(imp)
            for name, imp in zip(self.FEATURE_NAMES, self.model.feature_importances_)
        }

    def save(self, path: str | Path) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: str | Path) -> "XGBoostRecommender":
        with open(path, "rb") as f:
            return pickle.load(f)


class _NeuMFNet(nn.Module):
    """Neural Collaborative Filtering (GMF + MLP + User/Item Biases)."""

    def __init__(
        self,
        n_users: int,
        n_items: int,
        embedding_dim: int,
        mlp_layers: Tuple[int, ...],
        dropout: float,
        global_mean: float,
    ) -> None:
        super().__init__()
        self.global_mean = global_mean
        self.user_gmf = nn.Embedding(n_users, embedding_dim)
        self.item_gmf = nn.Embedding(n_items, embedding_dim)

        mlp_in = mlp_layers[0] // 2
        self.user_mlp = nn.Embedding(n_users, mlp_in)
        self.item_mlp = nn.Embedding(n_items, mlp_in)
        self.user_bias = nn.Embedding(n_users, 1)
        self.item_bias = nn.Embedding(n_items, 1)

        layers: List[nn.Module] = []
        in_dim = mlp_in * 2
        for out_dim in mlp_layers:
            layers.append(nn.Linear(in_dim, out_dim))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_dim = out_dim
        self.mlp = nn.Sequential(*layers)
        self.head = nn.Linear(embedding_dim + mlp_layers[-1], 1)

        for emb in (self.user_gmf, self.item_gmf, self.user_mlp, self.item_mlp):
            nn.init.normal_(emb.weight, std=0.05)
        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.item_bias.weight)

    def forward(self, u: torch.Tensor, i: torch.Tensor) -> torch.Tensor:
        gmf = self.user_gmf(u) * self.item_gmf(i)
        mlp_vec = torch.cat([self.user_mlp(u), self.item_mlp(i)], dim=-1)
        mlp_out = self.mlp(mlp_vec)
        out = self.head(torch.cat([gmf, mlp_out], dim=-1)).squeeze(-1)
        return self.global_mean + self.user_bias(u).squeeze(-1) + self.item_bias(i).squeeze(-1) + out


class NCFRecommender(BaseRecommender):
    """PyTorch Neural Collaborative Filtering (NeuMF) trained on CPU."""

    def __init__(
        self,
        embedding_dim: int = 32,
        mlp_layers: Tuple[int, ...] = (64, 32),
        dropout: float = 0.2,
        lr: float = 2e-3,
        epochs: int = 6,
        batch_size: int = 8192,
        max_train_samples: Optional[int] = 400000,
        seed: int = 42,
    ) -> None:
        super().__init__(name="NCF")
        self.embedding_dim = embedding_dim
        self.mlp_layers = mlp_layers
        self.dropout = dropout
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.max_train_samples = max_train_samples
        self.seed = seed
        self.net: Optional[_NeuMFNet] = None
        self.user2idx: Dict[int, int] = {}
        self.book2idx: Dict[int, int] = {}

    def fit(
        self,
        train_df: pd.DataFrame,
        books_df: Optional[pd.DataFrame] = None,
        val_df: Optional[pd.DataFrame] = None,
        **kwargs: Any,
    ) -> "NCFRecommender":
        self._register_catalog(train_df, books_df)
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        unique_users = np.sort(train_df["user_id"].unique().astype(np.int64))
        self.user2idx = {int(u): idx for idx, u in enumerate(unique_users)}
        self.book2idx = {int(b): idx for idx, b in enumerate(self.all_book_ids)}

        fit_df = train_df[train_df["book_id"].isin(self.book2idx)]
        if self.max_train_samples is not None and len(fit_df) > self.max_train_samples:
            fit_df = fit_df.sample(n=self.max_train_samples, random_state=self.seed)

        u_arr = fit_df["user_id"].map(self.user2idx).to_numpy(dtype=np.int64)
        i_arr = fit_df["book_id"].map(self.book2idx).to_numpy(dtype=np.int64)
        r_arr = fit_df["rating"].to_numpy(dtype=np.float32)

        self.net = _NeuMFNet(
            n_users=len(unique_users),
            n_items=len(self.all_book_ids),
            embedding_dim=self.embedding_dim,
            mlp_layers=self.mlp_layers,
            dropout=self.dropout,
            global_mean=self.global_mean,
        )
        optimizer = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        loss_fn = nn.MSELoss()

        u_t = torch.from_numpy(u_arr.copy())
        i_t = torch.from_numpy(i_arr.copy())
        r_t = torch.from_numpy(r_arr.copy())
        n_samples = len(r_arr)

        self.net.train()
        for _ in range(self.epochs):
            perm = torch.randperm(n_samples)
            for start in range(0, n_samples, self.batch_size):
                idx = perm[start : start + self.batch_size]
                pred = self.net(u_t[idx], i_t[idx])
                loss = loss_fn(pred, r_t[idx])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        self.net.eval()
        return self

    def score_all_items(self, user_id: int) -> np.ndarray:
        if self.net is None:
            raise RuntimeError("NCFRecommender must be fitted first.")
        uid = int(user_id)
        if uid not in self.user2idx:
            return np.full(len(self.all_book_ids), self.global_mean, dtype=np.float32)
        u_val = self.user2idx[uid]
        n_items = len(self.all_book_ids)
        with torch.no_grad():
            u_t = torch.full((n_items,), u_val, dtype=torch.long)
            i_t = torch.arange(n_items, dtype=torch.long)
            preds = self.net(u_t, i_t).cpu().numpy()
        return np.clip(preds, 1.0, 5.0).astype(np.float32)

    def predict_batch(
        self,
        user_ids: Sequence[int] | np.ndarray,
        book_ids: Sequence[int] | np.ndarray,
    ) -> np.ndarray:
        if self.net is None:
            raise RuntimeError("NCFRecommender must be fitted first.")
        u_idx = np.array([self.user2idx.get(int(u), -1) for u in user_ids], dtype=np.int64)
        i_idx = np.array([self.book2idx.get(int(b), -1) for b in book_ids], dtype=np.int64)
        out = np.full(len(u_idx), self.global_mean, dtype=np.float32)
        valid = (u_idx >= 0) & (i_idx >= 0)
        if not np.any(valid):
            return out

        uv = torch.from_numpy(u_idx[valid])
        iv = torch.from_numpy(i_idx[valid])
        preds = np.empty(len(uv), dtype=np.float32)
        with torch.no_grad():
            for s in range(0, len(uv), 32768):
                e = min(s + 32768, len(uv))
                preds[s:e] = self.net(uv[s:e], iv[s:e]).cpu().numpy()
        out[valid] = np.clip(preds, 1.0, 5.0).astype(np.float32)
        return out

    def predict_rating(self, user_id: int, book_id: int) -> float:
        return float(self.predict_batch([user_id], [book_id])[0])

    def save(self, path: str | Path) -> None:
        if self.net is None:
            raise RuntimeError("NCFRecommender must be fitted before saving.")
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.net.state_dict(),
                "embedding_dim": self.embedding_dim,
                "mlp_layers": self.mlp_layers,
                "dropout": self.dropout,
                "global_mean": self.global_mean,
                "user2idx": self.user2idx,
                "book2idx": self.book2idx,
                "all_book_ids": self.all_book_ids,
            },
            out_path,
        )

    @classmethod
    def load(cls, path: str | Path) -> "NCFRecommender":
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        model = cls(
            embedding_dim=ckpt["embedding_dim"],
            mlp_layers=tuple(ckpt["mlp_layers"]),
            dropout=ckpt["dropout"],
        )
        model.global_mean = float(ckpt["global_mean"])
        model.user2idx = ckpt["user2idx"]
        model.book2idx = ckpt["book2idx"]
        model.all_book_ids = ckpt["all_book_ids"]
        model.net = _NeuMFNet(
            n_users=len(model.user2idx),
            n_items=len(model.all_book_ids),
            embedding_dim=model.embedding_dim,
            mlp_layers=model.mlp_layers,
            dropout=model.dropout,
            global_mean=model.global_mean,
        )
        model.net.load_state_dict(ckpt["state_dict"])
        model.net.eval()
        return model
