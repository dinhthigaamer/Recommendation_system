"""Base interface and shared helpers for all recommender models in ml_module."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Sequence, Set

import numpy as np
import pandas as pd


class BaseRecommender(ABC):
    """Unified interface for classic, ML, and hybrid book recommenders."""

    name: str = "BaseRecommender"

    def __init__(self, name: Optional[str] = None) -> None:
        if name is not None:
            self.name = name
        self.books_meta: Dict[int, Dict[str, Any]] = {}
        self.all_book_ids: np.ndarray = np.array([], dtype=np.int64)
        self.user_seen: Dict[int, Set[int]] = {}
        self.global_mean: float = 3.86

    def _register_catalog(
        self,
        train_df: pd.DataFrame,
        books_df: Optional[pd.DataFrame] = None,
    ) -> None:
        """Store shared metadata, global mean, and per-user seen sets from train_df."""
        self.global_mean = float(train_df["rating"].mean()) if len(train_df) else 3.86
        self.user_seen = (
            train_df.groupby("user_id")["book_id"]
            .apply(set)
            .to_dict()
        )
        if books_df is not None and len(books_df):
            self.all_book_ids = books_df["book_id"].to_numpy(dtype=np.int64)
            self.books_meta = {
                int(row["book_id"]): {
                    "title": str(row.get("title", "")),
                    "authors": str(row.get("authors", "")),
                    "genres": list(row.get("genres", []) or []),
                }
                for _, row in books_df.iterrows()
            }
        else:
            unique_books = np.sort(train_df["book_id"].unique().astype(np.int64))
            self.all_book_ids = unique_books
            self.books_meta = {
                int(bid): {"title": f"Book #{int(bid)}", "authors": "", "genres": []}
                for bid in unique_books
            }

    def attach_catalog(
        self,
        train_df: pd.DataFrame,
        books_df: Optional[pd.DataFrame] = None,
    ) -> "BaseRecommender":
        """Attach book metadata and per-user seen sets (e.g. after loading a checkpoint)."""
        self._register_catalog(train_df, books_df)
        return self

    @abstractmethod
    def fit(
        self,
        train_df: pd.DataFrame,
        books_df: Optional[pd.DataFrame] = None,
        **kwargs: Any,
    ) -> "BaseRecommender":
        """Fit the recommender strictly on train_df (and optional item metadata)."""

    @abstractmethod
    def predict_rating(self, user_id: int, book_id: int) -> float:
        """Predict rating in [1.0, 5.0] for a single (user_id, book_id) pair."""

    def predict_batch(
        self,
        user_ids: Sequence[int] | np.ndarray,
        book_ids: Sequence[int] | np.ndarray,
    ) -> np.ndarray:
        """Predict ratings in [1.0, 5.0] for aligned arrays of user_ids and book_ids."""
        return np.array(
            [
                self.predict_rating(int(u), int(b))
                for u, b in zip(user_ids, book_ids)
            ],
            dtype=np.float32,
        )

    def score_all_items(self, user_id: int) -> np.ndarray:
        """Return predicted scores aligned with self.all_book_ids for user_id."""
        if len(self.all_book_ids) == 0:
            return np.array([], dtype=np.float32)
        users = np.full(len(self.all_book_ids), int(user_id), dtype=np.int64)
        return self.predict_batch(users, self.all_book_ids)

    def _explain_item(self, user_id: int, book_id: int, score: float) -> str:
        """Default concise explanation string for K3/UI display."""
        return f"Điểm dự đoán {score:.2f}★ từ mô hình {self.name}"

    def _format_top_k(
        self,
        user_id: int,
        candidate_ids: np.ndarray,
        scores: np.ndarray,
        top_k: int,
        exclude_seen: bool = True,
        reasons: Optional[Dict[int, str]] = None,
    ) -> List[Dict[str, Any]]:
        """Filter seen books, sort top-K descending, and format unified K3 output dicts."""
        seen = self.user_seen.get(int(user_id), set()) if exclude_seen else set()
        if seen and len(candidate_ids):
            mask = np.fromiter(
                (int(b) not in seen for b in candidate_ids),
                dtype=bool,
                count=len(candidate_ids),
            )
            candidate_ids = candidate_ids[mask]
            scores = scores[mask]

        if len(candidate_ids) == 0:
            return []

        k = min(int(top_k), len(candidate_ids))
        if k <= 0:
            return []

        top_idx = np.argpartition(scores, -k)[-k:]
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]

        results: List[Dict[str, Any]] = []
        for idx in top_idx:
            bid = int(candidate_ids[idx])
            sc = float(np.clip(scores[idx], 1.0, 5.0))
            meta = self.books_meta.get(bid, {})
            reason = (
                reasons[bid]
                if reasons is not None and bid in reasons
                else self._explain_item(int(user_id), bid, sc)
            )
            results.append(
                {
                    "book_id": bid,
                    "score": round(sc, 4),
                    "title": meta.get("title", f"Book #{bid}"),
                    "authors": meta.get("authors", ""),
                    "reason": reason,
                }
            )
        return results

    def recommend(
        self,
        user_id: int,
        top_k: int = 10,
        exclude_seen: bool = True,
    ) -> List[Dict[str, Any]]:
        """Recommend top_k books for user_id in unified K3 dictionary format."""
        scores = self.score_all_items(int(user_id))
        return self._format_top_k(
            user_id=int(user_id),
            candidate_ids=self.all_book_ids,
            scores=scores,
            top_k=top_k,
            exclude_seen=exclude_seen,
        )
