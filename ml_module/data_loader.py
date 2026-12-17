"""Dataset loading, tag cleaning, per-user stratified splitting, and TF-IDF builder."""

from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

IGNORE_TAGS = {
    "to-read",
    "currently-reading",
    "favorites",
    "favourites",
    "books-i-own",
    "owned",
    "owned-books",
    "default",
    "audiobook",
    "audiobooks",
    "audio",
    "ebook",
    "ebooks",
    "kindle",
    "library",
    "my-books",
    "i-own",
    "read-in-2015",
    "read-in-2016",
    "read-in-2017",
    "wish-list",
    "all-time-favorites",
    "my-library",
    "tbr",
    "to-buy",
    "audible",
    "audio-book",
    "audio-books",
    "e-book",
    "e-books",
    "favorite",
    "favorite-books",
    "own-it",
    "re-read",
    "abandoned",
    "dnf",
    "did-not-finish",
    "5-stars",
    "books",
    "1001-books",
    "read-in-2012",
    "read-in-2013",
    "read-in-2014",
}

IGNORE_GENRES = {"...more", "audiobook", "audiobooks"}

DEMO_USER_IDS = (2043, 1029, 496)

TAG_SYNONYMS: Dict[str, str] = {
    "sci_fi": "science_fiction",
    "scifi": "science_fiction",
    "sf": "science_fiction",
    "ya": "young_adult",
    "teen": "young_adult",
    "teens": "young_adult",
    "ya_fiction": "young_adult",
    "young_adult_fiction": "young_adult",
    "non_fiction": "nonfiction",
    "non_fic": "nonfiction",
    "classic": "classics",
    "children": "childrens",
    "children_s": "childrens",
    "children_s_books": "childrens",
    "childrens_books": "childrens",
    "kids": "childrens",
    "graphic_novel": "graphic_novels",
    "dystopian": "dystopia",
    "vampire": "vampires",
    "novel": "novels",
    "mysteries": "mystery",
    "hist_fic": "historical_fiction",
    "biographies": "biography",
    "thrillers": "thriller",
    "short_story": "short_stories",
    "humour": "humor",
    "comedy": "humor",
    "self_improvement": "self_help",
}

COMPOUND_TAGS: Dict[str, Tuple[str, ...]] = {
    "sci_fi_fantasy": ("science_fiction", "fantasy"),
    "fantasy_sci_fi": ("fantasy", "science_fiction"),
    "science_fiction_fantasy": ("science_fiction", "fantasy"),
    "mystery_thriller": ("mystery", "thriller"),
    "biography_memoir": ("biography", "memoir"),
    "graphic_novels_comics": ("graphic_novels", "comics"),
}


def _normalize_token(value: object) -> str:
    """Lowercase and normalize whitespace, hyphens, and apostrophes to underscores."""
    cleaned = _clean_text(value).lower()
    return re.sub(r"[\s\-']+", "_", cleaned).strip("_")


def canonicalize_label(raw: object) -> List[str]:
    """Map a raw tag or genre string into one or more canonical snake_case tokens."""
    norm = _normalize_token(raw)
    if not norm:
        return []
    if norm in COMPOUND_TAGS:
        return list(COMPOUND_TAGS[norm])
    return [TAG_SYNONYMS.get(norm, norm)]


def canonicalize_labels(labels: Iterable[object]) -> List[str]:
    """Canonicalize an iterable of tags/genres while preserving order and deduplicating."""
    seen: set[str] = set()
    out: List[str] = []
    for item in labels:
        for tok in canonicalize_label(item):
            if tok and tok not in seen:
                seen.add(tok)
                out.append(tok)
    return out


def _clean_text(value: object) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    text = html.unescape(html.unescape(str(value)))
    return re.sub(r"\s+", " ", text).strip()


def load_books_metadata(repo_dir: str | Path, *, canonical=True) -> pd.DataFrame:
    """Load unified book metadata from books.csv, tags, and books_mapped.jsonl."""
    root = Path(repo_dir)
    books_csv = pd.read_csv(root / "data" / "books.csv")
    tags_df = pd.read_csv(root / "data" / "tags.csv")
    book_tags_df = pd.read_csv(root / "data" / "book_tags.csv").merge(
        tags_df, on="tag_id", how="inner"
    )

    tag_names = book_tags_df["tag_name"].astype(str)
    valid_tag_mask = (
        tag_names.str.match(r"^[a-zA-Z0-9\s\-]+$", na=False)
        & (~tag_names.isin(IGNORE_TAGS))
        & (~tag_names.str.match(r"^read-in-\d{4}$", na=False))
    )
    clean_bt = book_tags_df[valid_tag_mask].copy()
    clean_bt["canonical_tag"] = (
        clean_bt["tag_name"]
        .astype(str)
        .str.lower()
        .str.replace(r"[\s\-']+", "_", regex=True)
        .str.strip("_")
        .map(lambda t: TAG_SYNONYMS.get(t, t) if canonical else t)
    )
    merged_bt = clean_bt.groupby(
        ["goodreads_book_id", "canonical_tag"], as_index=False
    )["count"].sum()
    top_tags = (
        merged_bt.sort_values(["goodreads_book_id", "count"], ascending=[True, False])
        .groupby("goodreads_book_id")
        .head(8)
    )
    tag_map: Dict[int, List[str]] = (
        top_tags.groupby("goodreads_book_id")["canonical_tag"].apply(list).to_dict()
    )

    mapped_by_id: Dict[int, dict] = {}
    mapped_path = root / "books_mapped.jsonl"
    if mapped_path.exists():
        with open(mapped_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    mapped_by_id[int(rec["book_id"])] = rec

    records: List[dict] = []
    for _, row in books_csv.iterrows():
        bid = int(row["book_id"])
        gb_id = int(row["goodreads_book_id"])
        m = mapped_by_id.get(bid, {})

        title = _clean_text(m.get("title") or row["title"])
        raw_authors = m.get("authors")
        if isinstance(raw_authors, list) and raw_authors:
            authors = _clean_text(", ".join(str(a) for a in raw_authors))
        else:
            authors = _clean_text(row["authors"])

        genres = [
            g_clean
            for g in (m.get("genres") or [])
            if (g_clean := _clean_text(g)) and g_clean.lower() not in IGNORE_GENRES
        ][:6]
        tags = tag_map.get(gb_id, [])
        if canonical:
            tags = canonicalize_labels(tags)[:8]
        description = _clean_text(m.get("description") or "")

        year_val = row.get("original_publication_year")
        year = None if pd.isna(year_val) else int(year_val)

        pages_raw = m.get("num_pages")
        num_pages = int(pages_raw) if str(pages_raw or "").isdigit() else None

        avg_rating = float(m.get("rating_value") or row["average_rating"])
        ratings_count = int(m.get("ratings_count") or row["ratings_count"])

        records.append(
            {
                "book_id": bid,
                "title": title,
                "authors": authors,
                "genres": genres,
                "tags": tags,
                "description": description,
                "year": year,
                "num_pages": num_pages,
                "average_rating": avg_rating,
                "ratings_count": ratings_count,
            }
        )

    books_df = pd.DataFrame(records).sort_values("book_id").reset_index(drop=True)
    return books_df


def load_and_split_data(
    repo_dir: str | Path,
    max_users: Optional[int] = None,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
    anchor_users: Optional[Sequence[int]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load ratings & books metadata, then split per-user into train, val, and test."""
    root = Path(repo_dir)
    books_df = load_books_metadata(root)

    ratings_df = pd.read_csv(
        root / "data" / "ratings.csv",
        dtype={"user_id": np.int32, "book_id": np.int32, "rating": np.float32},
    )
    ratings_df = ratings_df.drop_duplicates(
        subset=["user_id", "book_id"], keep="last"
    ).reset_index(drop=True)

    rng = np.random.default_rng(seed)

    if max_users is not None and max_users > 0:
        all_users = np.sort(ratings_df["user_id"].unique())
        if max_users < len(all_users):
            anchor_list = DEMO_USER_IDS if anchor_users is None else anchor_users
            anchor = np.array(
                [u for u in anchor_list if u in set(all_users)], dtype=np.int32
            )
            remaining_pool = all_users[~np.isin(all_users, anchor)]
            n_extra = max(0, max_users - len(anchor))
            extra = rng.choice(remaining_pool, size=n_extra, replace=False)
            chosen_users = np.concatenate([anchor, extra])
            ratings_df = ratings_df[
                ratings_df["user_id"].isin(chosen_users)
            ].reset_index(drop=True)

    # Vectorized per-user stratified split (fast even on 6M rows)
    perm = rng.permutation(len(ratings_df))
    shuffled = ratings_df.iloc[perm].reset_index(drop=True)

    user_counts = shuffled.groupby("user_id")["book_id"].transform("count").to_numpy()
    pos_in_user = shuffled.groupby("user_id").cumcount().to_numpy()

    n_test = np.maximum(1, np.floor(user_counts * test_ratio).astype(np.int32))
    n_val = np.maximum(1, np.floor(user_counts * val_ratio).astype(np.int32))
    # Guard against tiny histories (<3 ratings)
    too_small = user_counts < 3
    n_test[too_small] = 0
    n_val[too_small] = 0

    is_test = pos_in_user < n_test
    is_val = (pos_in_user >= n_test) & (pos_in_user < (n_test + n_val))
    is_train = ~(is_test | is_val)

    train_df = shuffled[is_train].reset_index(drop=True)
    val_df = shuffled[is_val].reset_index(drop=True)
    test_df = shuffled[is_test].reset_index(drop=True)

    return train_df, val_df, test_df, books_df


def build_tfidf_matrix(
    books_df: pd.DataFrame,
    max_features: int = 12000,
    *, canonical=True,
) -> Tuple[csr_matrix, TfidfVectorizer]:
    """Build L2-normalized weighted content soup TF-IDF matrix aligned with books_df."""

    labels = canonicalize_labels if canonical else lambda seq: [_normalize_token(x) for x in seq]

    def _row_soup(row: pd.Series) -> str:
        title = str(row["title"])
        authors = str(row["authors"])
        genres = " ".join(labels(row["genres"] or []))
        tags = " ".join(labels(row["tags"] or []))
        desc = str(row["description"])
        parts = [
            (title + " ") * 2,
            (authors + " ") * 2,
            (genres + " ") * 3,
            (tags + " ") * 2,
            desc,
        ]
        return " ".join(parts)

    soups = books_df.apply(_row_soup, axis=1).tolist()
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        sublinear_tf=True,
        ngram_range=(1, 2),
        stop_words="english",
    )
    tfidf_matrix = vectorizer.fit_transform(soups).astype(np.float32)
    return csr_matrix(tfidf_matrix), vectorizer
