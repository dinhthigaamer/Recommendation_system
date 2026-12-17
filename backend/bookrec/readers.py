"""Local profiles, deterministic Vietnamese search, evidence-based reasons and live rankings."""
import json
import re
import sqlite3
import unicodedata

import numpy as np
from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field

from . import db, ml
from .live import Ranker

GENRES = {
    "Fantasy": "Giả tưởng", "Mystery": "Trinh thám", "Romance": "Lãng mạn",
    "Classics": "Kinh điển", "Science Fiction": "Khoa học viễn tưởng",
    "Adventure": "Phiêu lưu", "Historical Fiction": "Tiểu thuyết lịch sử",
    "Thriller": "Giật gân", "Psychology": "Tâm lý", "Horror": "Kinh dị",
    "Young Adult": "Tuổi mới lớn", "Childrens": "Thiếu nhi", "Biography": "Tiểu sử",
    "History": "Lịch sử", "Humor": "Hài hước", "Comics": "Truyện tranh",
    "Self Help": "Phát triển bản thân", "Philosophy": "Triết học",
    "Nonfiction": "Phi hư cấu", "Fiction": "Hư cấu", "Magic": "Phép thuật",
}


def fold(s):
    s = unicodedata.normalize("NFKD", s.lower().replace("đ", "d"))
    return " ".join(re.findall("[a-z0-9]+", s.encode("ascii", "ignore").decode()))


def _short_title(title: str) -> str:
    return re.sub(r"\s*\([^)]*\)\s*$", "", title).strip() or title


WORDS = {fold(k): g for g, label in GENRES.items() for k in (label, g)}
WORDS.update({"vien tuong": "Science Fiction", "bi an": "Mystery", "lang man": "Romance",
              "tinh cam": "Romance", "phieu luu": "Adventure", "ky ao": "Fantasy"})
TOKEN = re.compile(r"\b(?:(khong(?: co)?|tru|loai tru|bo qua|khong thich) )?(" +
                   "|".join(sorted(WORDS, key=len, reverse=True)) + r")\b")
PAGES = re.compile(r"\b(duoi|tren|toi da|it hon|nhieu hon) (\d{1,5}) trang\b")


class Catalog:
    def __init__(self, con, ranker):
        self.model = ranker
        rows = con.execute("SELECT id,title,authors,pages,genres,description FROM books ORDER BY id").fetchall()
        assert [r["id"] for r in rows] == ranker.ids.tolist()
        tags = [json.loads(r["genres"]) for r in rows]
        self.raw_genres = tags
        self.genre = {g: np.array([g in t for t in tags]) for g in GENRES}
        self.pages = np.array([r["pages"] or 0 for r in rows])
        self.titles = [r["title"] for r in rows]
        self.authors_raw = [r["authors"] for r in rows]
        self.author_lists = [[a.strip() for a in r["authors"].split(",") if a.strip()] for r in rows]
        self.author_sets = [{a.casefold() for a in al} for al in self.author_lists]
        self.names = [fold(r["title"] + " " + r["authors"]) for r in rows]
        self.desc = [fold(r["description"]) for r in rows]
        self._x_norms = np.maximum(1e-8, np.sqrt(ranker.X.multiply(ranker.X).sum(axis=1).A1))

    def search(self, query):
        mask = np.ones(len(self.names), dtype=bool)
        labels = []
        q = fold(query)
        if not q:
            return (mask if not query.strip() else ~mask), labels

        def page(m):
            n = int(m[2])
            mask[:] &= self.pages > 0
            if m[1] == "toi da":
                mask[:] &= self.pages <= n
                labels.append(f"≤ {n} trang")
            elif m[1] in ("duoi", "it hon"):
                mask[:] &= self.pages < n
                labels.append(f"< {n} trang")
            else:
                mask[:] &= self.pages > n
                labels.append(f"> {n} trang")
            return " "

        def tag(m):
            g = WORDS[m[2]]
            mask[:] &= ~self.genre[g] if m[1] else self.genre[g]
            labels.append(("Loại " if m[1] else "") + GENRES[g])
            return " "

        # Give a literal book or author name precedence over embedded genre words.
        literal = np.array([q in s for s in self.names])
        if q not in WORDS and literal.any() and not PAGES.search(q) and len(q) > 2:
            return literal, [query]
        q = TOKEN.sub(tag, PAGES.sub(page, q))
        q = re.sub(
            r"\b(?:goi y|cho toi|toi muon|toi thich|tim|doc|cuon|quyen|the loai|tieu thuyet|sach|truyen|co|ve|va|nhung|mot|hay|vui long|ngan|dai)\b",
            " ",
            q,
        )
        q = " ".join(q.split())
        if q:
            labels.append(q)
            key = {"rong": "dragon", "ma ca rong": "vampire", "phu thuy": "witch", "vu tru": "space"}.get(q, q)
            mask &= np.array([key in title or (len(key) > 2 and key in desc) for title, desc in zip(self.names, self.desc)])
        elif not labels:
            return literal, [query]
        return mask, labels

    def _explain_top(
        self,
        indexes: np.ndarray,
        ratings: dict[int, int],
        blocked: set[int],
        liked: list[str],
        filters: list[str],
    ) -> tuple[list[str], str]:
        """Build deterministic, evidence-backed Vietnamese reasons ONLY for Top-K items."""
        filter_note = f"Khớp điều kiện tìm kiếm: {', '.join(filters)}." if filters else ""
        if len(indexes) == 0:
            return [], filter_note

        m = self.model
        pos_bids = [b for b, r in ratings.items() if r >= 4 and b not in blocked and b in m.cols]
        sims = None
        if pos_bids:
            pos_cols = np.array([m.cols[b] for b in pos_bids], dtype=int)
            top_norms = self._x_norms[indexes][:, None]
            pos_norms = self._x_norms[pos_cols][None, :]
            sims = (m.X[indexes] @ m.X[pos_cols].T).toarray() / (top_norms * pos_norms)

        reasons: list[str] = []
        for k, idx in enumerate(indexes):
            reason = ""
            if sims is not None:
                best_j = max(
                    range(len(pos_bids)),
                    key=lambda j: (float(sims[k, j]), ratings[pos_bids[j]], -pos_bids[j]),
                )
                best_sim = float(sims[k, best_j])
                if best_sim > 0.08:
                    anchor_bid = pos_bids[best_j]
                    anchor_idx = m.cols[anchor_bid]
                    anchor_title = _short_title(self.titles[anchor_idx])
                    anchor_rating = ratings[anchor_bid]
                    shared_authors = [
                        a for a in self.author_lists[idx] if a.casefold() in self.author_sets[anchor_idx]
                    ]
                    anchor_genres = set(self.raw_genres[anchor_idx])
                    shared_genres = [
                        GENRES[g] for g in self.raw_genres[idx] if g in anchor_genres and g in GENRES
                    ][:2]
                    if shared_authors:
                        reason = (
                            f"Bạn đã chấm {anchor_rating} sao cho {anchor_title}. "
                            f"Hai cuốn cùng tác giả {shared_authors[0]}."
                        )
                    elif shared_genres:
                        reason = (
                            f"Bạn đã chấm {anchor_rating} sao cho {anchor_title}. "
                            f"Hai cuốn cùng thể loại {', '.join(shared_genres)}."
                        )
                    elif best_sim >= 0.12:
                        reason = (
                            f"Bạn đã chấm {anchor_rating} sao cho {anchor_title}, "
                            f"cuốn này có nội dung gần gũi."
                        )

            if not reason:
                overlap = [g for g in liked if self.genre[g][idx]]
                if overlap:
                    vi_genres = [GENRES[g] for g in overlap]
                    reason = f"Thuộc thể loại bạn chọn: {', '.join(vi_genres)}."

            if not reason:
                if len(ratings) == 0:
                    reason = "Sách được nhiều độc giả quan tâm trong thư viện."
                elif len(ratings) >= 5:
                    reason = "Gợi ý dựa trên lịch sử đọc của bạn và nhóm độc giả có gu tương đồng."

            reasons.append(reason)
        return reasons, filter_note

    def recommend(self, con, req, *, include_technical: bool = True):
        m, uid = self.model, req.user_id
        row = con.execute("SELECT genres FROM readers WHERE user_id=?", (uid,)).fetchone()
        liked = json.loads(row[0]) if row else []
        prior_affinity = np.mean([self.genre[g] for g in liked], axis=0) if liked else 0.0
        prior_vec = 1.0 + 4.0 * (0.65 * prior_affinity + 0.35 * m.pop)
        ratings = ml.user_ratings(con, uid)
        blocked = db.blocked_books(con, uid)
        mask, filters = self.search(req.query)
        req_weights = getattr(req, "weights", None)
        auto_stage, auto_weights = m.policy(len(ratings))
        try:
            stage, weights, parts, scores = m.score(uid, ratings, prior_affinity, req_weights)
        except ValueError as err:
            raise HTTPException(422, str(err)) from err
        # A dismissal is not an explicit rating. Penalize similar content separately.
        penalty = np.zeros(len(m.ids))
        if blocked:
            last = con.execute(
                "SELECT book_id FROM feedback_events WHERE user_id=? AND kind='not_for_me' "
                "GROUP BY book_id ORDER BY max(id) DESC LIMIT 10",
                (uid,),
            )
            negative = m.X[[m.cols[b] for b, in last]].sum(axis=0).A1
            penalty = 0.35 * (m.X @ (negative / max(1e-8, np.linalg.norm(negative))))
        final = np.clip(scores - penalty, 1, 5)
        omitted = set(ratings) | blocked
        indexes = m.top(final, omitted, mask)
        cards = db.cards(con, [int(m.ids[i]) for i in indexes]) if len(indexes) else {}
        reasons, filter_note = self._explain_top(indexes, ratings, blocked, liked, filters)
        prior_weight = 1.0 if stage == "start" else (0.1 if stage == "content" else 0.0)

        items = []
        for pos, i in enumerate(indexes):
            b = int(m.ids[i])
            item = {
                **cards[b],
                "pages": int(self.pages[i]),
                "reason": reasons[pos],
                "filter_note": filter_note,
            }
            if include_technical:
                item.update(
                    score=float(final[i]),
                    penalty=float(penalty[i]),
                    raw=float(scores[i]),
                    parts=None if parts is None else parts[:, i].tolist(),
                    overlap=[g for g in liked if self.genre[g][i]],
                    popularity=float(m.pop[i]),
                    prior_score=float(prior_vec[i]),
                    prior_weight=prior_weight,
                )
            items.append(item)

        if not include_technical:
            return {
                "items": items,
                "n": len(ratings),
                "genres": liked,
                "filters": filters,
            }

        return {
            "items": items,
            "stage": stage,
            "auto_stage": auto_stage,
            "n": len(ratings),
            "weights": weights.tolist(),
            "auto_weights": auto_weights.tolist(),
            "genres": liked,
            "hidden": len(blocked),
            "filters": filters,
            "version": db.feedback_version(con, uid),
        }


class Reader(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(max_length=40)
    genres: list[str] = Field(min_length=3, max_length=5)


class ReaderLiveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    user_id: int
    query: str = Field(default="", max_length=160)


class AdminLiveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    user_id: int
    query: str = Field(default="", max_length=160)
    weights: list[float] | None = Field(default=None, min_length=4, max_length=4)


def register(app, db_path, conn, need_user):
    bundle = db_path.parent / "live_v3.npz"
    catalog = None
    if bundle.is_file():
        with conn() as con:
            catalog = Catalog(con, Ranker(bundle))

    @app.get("/api/readers")
    def readers():
        with conn() as con:
            rows = con.execute(
                "SELECT u.id,u.name,r.genres,(SELECT count(*) FROM ratings WHERE user_id=u.id) n "
                "FROM readers r JOIN users u ON r.user_id=u.id ORDER BY u.id DESC"
            )
            return dict(
                genres=GENRES,
                readers=[dict(id=r[0], name=r[1], genres=json.loads(r[2]), n=r[3]) for r in rows],
            )

    @app.post("/api/readers", status_code=201)
    def create(body: Reader):
        name = " ".join(body.name.split())
        if len(name) < 2 or len(set(body.genres)) != len(body.genres) or set(body.genres) - GENRES.keys():
            raise HTTPException(422, "Nhập tên từ 2 ký tự và chọn 3–5 thể loại khác nhau.")
        try:
            with conn() as con, con:
                uid = con.execute("INSERT INTO users(name) VALUES (?)", (name,)).lastrowid
                con.execute(
                    "INSERT INTO readers VALUES (?,?,?)",
                    (uid, unicodedata.normalize("NFC", name.casefold()), json.dumps(body.genres)),
                )
                return dict(id=uid, name=name, genres=body.genres, n=0)
        except sqlite3.IntegrityError as err:
            raise HTTPException(409, "Tên này đã có trong thư viện. Hãy chọn tên khác.") from err

    @app.get("/api/readers/{uid}/history")
    def history(uid: int):
        with conn() as con:
            need_user(con, uid)
            return db.history(con, uid)

    @app.post("/api/live")
    def live(req: ReaderLiveRequest):
        if catalog is None:
            raise HTTPException(503, "Thiếu live_v3.npz cạnh cơ sở dữ liệu.")
        with conn() as con:
            need_user(con, req.user_id)
            return catalog.recommend(con, req, include_technical=False)

    @app.post("/api/admin/live")
    def admin_live(req: AdminLiveRequest):
        if catalog is None:
            raise HTTPException(503, "Thiếu live_v3.npz cạnh cơ sở dữ liệu.")
        with conn() as con:
            need_user(con, req.user_id)
            return catalog.recommend(con, req, include_technical=True)
