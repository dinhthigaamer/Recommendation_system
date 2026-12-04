"""Lược đồ thông điệp và trạng thái chạy của luồng K3."""
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, create_model

from .config import ALPHA


class Facet(BaseModel):
    id: str
    label: str
    polarity: Literal["like", "avoid"]
    evidence_book_ids: list[int]


class ReaderProfile(BaseModel):
    facets: list[Facet]
    anchors: list[int]
    summary: str


class SourceCall(BaseModel):
    tool: Literal["user_cf", "item_cf", "svd", "tfidf_query", "tfidf_anchor", "tag_filter", "popularity"]
    weight: float
    keywords: list[str]
    genres: list[str]


class Plan(BaseModel):
    must: list[str]
    should: list[str]
    avoid: list[str]
    profile_weight: float
    sources: list[SourceCall]
    assumptions: list[str]


class Verdict(BaseModel):
    book_id: int
    fit: Literal["strong", "ok", "weak", "contradict"]
    matched_facets: list[str]
    violated: list[str]
    reason: str


class Reject(BaseModel):
    book_id: int
    code: Literal["off_taste", "violates_request", "duplicate_feel", "already_known"]
    reason: str


class RevisionOp(BaseModel):
    op: Literal["exclude_ids", "boost_facet", "add_genre", "exclude_genre",
                "cap_per_author", "prefer_less_popular", "fetch_more"]
    arg: str


class Critique(BaseModel):
    rejects: list[Reject]
    list_issues: list[Literal["too_similar", "too_popular", "misses_request", "ignores_avoid"]]
    revision: list[RevisionOp]


class WebFind(BaseModel):
    title: str
    author: str
    year: int  # 0 khi nguồn không ghi năm, W2 sẽ loại
    url: str
    snippet: str
    matched_facet: str


class Verdicts(BaseModel):
    verdicts: list[Verdict]


class WebFinds(BaseModel):
    finds: list[WebFind]


class BookCard(BaseModel):
    book_id: int
    title: str
    authors: str
    genres: list[str]
    description: str  # tối đa 300 ký tự


class Flags(BaseModel):
    use_profiler: bool = True
    use_planner: bool = True
    use_verifier: bool = True
    use_critic: bool = True
    use_revision: bool = True


@dataclass
class RunState:
    run_id: str
    user_id: int
    stream: Literal["s1", "s2", "s3", "search"]
    flags: Flags
    deadline: float  # giá trị time.monotonic() khi hết ngân sách luồng
    ratings: dict[int, int] = field(default_factory=dict)
    blocked: set[int] = field(default_factory=set)  # sách "không hợp với tôi"
    profile: ReaderProfile | None = None
    profile_kind: Literal["llm", "code"] = "code"
    query: str | None = None
    plan: Plan | None = None
    pool: list[dict] = field(default_factory=list)  # thẻ của rank.fuse
    verdicts: dict[int, Verdict] = field(default_factory=dict)
    alpha: float = ALPHA
    items: list[dict] = field(default_factory=list)
    critique: Critique | None = None
    revisions: int = 0
    labels: list[str] = field(default_factory=list)  # nhãn dự phòng hiện cho người dùng


def verdicts_model(ids: list[int]) -> type[BaseModel]:
    """Như Verdicts, nhưng book_id chỉ nhận một trong ids."""
    v = create_model("Verdict", __base__=Verdict, book_id=(Literal[tuple(ids)], ...))
    return create_model("Verdicts", verdicts=(list[v], ...))


def critique_model(ids: list[int]) -> type[BaseModel]:
    """Như Critique, nhưng Reject.book_id chỉ nhận một trong ids."""
    r = create_model("Reject", __base__=Reject, book_id=(Literal[tuple(ids)], ...))
    return create_model("Critique", __base__=Critique, rejects=(list[r], ...))


def clip_profile(p: ReaderProfile) -> ReaderProfile:
    """Cắt hồ sơ: 8 facet, 5 anchor, 60 từ đầu của summary."""
    return ReaderProfile(facets=p.facets[:8], anchors=p.anchors[:5], summary=" ".join(p.summary.split()[:60]))


def clip_plan(p: Plan) -> Plan:
    """Cắt kế hoạch: 5 nguồn, profile_weight trong [0, 1], weight âm thành 0."""
    srcs = [s.model_copy(update={"weight": max(0.0, s.weight)}) for s in p.sources[:5]]
    return p.model_copy(update={"sources": srcs, "profile_weight": min(1.0, max(0.0, p.profile_weight))})
