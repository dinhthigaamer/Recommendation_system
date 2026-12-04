import csv
import json
import random
from datetime import date
from types import SimpleNamespace

import pytest
from openai.types.responses import Response, ResponseOutputMessage, ResponseOutputText, ResponseUsage
from openai.types.responses.response_function_web_search import (
    ActionOpenPage,
    ActionSearch,
    ActionSearchSource,
    ResponseFunctionWebSearch,
)
from openai.types.responses.response_output_text import AnnotationURLCitation
from openai.types.responses.response_usage import InputTokensDetails, OutputTokensDetails

from bookrec.db import build, connect
from bookrec.schemas import WebFind

MORE = "...more"
# id, crawl title (None = crawl miss), crawl authors, csv year, crawl genres, crawl num_pages
BOOKS = [
    (1, "The Hunger Games (The Hunger Games, #1)", ["Suzanne Collins"], 2008,
     ["Young Adult", "Dystopia", "Fiction", "Fantasy", "Science Fiction", "Romance", "Adventure", MORE], 374),
    (2, "Harry Potter &amp;amp; Co", ["J.K. Rowling", "Mary GrandPré"], 1997,
     ["Fantasy", "Magic", "Young Adult", "Fiction", MORE], 309),
    (3, "Harry Potter and the Chamber of Secrets (Harry Potter, #2)", ["J.K. Rowling"], 1998,
     ["Fantasy", "Magic", "Young Adult", MORE], 341),
    (4, "Harry Potter and the Prisoner of Azkaban (Harry Potter, #3)", ["J.K. Rowling"], 1999,
     ["Fantasy", "Magic", "Young Adult"], 435),
    (5, "Harry Potter and the Goblet of Fire (Harry Potter, #4)", ["J.K. Rowling"], 2000,
     ["Fantasy", "Magic"], 734),
    (6, None, [], 1884, [], None),
    (7, "The Hobbit", ["J.R.R.  Tolkien"], 1937, ["Fantasy", "Classics", "Adventure", MORE], "Paperback"),
    (8, "The Fellowship of the Ring (The Lord of the Rings, #1)", ["J.R.R. Tolkien"], 1954,
     ["Fantasy", "Classics", "Adventure"], 398),
    (9, "Pride and Prejudice", ["Jane Austen"], 1813, ["Classics", "Romance", "Fiction", MORE], 279),
    (10, "Twilight (Twilight, #1)", ["Stephenie Meyer"], 2005, ["Young Adult", "Fantasy", "Romance", "Vampires"], 498),
    (11, "Mockingjay (The Hunger Games, #3)", ["Suzanne Collins"], 2010, ["Young Adult", "Dystopia", "Science Fiction"], 390),
    (12, "Emma", ["Jane Austen"], None, ["Classics", "Romance"], 474),
]
CSV_FALLBACK = {6: ("The Adventures of Huckleberry Finn", "Mark Twain, John Seelye", 3.8, 953758)}
TAGS = ["to-read", "fantasy", "favorites", "young-adult", "classics", "harry-potter", "dystopia", "sci-fi/fantasy",
        "romance", "magic", "adventure", "series", "fiction", "owned"]
# book id -> tag names, highest count first
BOOK_TAGS = {
    1: ["to-read", "young-adult", "dystopia", "favorites", "fiction", "adventure"],
    2: ["to-read", "fantasy", "sci-fi/fantasy", "harry-potter", "magic", "young-adult", "owned", "series", "fiction",
        "adventure", "classics", "romance", "dystopia"],
    3: ["to-read", "fantasy", "harry-potter", "magic"],
    4: ["fantasy", "harry-potter", "magic"],
    5: ["fantasy", "harry-potter", "favorites"],
    6: ["to-read", "classics", "adventure"],
    7: ["to-read", "fantasy", "classics", "adventure"],
    8: ["fantasy", "classics", "adventure"],
    9: ["to-read", "classics", "romance", "fiction"],
    10: ["to-read", "young-adult", "romance", "fantasy"],
    11: ["young-adult", "dystopia", "series"],
    12: ["classics", "romance"],
}
# (user_id, book_id, rating), interleaved like the real file
RATINGS = [
    (1, 2, 5), (2, 9, 5), (3, 1, 3), (1, 7, 5), (2, 12, 5), (1, 1, 4), (3, 10, 5), (1, 8, 4), (2, 6, 4),
    (1, 6, 4), (3, 11, 4), (2, 10, 1), (1, 9, 2), (3, 2, 2), (2, 7, 3),
]


def _write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def write_repo(repo, books, ratings, tags, book_tags, csv_fallback=None, desc=None):
    """Write a Goodbooks layout. books: (id, crawl title or None, crawl authors, csv year, crawl genres, num_pages)."""
    csv_fallback, desc = csv_fallback or {}, desc or {}
    (repo / "data").mkdir(parents=True)
    with open(repo / "books_mapped.jsonl", "w", encoding="utf-8") as f:
        for bid, title, authors, _, genres, pages in books:
            crawled = title is not None
            f.write(json.dumps({
                "book_id": bid, "goodreads_book_id": 1000 + bid, "title": title, "authors": authors,
                "num_pages": pages, "rating_value": round(4 + bid / 100, 2) if crawled else None,
                "ratings_count": 5000 * bid if crawled else None, "genres": genres,
                "description": desc.get(bid, f"  Book {bid}\n\n is   good. ") if crawled else None,
            }) + "\n")
    books_csv = []
    for bid, title, authors, year, _, _ in books:
        t, a, r, n = csv_fallback.get(bid, (title, ", ".join(authors), 3.5, 100))
        books_csv.append((bid, 1000 + bid, a, "" if year is None else f"{year}.0", t, r, n))
    _write_csv(repo / "data/books.csv", ["book_id", "goodreads_book_id", "authors", "original_publication_year",
                                         "title", "average_rating", "ratings_count"], books_csv)
    _write_csv(repo / "data/ratings.csv", ["user_id", "book_id", "rating"], ratings)
    _write_csv(repo / "data/tags.csv", ["tag_id", "tag_name"], list(enumerate(tags)))
    _write_csv(repo / "data/book_tags.csv", ["goodreads_book_id", "tag_id", "count"],
               [(1000 + bid, tags.index(t), 100 - i) for bid, ts in book_tags.items() for i, t in enumerate(ts)])
    return repo


@pytest.fixture
def mini_repo(tmp_path):
    """Tiny Goodbooks layout with the quirks of the real crawl."""
    return write_repo(tmp_path / "repo", BOOKS, RATINGS, TAGS, BOOK_TAGS, CSV_FALLBACK)


CLUSTER_TAGS = ["fantasy", "magic", "dragons", "romance", "love", "wedding"]


def cluster_data(seed=7):
    """30 books in two taste clusters (1-15 fantasy, 16-30 romance), 3 books per author (author = (id - 1) // 3),
    and 40 users: users 1-20 rate 12 fantasy books 4-5 and 5 romance books 1-2, users 21-40 the reverse."""
    rng = random.Random(seed)
    books, book_tags, desc, ratings = [], {}, {}, []
    for bid in range(1, 31):
        fantasy = bid <= 15
        books.append((bid, f"{'Quest' if fantasy else 'Heart'} {bid}", [f"Author {(bid - 1) // 3}"], 2000 + bid,
                      ["Fantasy", "Magic"] if fantasy else ["Romance", "Contemporary"], 300))
        book_tags[bid] = ["fantasy", "magic", "dragons"] if fantasy else ["romance", "love", "wedding"]
        desc[bid] = "dragon wizard quest sword kingdom" if fantasy else "love wedding heart kiss summer"
    for uid in range(1, 41):
        mine, other = (range(1, 16), range(16, 31)) if uid <= 20 else (range(16, 31), range(1, 16))
        ratings += [(uid, b, rng.choice([4, 5, 5])) for b in rng.sample(list(mine), 12)]
        ratings += [(uid, b, rng.choice([1, 2])) for b in rng.sample(list(other), 5)]
    return books, book_tags, desc, ratings


@pytest.fixture
def cluster_db(tmp_path):
    """Path of a built DB with two taste clusters; see cluster_data."""
    books, book_tags, desc, ratings = cluster_data()
    repo = write_repo(tmp_path / "cluster", books, ratings, CLUSTER_TAGS, book_tags, desc=desc)
    build(repo, tmp_path / "cluster.db")
    return tmp_path / "cluster.db"


@pytest.fixture
def cluster_con(cluster_db):
    c = connect(cluster_db)
    yield c
    c.close()


@pytest.fixture
def con(mini_repo, tmp_path):
    build(mini_repo, tmp_path / "test.db")
    c = connect(tmp_path / "test.db")
    yield c
    c.close()


class FakeClient:
    """Stands in for OpenAI: create/parse pop the next queued result (raise it if it is an exception)."""

    def __init__(self, *queue):
        self.queue = list(queue)
        self.calls = []  # kwargs of every create/parse call, in order
        self.responses = SimpleNamespace(create=self._next, parse=self._next)

    def _next(self, **kw):
        self.calls.append(kw)
        item = self.queue.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


def usage(input_tokens=100, output_tokens=50, cached_tokens=0, reasoning_tokens=0):
    return ResponseUsage(
        input_tokens=input_tokens, output_tokens=output_tokens, total_tokens=input_tokens + output_tokens,
        input_tokens_details=InputTokensDetails(cached_tokens=cached_tokens, cache_write_tokens=0),
        output_tokens_details=OutputTokensDetails(reasoning_tokens=reasoning_tokens))


def search(query, *urls):
    """ActionSearch with one source per url."""
    return ActionSearch(type="search", query=query, sources=[ActionSearchSource(type="url", url=u) for u in urls])


def search_response(text, actions, citations=(), status="completed"):
    """Real SDK Response: one web_search_call per action, then one message.

    citations: (title, url) pairs, attached to the text as url_citation annotations.
    """
    output = [ResponseFunctionWebSearch(id=f"ws_{i}", type="web_search_call", status="completed", action=a)
              for i, a in enumerate(actions)]
    annotations = [AnnotationURLCitation(type="url_citation", title=t, url=u, start_index=0, end_index=len(text))
                   for t, u in citations]
    output.append(ResponseOutputMessage(
        id="msg_0", type="message", role="assistant", status="completed",
        content=[ResponseOutputText(type="output_text", text=text, annotations=annotations)]))
    return Response(id="resp_0", object="response", created_at=0, model="gpt-5.4-mini", output=output,
                    parallel_tool_calls=True, tool_choice="auto", tools=[], status=status, usage=usage())


def parse_result(parsed, status="completed"):
    """Stand-in for ParsedResponse; parsed is the pydantic object (None = refusal)."""
    return SimpleNamespace(output_parsed=parsed, status=status, output=[], output_text="", usage=usage())


TODAY = date(2026, 11, 15)
TOR, RIOT, PAGE = "https://www.tor.com/best-2025/", "https://bookriot.com/new-fantasy", "https://reviews.net/page"
ACTIONS = [search("new fantasy books 2025", TOR, "https://example.com/a"),
           ActionSearch(type="search", queries=["tolkien new", "rowling new"], sources=None),
           search("new releases like The Hobbit", RIOT),
           ActionOpenPage(type="open_page", url=PAGE)]
CITATIONS = [("Tor best of 2025", "https://www.tor.com/best-2025/?utm_source=openai")]


def find(title, url=RIOT, year=2025, author="A Writer", facet="f1", snippet="Quote."):
    return WebFind(title=title, author=author, year=year, url=url, snippet=snippet, matched_facet=facet)


@pytest.fixture(autouse=True)
def pin_rrf_weights(monkeypatch):
    """Task 18 writes tuned weights into config; tests keep 1.0 so fixture pools stay as measured."""
    from bookrec import config
    monkeypatch.setattr(config, "RRF_WEIGHTS", dict.fromkeys(config.DEFAULT_SOURCES, 1.0))
