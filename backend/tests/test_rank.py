import pytest

from bookrec import config, rank
from bookrec.ml import fit, user_ratings
from bookrec.rank import fuse


def test_fuse_rrf_merges_ranks():
    books = {b: {"authors": f"A{b}", "genres": ["G"]} for b in range(1, 6)}
    lists = {"svd": [{"b": 1}, {"b": 2}, {"b": 3}], "icf": [{"b": 2}, {"b": 4}]}
    cards = fuse(lists, books, read={3})
    assert [c["b"] for c in cards] == [2, 1, 4]
    assert cards[0]["ranks"] == {"svd": 2, "icf": 1} and cards[0]["rrf"] == pytest.approx(1 / 62 + 1 / 61, abs=1e-6)


def test_fuse_author_cap_avoid_weights_and_empty_lists():
    books = {1: {"authors": "Ann, X", "genres": ["G"]}, 2: {"authors": "ann", "genres": ["G"]},
             3: {"authors": "Ann", "genres": ["G"]}, 4: {"authors": "Bob", "genres": ["Horror"]}}
    lists = {"svd": [{"b": 1}, {"b": 2}, {"b": 3}, {"b": 4}], "ucf": []}
    assert [c["b"] for c in fuse(lists, books, set(), avoid={"Horror"})] == [1, 2]
    assert fuse(lists, books, set(), weights={"svd": 0}) == []


def test_fuse_pool_size_and_nb_likes():
    books = {b: {"authors": f"A{b}", "genres": []} for b in range(1, 41)}
    cards = fuse({"svd": [{"b": b} for b in range(1, 41)]}, books, set(), nb_likes={5: 3})
    assert len(cards) == config.POOL and cards[4]["nb_likes"] == 3 and cards[0]["nb_likes"] == 0


def test_default_pool_excludes_rated_and_blocked(cluster_con):
    m = fit(cluster_con, k=5)
    r = user_ratings(cluster_con, 1)
    pool, lists, ms = rank.default_pool(m, r, user_id=1)
    assert set(lists) == set(ms) == set(config.DEFAULT_SOURCES)
    assert pool and not {c["b"] for c in pool} & set(r)
    first = pool[0]["b"]
    assert first not in {c["b"] for c in rank.default_pool(m, r, user_id=1, blocked=frozenset({first}))[0]}
    assert len(pool) <= config.POOL == 30
