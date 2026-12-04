import numpy as np

from bookrec import ml
from bookrec.ml import (
    fit,
    icf_topk,
    neighbour_likes,
    neighbours,
    popular_in_genres,
    run_tools,
    svd_topk,
    tfidf_topk,
    ucf_topk,
    user_ratings,
)


def test_fit_shapes(cluster_con):
    m = fit(cluster_con, k=5)
    assert m.R.shape == (40, 30) and m.Q.shape == (5, 30) and m.R.nnz == 680
    assert not np.isnan(m.Mn.data).any()


def test_svd_recommends_own_cluster(cluster_con):
    m = fit(cluster_con, k=5)
    r = user_ratings(cluster_con, 1)
    out = svd_topk(m, r, n=3, k=1)               # the fixture has one taste axis; factors 2-5 fit noise
    assert len(out) == 3 and all(x["b"] <= 15 and x["b"] not in r for x in out)
    assert set(out[0]) >= {"b", "score", "f", "term", "reps"}


def test_svd_fold_in_equals_projection(cluster_con):
    m = fit(cluster_con, k=5)
    r = user_ratings(cluster_con, 3)
    p = m.Rc[m.row[3]] @ m.Q.T                   # TruncatedSVD transform of the train row
    best = int(np.argmax(np.where(np.isin(m.ids, list(r)), -np.inf, (p @ m.Q).ravel())))
    assert svd_topk(m, r, n=1)[0]["b"] == m.ids[best]


def test_equal_ratings_give_no_svd_list(cluster_con):
    m = fit(cluster_con, k=5)
    assert svd_topk(m, {1: 5, 2: 5, 3: 5}) == []


def test_popular_in_genres_uses_liked_genres(cluster_con):
    m = fit(cluster_con, k=5)
    out = popular_in_genres(m, {1: 5, 2: 4, 16: 1}, n=50)
    assert out and all(x["b"] <= 15 for x in out) and out[0]["genre"] in {"Fantasy", "Magic"}
    counts = [x["count"] for x in out]
    assert counts == sorted(counts, reverse=True)


def test_neighbours_same_cluster_and_no_self(cluster_con):
    m = fit(cluster_con, k=5)
    nb = neighbours(m, user_ratings(cluster_con, 1), user_id=1)
    assert nb and all(u <= 20 and u != 1 for u, _ in nb) and len(nb) <= 25
    assert [s for _, s in nb] == sorted((s for _, s in nb), reverse=True)


def test_ucf_and_icf_recommend_own_cluster(cluster_con):
    m = fit(cluster_con, k=5)
    r = user_ratings(cluster_con, 21)
    for tool in (ucf_topk, icf_topk):
        out = tool(m, r, user_id=21, n=3)
        assert out and all(16 <= x["b"] <= 30 and x["b"] not in r for x in out)
        assert all(np.isfinite(x["score"]) for x in out)


def test_neighbour_likes_counts(cluster_con):
    m = fit(cluster_con, k=5)
    nb = neighbours(m, user_ratings(cluster_con, 1), user_id=1)
    likes = neighbour_likes(m, nb)
    assert likes and max(likes.values()) <= len(nb) and all(b <= 15 for b, c in likes.items() if c >= 3)


def test_cold_user_has_no_ucf(cluster_con):
    m = fit(cluster_con, k=5)
    assert ucf_topk(m, {1: 5, 2: 5, 3: 4, 4: 4, 16: 1}) == []
    assert icf_topk(m, {1: 5, 2: 5, 3: 4, 4: 4, 16: 1})


def test_unrated_book_never_recommended(cluster_con):
    cluster_con.execute("DELETE FROM ratings WHERE book_id = 15")
    m = fit(cluster_con, k=5)
    r = user_ratings(cluster_con, 1)
    for tool in (ucf_topk, icf_topk, svd_topk):
        assert all(x["b"] != 15 for x in tool(m, r, user_id=1, n=50))


def test_tfidf_own_cluster_with_reasons(cluster_con):
    m = fit(cluster_con, k=5)
    out = tfidf_topk(m, user_ratings(cluster_con, 1), n=3)
    assert all(x["b"] <= 15 for x in out) and out[0]["why"] and out[0]["anchor"] <= 15


def test_tfidf_equal_ratings_fallback(cluster_con):
    m = fit(cluster_con, k=5)
    out = tfidf_topk(m, {1: 5, 2: 5}, n=3)
    assert out and all(x["b"] <= 15 for x in out)


def test_run_tools(cluster_con):
    m = fit(cluster_con, k=5)
    lists, ms = run_tools(m, user_ratings(cluster_con, 1), user_id=1, names=("svd", "item_cf", "user_cf", "tfidf_anchor", "popularity"))
    assert set(lists) == set(ms) == {"svd", "item_cf", "user_cf", "tfidf_anchor", "popularity"}


def test_svd_is_exact_so_slices_match_smaller_fits(cluster_con):
    big, small = fit(cluster_con, k=5, seed=1), fit(cluster_con, k=2, seed=2)
    assert np.allclose(np.abs(big.Q[:2]), np.abs(small.Q), atol=1e-8)


def test_svd_default_uses_svd_k(cluster_con, monkeypatch):
    m = fit(cluster_con, k=5)
    monkeypatch.setattr(ml, "SVD_K", 1)
    r = user_ratings(cluster_con, 1)
    assert svd_topk(m, r, n=10) == svd_topk(m, r, n=10, k=1)


def test_tools_use_spec_names():
    assert set(ml.TOOLS) == {"user_cf", "item_cf", "svd", "tfidf_anchor", "popularity", "tfidf_query", "tag_filter"}


def test_tfidf_query_and_tag_filter(cluster_con):
    m = fit(cluster_con, k=5)
    r = user_ratings(cluster_con, 1)
    q = ml.tfidf_query(m, r, keywords=["dragon", "wizard"], n=5)
    assert q and all(x["b"] <= 15 and x["b"] not in r for x in q)
    assert ml.tfidf_query(m, r, keywords=[], n=5) == [] and ml.tfidf_query(m, r, keywords=["zzzz"], n=5) == []
    t = ml.tag_filter(m, r, genres=["Romance"], n=5)
    assert t and all(x["b"] >= 16 and x["b"] not in r for x in t)


def test_explain_labels(cluster_con):
    m = fit(cluster_con, k=5)
    r = user_ratings(cluster_con, 1)
    b = next(b for b in range(1, 16) if b not in r)
    assert ml.explain(m, r, [b])[b] and ml.explain(m, {}, [b]) == {}
