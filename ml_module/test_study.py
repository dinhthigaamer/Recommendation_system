"""Small, deterministic checks for the report protocol. Run from the repository root."""
from types import SimpleNamespace
import math
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix
from ml_module.classic_models import ContentBasedModel
from ml_module.hybrid_models import SwitchingHybridRecommender, WeightedHybridRecommender
from ml_module.data_loader import canonicalize_labels, load_and_split_data
from ml_module.evaluate import compute_ranking_metrics
from ml_module.study_metrics import Popularity, paired


def test_labels():
    assert canonicalize_labels(["sci-fi", "Science Fiction", "sci-fi-fantasy",
                                "YA", "young-adult"]) == ["science_fiction", "fantasy", "young_adult"]


def test_split_dedup_and_tiny_history(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    df = pd.DataFrame({"user_id":[1]*11+[2]*2, "book_id":list(range(10))+[0,1,2],
                       "rating":[3]*10+[5,4,2]})
    df.to_csv(data/"ratings.csv",index=False)
    monkeypatch.setattr("ml_module.data_loader.load_books_metadata", lambda root: pd.DataFrame())
    train,val,test,_ = load_and_split_data(tmp_path,seed=42)
    assert (len(train),len(val),len(test)) == (10,1,1)
    assert (train.user_id==2).sum()==2
    all_rows=pd.concat([train,val,test])
    assert not all_rows.duplicated(["user_id","book_id"]).any()
    assert all_rows.loc[all_rows.book_id==0,"rating"].item()==5
    assert test.equals(load_and_split_data(tmp_path,seed=42)[2])


def test_popularity_ties_and_filter():
    train=pd.DataFrame({"user_id":[1,2,3,4,5],"book_id":[3,3,3,2,1]})
    assert [r["book_id"] for r in Popularity(train).recommend(1,2)] == [1,2]


def test_metric_denominators_and_skip_ineligible():
    model=SimpleNamespace(recommend=lambda *args,**kwargs:[{"book_id":5},{"book_id":8}])
    m=compute_ranking_metrics(model,{1:{8,9},2:{5}},[1,2,3],2)
    assert m["Precision@2"]==0.5 and m["Recall@2"]==0.75 and m["HitRate@2"]==1
    disc=1/math.log2(3)
    assert m["NDCG@2"]==pytest.approx((1+disc/(1+disc))/2)


@pytest.mark.parametrize("ids",[[7,7],[7,9],[7,8,10]])
def test_diagnostics_reject_invalid_lists(ids):
    m=SimpleNamespace(user_seen={1:{9}},recommend=lambda *args,**kwargs:[{"book_id":b} for b in ids])
    with pytest.raises(ValueError):
        compute_ranking_metrics(m,{1:{7}},[1],2,details=[])


def test_paired_bootstrap_alignment():
    a=[dict(user=1,ndcg=.75),dict(user=2,ndcg=.5)]
    b=[dict(user=1,ndcg=.5),dict(user=2,ndcg=.25)]
    assert paired(a,b,n=30)==[.25,.25,.25]
    with pytest.raises(ValueError):
        paired(a,b[::-1])


def const(score):
    return SimpleNamespace(books_meta={},all_book_ids=np.array([1,2]),user_seen={},global_mean=3.,
        predict_batch=lambda users,books:np.full(len(users),score,dtype=np.float32),
        score_all_items=lambda uid:np.array([score,score],dtype=np.float32))


def test_switching_thresholds_and_batch_consistency():
    model=SwitchingHybridRecommender(const(5),const(3),const(1),{1:4,2:5,3:19,4:20})
    values=model.predict_batch([1,2,3,4],[1]*4)
    np.testing.assert_allclose(values,[5,4,4,2.2])
    for i,v in enumerate(values,1):
        assert model.score_all_items(i)[0]==pytest.approx(v)


def test_simplex_validation_only():
    model=WeightedHybridRecommender({"low":const(1),"high":const(5)})
    val=pd.DataFrame({"user_id":[1,2],"book_id":[1,2],"rating":[3.,3.]})
    assert model.tune_weights(val)==pytest.approx({"low":.5,"high":.5})


def test_constant_ratings_and_book_without_train():
    books=pd.DataFrame({"book_id":[1,2,3,4]})
    train=pd.DataFrame({"user_id":[1,1],"book_id":[1,2],"rating":[4.,4.]})
    cbf=ContentBasedModel(tfidf_matrix=csr_matrix([[1.,0.],[1.,0.],[1.,0.],[0.,1.]])).fit(train,books)
    recs=cbf.recommend(1,top_k=10)
    assert [r["book_id"] for r in recs]==[3,4]
    assert all(1<=r["score"]<=5 for r in recs)
