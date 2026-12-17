import json
from contextlib import closing
from bookrec import db, ml_hybrid


def test_backend_discards_format_before_limit(mini_repo,tmp_path):
    p=mini_repo/"books_mapped.jsonl"
    lines=p.read_text(encoding="utf-8").splitlines()
    row=json.loads(lines[0])
    row["genres"]=["Audiobook","audiobooks","...more","Fantasy","History"]
    lines[0]=json.dumps(row)
    p.write_text(chr(10).join(lines),encoding="utf-8")
    target=tmp_path/"clean.db"
    db.build(mini_repo,target)
    with closing(db.connect(target)) as c:
        assert db.cards(c,[1])[1]["genres"]==["Fantasy","History"]


def test_absent_cache_is_graceful(con,tmp_path):
    assert not ml_hybrid.for_user(con,ml_hybrid.load_cache(tmp_path/"missing.json"),1)["available"]


def test_feedback_refills_all_tabs(con):
    items=[{"b":i,"score":4.1} for i in (7,8,9,10)]
    cache={"users":{"1":{k:items for k in ("weighted","stacking","xgboost")}}}
    db.add_feedback(con,1,7,"rating",rating=4)
    db.add_feedback(con,1,8,"not_for_me",reason="off_taste")
    obj=ml_hybrid.for_user(con,cache,1,top_k=2)
    assert set(obj["books"])=={"9","10"}
    for stream in obj["streams"].values():
        assert [x["b"] for x in stream]==[9,10]
    assert len(items)==4
