"""Inspect a ranking against the held-out ratings of one reader."""
from pathlib import Path
import json
from .data_loader import load_and_split_data

def main(uid=20507):
    folder=Path(__file__).resolve().parent
    data=json.loads((folder/"results/quick_42.json").read_text(encoding="utf-8"))
    train, val, test, books=load_and_split_data(folder.parent,max_users=2000,seed=42)
    titles=books.set_index("book_id").title.to_dict()
    truth=test[test.user_id==uid].set_index("book_id").rating.to_dict()
    for m in ("CBF","WeightedHybrid","StackingHybrid","XGBoost"):
        r=next(row for row in data["study"]["per_user"][m] if row["user"]==uid)
        print(m,r["hits"],r["ndcg"])
        assert r["hits"]==sum(truth.get(bid,0)>=4 for bid in r["ids"])
        for rank,bid in enumerate(r["ids"],1):
            print(rank,bid,titles[bid],truth.get(bid,"-"))
if __name__=="__main__":
    main()
