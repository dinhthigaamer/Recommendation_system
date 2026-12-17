"""Evaluate the serving code on disjoint readers. No inferred onboarding choices."""
import json
from time import perf_counter
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from .prepare_v3 import ROOT, RESULT, metrics
from backend.bookrec.live import Ranker


def run():
    m = Ranker(ROOT / "backend/live_v3.npz")
    data = pd.read_csv(ROOT/"data/ratings.csv", dtype="int32").drop_duplicates(["user_id","book_id"],keep="last")
    rng = np.random.default_rng(4613)
    counts = data.groupby("user_id").size()
    candidates = rng.permutation([u for u in counts[counts>=30].index if u not in m.users])[:400]
    byuser = data[data.user_id.isin(candidates)].groupby("user_id")
    samples, results = [], {}
    for uid in candidates:
        df = byuser.get_group(uid)
        sample = df.iloc[rng.permutation(len(df))[:30]]
        test = sample.iloc[20:]
        truth = set(test[test.rating >= 4].book_id)
        if not truth:
            continue
        assert uid not in m.users and not set(sample.book_id.iloc[:20]) & truth
        samples.append(int(uid))
        for n in (0,1,3,5,10,20):
            ratings = dict(zip(sample.book_id.iloc[:n],sample.rating.iloc[:n]))
            start = perf_counter()
            stage, _, parts, score = m.score(int(uid), ratings)
            excluded = set(ratings)
            order = m.top(score, excluded)
            ms = (perf_counter() - start) * 1000
            variants = {"auto": order, "popular": m.top(m.pop, excluded)}
            if n:
                variants.update(cbf=m.top(parts[-1], excluded), fixed=m.top(m.weights @ parts,excluded))
            for key, idx in variants.items():
                results.setdefault(f"{n}/{key}", []).append(dict(user=int(uid), **metrics(m.ids[idx],truth),
                                                              **({"ms":ms} if key=="auto" else {})))
        if len(samples) == 200:
            break
    summary={}
    for key, rows in results.items():
        summary[key] = {col:float(np.mean([r[col] for r in rows])) for col in rows[0] if col!="user"}
        if "ms" in rows[0]:
            summary[key]["p95_ms"]=float(np.percentile([r["ms"] for r in rows],95))
        print(key,round(summary[key]["ndcg"],5),round(summary[key]["hr"],4))
    (RESULT/"cold_v3.json").write_text(json.dumps(dict(users=samples, summary=summary, rows=results),indent=1),encoding="utf-8")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
