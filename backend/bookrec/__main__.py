"""CLI: python -m bookrec build-db | build-ml-hybrid | run STREAM USER_ID | show RUN_ID | replay RUN_ID SEQ | serve | seed-demo | export-demo | import-demo | eval-db | eval | tune | eval-llm | tokens | audit"""
import argparse
import json
import os
from contextlib import closing
from pathlib import Path

from bookrec import config, db

BACKEND = Path(__file__).resolve().parent.parent


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="bookrec")
    p.add_argument("--db", type=Path, help="default: bookrec.db, or eval.db for eval")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build-db", help="build the SQLite DB from the Goodbooks files")
    b.add_argument("--repo", type=Path, default=BACKEND.parent)
    bm = sub.add_parser("build-ml-hybrid", help="fit ml_module models and export ml_hybrid_cache.json for the web UI")
    bm.add_argument("--repo", type=Path, default=BACKEND.parent)
    bm.add_argument("--out", type=Path, default=BACKEND / "ml_hybrid_cache.json")
    r = sub.add_parser("run", help="run one stream and print the run as JSON; DEMO_REPLAY=1 prints the saved run")
    r.add_argument("stream", choices=["s1", "s2", "s3", "search"])
    r.add_argument("user_id", type=int)
    r.add_argument("--query")
    rp = sub.add_parser("replay", help="rerun one stored LLM step and compare with the saved output")
    rp.add_argument("run_id")
    rp.add_argument("seq", type=int)
    s = sub.add_parser("show", help="print a run with its trace steps")
    s.add_argument("run_id")
    sv = sub.add_parser("serve", help="serve the API and the demo UI on 127.0.0.1; DEMO_REPLAY=1 replays saved runs")
    sv.add_argument("--port", type=int, default=8000)
    for name, helptext in (("seed-demo", "run the sample readers' streams (fallback traces without OPENAI_API_KEY)"),
                           ("export-demo", "write the sample readers' runs, events and snapshots to demo_seed.json"),
                           ("import-demo", "load demo_seed.json into the DB, skipping rows already there")):
        sd = sub.add_parser(name, help=helptext)
        if name != "seed-demo":
            sd.add_argument("--file", type=Path, default=BACKEND / "demo_seed.json")
    e = sub.add_parser("eval-db", help="copy the DB and move held-out ratings into a heldout table")
    e.add_argument("--src", type=Path, default=BACKEND / "bookrec.db")
    e.add_argument("--dst", type=Path, default=BACKEND / "eval.db")
    e.add_argument("--order", choices=["random", "time"], default="random")
    v = sub.add_parser("eval", help="score arms B1-B5t on the held-out ratings of eval.db")
    v.add_argument("--db", type=Path, default=argparse.SUPPRESS)  # also accepted after the command
    v.add_argument("--split", choices=["validation", "cold", "test"], default="validation")
    v.add_argument("--users", choices=["all", "llm"], default="all", help="llm: only the balanced LLM-eval sample")
    v.add_argument("--limit", type=int, help="evaluate only the first N users by id")
    v.add_argument("--out", type=Path, help="JSON result path, default eval_out/<split>.json")
    t = sub.add_parser("tune", help="tune baselines B2-B5 on the validation split and write eval_out/baselines.md")
    t.add_argument("--db", type=Path, default=argparse.SUPPRESS)
    t.add_argument("--out", type=Path, default=BACKEND / "eval_out" / "baselines.md")
    el = sub.add_parser("eval-llm", help="score the LLM arms (A0-A6, B6) on the LLM-eval sample, with a call cap")
    el.add_argument("--db", type=Path, default=argparse.SUPPRESS)
    el.add_argument("--split", choices=["validation", "cold", "test"], required=True)
    el.add_argument("--arms", default="A0,A1,A2,A3")
    el.add_argument("--limit", type=int, help="run only the first N sample users by id")
    el.add_argument("--max-calls", type=int, required=True, help="stop once this many LLM calls were made")
    el.add_argument("--alpha", type=float, default=config.ALPHA)
    el.add_argument("--tune-alpha", action="store_true", help="validation only: pick alpha before the run")
    el.add_argument("--checkpoint", type=Path, help="default eval_out/<split>-arms.json")
    tk = sub.add_parser("tokens", help="print token, latency and fallback tables from runs and run_steps")
    tk.add_argument("--db", type=Path, default=argparse.SUPPRESS)
    au = sub.add_parser("audit", help="check eval.db traces for held-out leakage (spec 5 checks 1, 2, 3, 5, 7, 8)")
    au.add_argument("--db", type=Path, default=argparse.SUPPRESS)
    a = p.parse_args(argv)
    a.db = a.db or BACKEND / ("eval.db" if a.cmd in ("eval", "tune", "eval-llm", "tokens", "audit") else "bookrec.db")

    if a.cmd == "build-db":
        print(db.build(a.repo, a.db))
        return
    if a.cmd == "build-ml-hybrid":
        from bookrec import ml_hybrid

        print(json.dumps(ml_hybrid.build_cache(a.repo, a.out), ensure_ascii=False))
        return
    if a.cmd == "eval-db":
        from bookrec import evalh

        if not a.src.exists():
            p.error(f"{a.src} not found: run build-db first")
        print(evalh.make_eval_db(a.src, a.dst, order=a.order))
        return
    if not a.db.exists():
        p.error(f"{a.db} not found: run {'eval-db' if a.cmd in ('eval', 'tune', 'eval-llm', 'tokens', 'audit') else 'build-db'} first")
    if a.cmd == "serve":
        from bookrec import api

        api.serve(a.db, a.port)
        return
    with closing(db.connect(a.db)) as con:
        if a.cmd == "eval":
            from bookrec import evalh, ml

            users = evalh.load_users(con, a.split)
            if a.users == "llm":
                users = {u: users[u] for u in evalh.llm_users(users)}
            users = dict(list(users.items())[:a.limit])
            if not users:
                p.error(f"no users with held-out positives in split {a.split}")
            groups = dict.fromkeys(users, "cold") if a.split == "cold" else None
            res = evalh.evaluate(ml.fit(con, k=max(evalh.SVD_KS)), users, svd_ks=evalh.SVD_KS, groups=groups,
                                 tune=a.split == "validation")
            out = a.out or BACKEND / "eval_out" / f"{a.split}.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(res, indent=2))
            print(evalh.report(res))
            return
        if a.cmd == "tune":
            from bookrec import evalh

            users = evalh.load_users(con, "validation")
            res = evalh.tune_baselines(con, users)
            a.out.parent.mkdir(parents=True, exist_ok=True)
            a.out.write_text(evalh.tune_report(res, len(users)) + "\n")
            print(json.dumps({"params": res["params"], "weights": res["weights"]}))
            return
        if a.cmd == "tokens":
            from bookrec import evalllm

            print(evalllm.token_report(con))
            return
        if a.cmd == "audit":
            from bookrec import evalllm

            res = evalllm.audit(con)
            for k, v in res.items():
                print(f"check {k}: {'OK' if v['ok'] else 'FAIL'} {json.dumps(v['value'])[:200]} ({v['detail']})")
            if not all(v["ok"] for v in res.values()):
                raise SystemExit(1)
            return
        if a.cmd == "eval-llm":
            from bookrec import evalh, evalllm, llm, ml

            if a.tune_alpha and a.split != "validation":
                p.error("--tune-alpha runs on the validation split only")
            arms = a.arms.split(",")
            if bad := [x for x in arms if x not in ("A0", "A1", *evalllm.ARMS)]:
                p.error(f"unknown arms {bad}")
            users = evalh.load_users(con, a.split)
            users = {u: users[u] for u in evalh.llm_users(users)}
            ids = sorted(users)[:a.limit]
            if not ids:
                p.error(f"no users with held-out positives in split {a.split}")
            client, m, alpha, since = llm.client_or_none(), ml.fit(con), a.alpha, None
            if a.tune_alpha:
                tuned = evalllm.tune_alpha(con, m, ids, users, client=client, max_calls=a.max_calls)
                alpha, since = tuned["alpha"], tuned["start"]
                print(f"alpha {alpha} (tuned on validation, {tuned['n']}/{len(ids)} users, {tuned['calls']} lần gọi"
                      f"{', dừng vì chạm trần --max-calls' if tuned['stopped'] else ''}): {tuned['table']}")
            ck = a.checkpoint or BACKEND / "eval_out" / f"{a.split}-arms.json"
            try:
                res = evalllm.run_arms(con, m, ids, users, arms, client=client, alpha=alpha, max_calls=a.max_calls,
                                       checkpoint=ck, split=a.split, since=since)
            except ValueError as e:
                p.error(str(e))
            print(evalllm.report(res))
            return
        if a.cmd == "run":
            from bookrec import flow, llm, ml

            client = llm.client_or_none()
            if client is None and os.environ.get("DEMO_REPLAY") == "1":
                rid = flow.saved_run(con, a.user_id, a.stream, query=a.query)
                if rid is None:
                    p.error("DEMO_REPLAY=1 and no saved run for this stream")
            else:
                run = getattr(flow, f"run_{a.stream}")
                rid = run(con, None if a.stream == "s2" else ml.fit(con), a.user_id, client=client, query=a.query)
            print(json.dumps(db.run_detail(con, rid), ensure_ascii=False, indent=2))
            return
        if a.cmd in ("seed-demo", "export-demo", "import-demo"):
            from bookrec import llm, ml, seed

            if a.cmd == "seed-demo":
                res = seed.seed(con, ml.fit(con), client=llm.client_or_none())
                print(json.dumps(res, ensure_ascii=False, indent=2))
            elif a.cmd == "export-demo":
                print(seed.export_seed(con, a.file), "rows ->", a.file)
            else:
                if not a.file.exists():
                    p.error(f"{a.file} not found")
                print(seed.import_seed(con, a.file), "rows imported")
            return
        if a.cmd == "replay":
            from bookrec import flow, llm

            try:
                res = flow.replay_step(con, a.run_id, a.seq, client=llm.client_or_none())
            except ValueError as e:
                p.error(str(e))
            print(json.dumps(res, ensure_ascii=False, indent=2))
            return
        d = db.run_detail(con, a.run_id)
        if d is None:
            p.error(f"run {a.run_id} not found")
        print(json.dumps(d, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
