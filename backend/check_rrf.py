"""Rebuild validation results with the fixed weights used by the web app."""
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
import json
from bookrec import ml, db, evalh


def main():
    here = Path(__file__).resolve().parent
    with TemporaryDirectory() as tmp:
        src = Path(tmp) / "bookrec.db"
        dst = Path(tmp) / "eval.db"
        print(db.build(here.parent, src))
        print(evalh.make_eval_db(src, dst, seed=42))
        with closing(db.connect(dst)) as con:
            users = evalh.load_users(con, "validation")
            result = evalh.evaluate(ml.fit(con), users, tune=False)
            print(evalh.report(result))
            (here / "rrf_reproduced.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
