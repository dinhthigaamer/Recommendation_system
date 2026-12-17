"""Reproduce the three quick runs and the label ablation for the report."""
from pathlib import Path
import json
from .evaluate import run_benchmark, _format_markdown_report


def main():
    module = Path(__file__).resolve().parent
    target = module / "results"
    target.mkdir(exist_ok=True)
    for seed in (42, 43, 44):
        print(f"Quick seed {seed}", flush=True)
        data = run_benchmark(module.parent, seed=seed, collect_study=True)
        (target / f"quick_{seed}.json").write_text(
            json.dumps(data,ensure_ascii=False,indent=2),encoding="utf-8")
        d = data.pop("study")
        print(seed, d["popularity"], d["by_model"], d.get("without_label_mapping"),flush=True)
        if seed == 42:
            (module / "benchmark_results.json").write_text(
                json.dumps(data,ensure_ascii=False,indent=2),encoding="utf-8")
            (module / "benchmark_results.md").write_text(_format_markdown_report(data),encoding="utf-8")


if __name__ == "__main__":
    main()
