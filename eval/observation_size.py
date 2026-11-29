"""Size of the evaluate_rules observation: every rule result as JSON vs the grouped output the model sees.

    python -m eval.observation_size
    python -m eval.observation_size --out docs/eval_observation_size.md

Offline and deterministic: each pack's scenarios are seeded into an in-memory Twin, the rules are evaluated, and
the two encodings are measured in characters. Median and maximum over the scenarios of each pack.
"""
import argparse
import json
import statistics
import sys
from datetime import date
from pathlib import Path

from config import PROJECT_ROOT
from eval.run_eval import USER, seeded_store
from src.pack import load_all_packs, load_scenarios
from src.tools.common import ToolContext
from src.tools.evaluate_rules import current_results, summarize


def measure() -> list[dict]:
    packs = load_all_packs()
    rows = []
    for pid in sorted(packs):
        full, grouped, rules = [], [], 0
        for scenario in load_scenarios(packs[pid]):
            with seeded_store(packs[pid], scenario) as store:
                ctx = ToolContext(store=store, packs=packs, user_id=USER,
                                  today=date.fromisoformat(scenario["today"]), procedure_id=pid)
                results = current_results(ctx)
                rules = len(results)
                full.append(len(json.dumps([r.model_dump(mode="json") for r in results])))
                grouped.append(len(summarize(pid, None, results).model_dump_json()))
        rows.append({"pack": pid, "scenarios": len(full), "rules": rules,
                     "full_median": round(statistics.median(full)), "full_max": max(full),
                     "grouped_median": round(statistics.median(grouped)), "grouped_max": max(grouped),
                     "ratio": round(statistics.median(full) / statistics.median(grouped), 1)})
    return rows


def report(rows: list[dict]) -> str:
    lines = ["# Observation size of evaluate_rules", "", f"Date: {date.today().isoformat()}. Characters of JSON.", "",
             "| pack | scenarios | rules | all results, median | all results, max | grouped, median | grouped, max | ratio (median) |",
             "|---|---|---|---|---|---|---|---|"]
    lines += [f"| {r['pack']} | {r['scenarios']} | {r['rules']} | {r['full_median']} | {r['full_max']} | "
              f"{r['grouped_median']} | {r['grouped_max']} | {r['ratio']}x |" for r in rows]
    return "\n".join(lines + [""])


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="python -m eval.observation_size")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    text = report(measure())
    print(text)
    if args.out:
        (args.out if args.out.is_absolute() else PROJECT_ROOT / args.out).write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
