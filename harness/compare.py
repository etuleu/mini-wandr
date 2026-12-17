"""Run single, hierarchy and edge on the same model and budgets; print a table.

    python -m harness.compare --model openai/gpt-4.1-mini --repeats 1
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

from harness.run import ROOT, add_common_args, kwargs_from, run_once

COLS = [("mode", "mode"), ("tests", None), ("wall s", "wall_seconds"), ("tokens", "total_tokens"),
        ("LLM calls", "llm_calls"), ("cost USD", "cost_usd"), ("edits", "file_edits"),
        ("board posted/resolved", None), ("stop", "stop_reason")]


def row(s):
    out = []
    for name, key in COLS:
        if name == "tests":
            out.append(f"{s['tests_passed']}/{s['tests_total']}")
        elif name.startswith("board"):
            b = s.get("board")
            out.append(f"{b['items_seeded']}+{b['items_by_agents']} / {b['items_resolved']}" if b else "-")
        else:
            v = s.get(key)
            out.append(f"{v:,}" if isinstance(v, int) else str(v))
    return out


WCOLS = [("mode", "mode"), ("WANDR", "wandr_score"), ("norm", "normalized_score"), ("correct", "correct_verified"),
         ("wrong", "wrong_value"), ("miscited", "right_value_wrong_citation"), ("halluc", "hallucinated_unverified"),
         ("errata", None), ("renames", None), ("entities", "entities_submitted"), ("wall s", "wall_seconds"),
         ("tokens", "total_tokens"), ("calls", "llm_calls"), ("cost USD", "cost_usd"), ("stop", "stop_reason")]


def wrow(s):
    out = []
    for name, key in WCOLS:
        if name == "errata":
            out.append(f"{s['errata_caught']}/{s['errata_total']}")
        elif name == "renames":
            out.append(f"{s['renames_caught']}/{s['renames_total']}")
        else:
            v = s.get(key)
            out.append(f"{v:,}" if isinstance(v, int) and not isinstance(v, bool) else str(v))
    return out


def table(summaries):
    if summaries and summaries[0].get("task") == "mini_wandr":
        cols, rows = WCOLS, [[c for c, _ in WCOLS]] + [wrow(s) for s in summaries]
    else:
        cols, rows = COLS, [[c for c, _ in COLS]] + [row(s) for s in summaries]
    widths = [max(len(r[i]) for r in rows) for i in range(len(cols))]
    return "\n".join("  ".join(c.ljust(w) for c, w in zip(r, widths)) for r in rows)


def main():
    p = add_common_args(argparse.ArgumentParser(description=__doc__))
    p.add_argument("--modes", default="single,hierarchy,edge")
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--parallel", action="store_true", help="run the modes at the same time")
    a = p.parse_args()
    jobs = [(m, r) for r in range(a.repeats) for m in a.modes.split(",")]
    run = lambda job: run_once(job[0], tag=f"r{job[1]}" if a.repeats > 1 else "", **kwargs_from(a))
    if a.parallel:
        with ThreadPoolExecutor(len(jobs)) as ex:
            summaries = list(ex.map(run, jobs))
    else:
        summaries = [run(j) for j in jobs]
    print(f"\nmodel: {a.model}\n" + table(summaries))
    prefix = "compare-wandr" if a.task == "mini_wandr" else "compare"
    out = ROOT / "runs" / f"{prefix}-{datetime.now():%Y%m%d-%H%M%S}.json"
    out.write_text(json.dumps(summaries, indent=2))
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
