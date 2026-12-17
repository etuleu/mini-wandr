"""CLI: run one configuration on a fresh copy of the broken testbed.

    python -m harness.run --mode edge --agents 3 --model openai/gpt-4.1-mini
"""
import argparse
import json
import shutil
import time
from datetime import datetime
from pathlib import Path

from harness.agent import Budget
from harness.llm import DEFAULT_BASE_URL, DEFAULT_KEY_ENV, DEFAULT_MODEL, LLM
from harness.log import EventLog
from harness.runners import edge, hierarchy, single
from harness.runners.common import RunContext
from harness.tools import Workspace, run_pytest
from harness import wandr
from harness.runners import wandr_modes

ROOT = Path(__file__).resolve().parent.parent
RUNNERS = {"single": single.run, "hierarchy": hierarchy.run, "edge": edge.run}
TASKS = ("spreadsheet", "mini_wandr")


def run_once(mode, model=DEFAULT_MODEL, agents=3, max_turns=30, max_tokens=500_000,
             max_seconds=600, base_url=DEFAULT_BASE_URL, api_key_env=DEFAULT_KEY_ENV,
             testbed=ROOT / "testbed", runs_dir=ROOT / "runs", tag="", task="spreadsheet",
             episode_turns=None, llm_timeout=120):
    if task == "mini_wandr":
        return run_once_wandr(mode, model=model, agents=agents, max_turns=max_turns, max_tokens=max_tokens,
                              max_seconds=max_seconds, base_url=base_url, api_key_env=api_key_env,
                              runs_dir=runs_dir, tag=tag, episode_turns=episode_turns, llm_timeout=llm_timeout)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    rundir = Path(runs_dir) / f"{stamp}-{mode}{'-' + tag if tag else ''}"
    workdir = rundir / "workspace"
    shutil.copytree(Path(testbed) / "broken", workdir,
                    ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))

    log = EventLog(rundir / "events.jsonl")
    llm = LLM(model=model, base_url=base_url, api_key_env=api_key_env, log=log, timeout=llm_timeout)
    t0 = time.time()
    budget = Budget(llm.usage, max_tokens, max_seconds, t0)
    ctx = RunContext(workdir=str(workdir), rundir=str(rundir), llm=llm, log=log, budget=budget,
                     workspace=Workspace(workdir, log), agents=agents, max_turns=max_turns)
    initial = run_pytest(workdir)
    log.emit("run_start", mode=mode, model=model, agents=agents, max_turns=max_turns,
             max_tokens=max_tokens, max_seconds=max_seconds, initial_failed=initial["failed"])
    try:
        details = RUNNERS[mode](ctx)
    except Exception as e:
        log.emit("run_error", error=f"{type(e).__name__}: {e}")
        details = {"stop_reason": f"error: {type(e).__name__}: {e}"}
    budget.stop_event.set()
    wall = time.time() - t0

    # Score against pristine tests, in case anything touched tests/.
    shutil.rmtree(workdir / "tests")
    shutil.copytree(Path(testbed) / "reference" / "tests", workdir / "tests",
                    ignore=shutil.ignore_patterns("__pycache__"))
    final = run_pytest(workdir)
    broken, ref = Path(testbed) / "broken", Path(testbed) / "reference"
    mine = sorted(workdir.glob("*.py"))
    new_files = [p.name for p in mine if not (broken / p.name).exists()]
    changed = [p.name for p in mine
               if (broken / p.name).exists() and p.read_text() != (broken / p.name).read_text()]
    fixed_like_ref = [p.name for p in mine
                      if (ref / p.name).exists() and p.read_text() == (ref / p.name).read_text()]
    summary = {
        "mode": mode, "model": model, "agents": agents if mode == "edge" else 1,
        "rundir": str(rundir),
        "tests_total": final["passed"] + final["failed"], "tests_passed": final["passed"],
        "initial_passed": initial["passed"], "still_failing": sorted(t.split("::")[-1] for t in final["failures"]),
        "wall_seconds": round(wall, 1), **llm.usage.as_dict(),
        "tool_calls": log.counts.get("tool_call", 0), "file_edits": log.counts.get("file_edit", 0),
        "test_runs": log.counts.get("test_run", 0),
        "files_changed": changed, "files_created": new_files, "files_identical_to_reference": fixed_like_ref,
        **details,
    }
    log.emit("run_end", **{k: v for k, v in summary.items() if k != "still_failing"})
    (rundir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def run_once_wandr(mode, model=DEFAULT_MODEL, agents=3, max_turns=150, max_tokens=3_000_000,
                   max_seconds=900, base_url=DEFAULT_BASE_URL, api_key_env=DEFAULT_KEY_ENV,
                   testbed=wandr.TESTBED, runs_dir=ROOT / "runs", tag="", episode_turns=None, llm=None,
                   llm_timeout=120):
    """mini-WANDR: fresh read-only copy of corpus/ + task.md, run a mode, grade submission.json."""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    rundir = Path(runs_dir) / f"{stamp}-wandr-{mode}{'-' + tag if tag else ''}"
    workdir = rundir / "workspace"
    wandr.prepare_workspace(workdir, testbed)
    log = EventLog(rundir / "events.jsonl")
    llm = llm or LLM(model=model, base_url=base_url, api_key_env=api_key_env, log=log, timeout=llm_timeout)
    t0 = time.time()
    budget = Budget(llm.usage, max_tokens, max_seconds, t0)
    sub = wandr.Submission(workdir, wandr.target_companies(testbed), log)
    ctx = RunContext(workdir=str(workdir), rundir=str(rundir), llm=llm, log=log, budget=budget,
                     workspace=wandr.CorpusWorkspace(workdir, log), agents=agents, max_turns=max_turns,
                     task="mini_wandr", submission=sub, episode_turns=episode_turns)
    log.emit("run_start", task="mini_wandr", mode=mode, model=model, agents=agents, max_turns=max_turns,
             max_tokens=max_tokens, max_seconds=max_seconds, episode_turns=episode_turns, llm_timeout=llm_timeout)
    try:
        details = wandr_modes.RUNNERS[mode](ctx)
    except Exception as e:
        log.emit("run_error", error=f"{type(e).__name__}: {e}")
        details = {"stop_reason": f"error: {type(e).__name__}: {e}"}
    budget.stop_event.set()
    wall = time.time() - t0
    grade = wandr.score(workdir, testbed)
    per_cell = grade.pop("per_cell")
    (rundir / "grade.json").write_text(json.dumps({**grade, "per_cell": per_cell}, indent=2))
    summary = {
        "task": "mini_wandr", "mode": mode, "model": model, "agents": agents if mode in ("edge", "hierarchy") else 1,
        "rundir": str(rundir), "wall_seconds": round(wall, 1), **llm.usage.as_dict(),
        "tool_calls": log.counts.get("tool_call", 0), "submit_rows": log.counts.get("submit_row", 0),
        **grade, **details,
    }
    log.emit("run_end", **summary)
    (rundir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def print_summary(s):
    if s.get("task") == "mini_wandr":
        print(f"[{s['mode']}] WANDR {s['wandr_score']} (max {s['max_possible_score']}, normalized "
              f"{s['normalized_score']}) | correct {s['correct_verified']}/{s['verifiable_cells']} | wrong "
              f"{s['wrong_value']} | miscited {s['right_value_wrong_citation']} | errata {s['errata_caught']}/"
              f"{s['errata_total']} | renames {s['renames_caught']}/{s['renames_total']} | entities "
              f"{s['entities_submitted']}/20 | {s['wall_seconds']}s | {s['total_tokens']:,} tokens | "
              f"{s['llm_calls']} calls | USD {s['cost_usd']} | stop: {s.get('stop_reason')}")
        print(f"  run dir: {s['rundir']}")
        return
    print(f"[{s['mode']}] {s['tests_passed']}/{s['tests_total']} tests pass "
          f"(was {s['initial_passed']}) | {s['wall_seconds']}s | {s['total_tokens']:,} tokens | "
          f"{s['llm_calls']} LLM calls | USD {s['cost_usd']} | stop: {s.get('stop_reason')}")
    if s.get("board"):
        b = s["board"]
        print(f"  board: {b['items_seeded']} seeded, {b['items_by_agents']} posted by agents, "
              f"{b['items_resolved']} resolved, {b['items_obsolete']} obsolete, {b['observations']} observations")
    if s.get("delegations") is not None:
        print(f"  delegations: {s['delegations']}")
    print(f"  run dir: {s['rundir']}")


def add_common_args(p):
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--agents", type=int, default=3, help="edge agents running concurrently")
    p.add_argument("--max-turns", type=int, default=30,
                   help="turns per agent (single), per worker (hierarchy), per episode (edge)")
    p.add_argument("--max-tokens", type=int, default=500_000, help="total token budget for the run")
    p.add_argument("--max-seconds", type=int, default=600, help="wall-clock budget for the run")
    p.add_argument("--base-url", default=DEFAULT_BASE_URL)
    p.add_argument("--api-key-env", default=DEFAULT_KEY_ENV, help="env var holding the API key")
    p.add_argument("--task", choices=TASKS, default="spreadsheet")
    p.add_argument("--episode-turns", type=int, default=None,
                   help="mini_wandr edge: turns per episode (default min(max_turns, 15))")
    p.add_argument("--llm-timeout", type=int, default=120, help="seconds per HTTP request to the model")
    return p


def kwargs_from(a):
    return dict(model=a.model, agents=a.agents, max_turns=a.max_turns, max_tokens=a.max_tokens,
                max_seconds=a.max_seconds, base_url=a.base_url, api_key_env=a.api_key_env,
                task=a.task, episode_turns=a.episode_turns, llm_timeout=a.llm_timeout)


def main():
    p = add_common_args(argparse.ArgumentParser(description=__doc__))
    p.add_argument("--mode", choices=list(RUNNERS), required=True)
    a = p.parse_args()
    print_summary(run_once(a.mode, **kwargs_from(a)))


if __name__ == "__main__":
    main()
