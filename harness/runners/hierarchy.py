"""Classic top-down: a manager plans from test failures and delegates.

The manager only sees test output (run_tests) and worker reports. It cannot read
code: knowledge reaches it only through workers' summaries. Each worker gets a
fresh context, does one subtask, and returns a summary string.
Pass manager_reads_code=True to let the manager read files too.
"""
from harness.agent import run_agent
from harness.runners.common import TASK
from harness.tools import ToolBox, _schema

MANAGER_SYSTEM = """You are an engineering manager coordinating worker engineers.
You cannot edit code yourself. Look at failing tests, form a plan, and delegate focused
subtasks with delegate(task, files_hint). Each worker starts with no context besides what
you write, so be specific. Workers report back a summary. Re-run tests to check progress,
then re-plan and delegate again until all tests pass. Then reply with a final summary."""

WORKER_SYSTEM = """You are a worker engineer. Do exactly the subtask you are given using the
tools: read the relevant code, fix it with small edits, and run the relevant tests.
Never edit tests/. Finish by replying with a concise report of what you found and changed."""


def run(ctx, manager_turns=None, manager_reads_code=False):
    counter = {"n": 0}

    def delegate(task, files_hint="", agent=None):
        counter["n"] += 1
        name = f"worker-{counter['n']}"
        ctx.log.emit("delegate", agent=agent, worker=name, task=task, files_hint=files_hint)
        tools = ToolBox().add_workspace(ctx.workspace)
        user = f"{TASK}\n\nYOUR SUBTASK from the manager:\n{task}\n\nFiles to start with: {files_hint or '(none given)'}"
        text, turns, why = run_agent(ctx.llm, name, WORKER_SYSTEM, user, tools, ctx.log, ctx.budget,
                                     max_turns=ctx.max_turns)
        report = text or f"(worker stopped: {why} after {turns} turns, no report)"
        ctx.log.emit("worker_report", agent=name, manager=agent, report=report[:3000])
        return report

    tools = ToolBox().add_workspace(ctx.workspace, ["run_tests"] + (["read_file", "list_files"] if manager_reads_code else []))
    tools.add(_schema("delegate", "Hand a focused subtask to a fresh worker engineer. Blocks until the "
                      "worker reports back.", {"task": {"type": "string"},
                                               "files_hint": {"type": "string"}}, ["task"]), delegate)
    user = TASK + "\nYou manage the work: start by running the tests, then delegate."
    text, turns, why = run_agent(ctx.llm, "manager", MANAGER_SYSTEM, user, tools, ctx.log, ctx.budget,
                                 max_turns=manager_turns or max(10, ctx.max_turns // 2))
    return {"stop_reason": why, "manager_turns": turns, "delegations": counter["n"]}
