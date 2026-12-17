"""Baseline: one agent, all tools, plain loop."""
from harness.agent import run_agent
from harness.runners.common import TASK
from harness.tools import ToolBox

SYSTEM = "You are a careful senior Python engineer. Use the tools to inspect, test and fix code."


def run(ctx):
    tools = ToolBox().add_workspace(ctx.workspace)
    user = TASK + "\nStart by running the tests. When all tests pass (or you are stuck), reply with a short summary."
    text, turns, why = run_agent(ctx.llm, "solo", SYSTEM, user, tools, ctx.log, ctx.budget,
                                 max_turns=ctx.max_turns)
    return {"stop_reason": why, "turns": turns}
