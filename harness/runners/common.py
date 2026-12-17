"""Shared bits for the runners: the run context and the task description."""
from dataclasses import dataclass
from typing import Any, Optional

from harness.agent import Budget
from harness.llm import LLM
from harness.log import EventLog
from harness.tools import Workspace

TASK = """You are working on a small Python spreadsheet engine in the current workspace
(coords.py, parser.py, evaluator.py, graph.py, sheet.py). Its test suite in tests/ is
correct but many tests fail because of bugs in the code. Make all tests pass by fixing
the code. Never edit tests/. Prefer small, targeted edits with edit_file."""


@dataclass
class RunContext:
    workdir: str          # the run's private copy of testbed/broken
    rundir: str           # where events.jsonl / board.json / summary.json go
    llm: LLM
    log: EventLog
    budget: Budget
    workspace: Workspace
    agents: int = 3
    max_turns: int = 30   # per agent (single), per worker (hierarchy), per episode (edge)
    task: str = "spreadsheet"            # spreadsheet | mini_wandr
    submission: Optional[Any] = None      # mini_wandr: the shared harness.wandr.Submission
    episode_turns: Optional[int] = None   # mini_wandr edge: turns per episode (default min(max_turns, 15))
