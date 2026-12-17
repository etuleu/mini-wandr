# edge-harness

A small harness for testing how multiple LLM agents organize themselves, built to test
one idea: **knowledge is at the edges.** The agent that just read the file or ran the
test knows the truth. A planner that only sees summaries doesn't.

Three configurations race on the same broken codebase:

| mode | who decides what to do | how knowledge moves |
|------|------------------------|---------------------|
| single | one agent | its own context |
| hierarchy | an LLM manager that sees only test output, delegating to fresh workers | worker summaries go up to the manager |
| edge | nobody: a non-LLM scheduler plus N peer agents on a shared board | raw observations on a stigmergic board |

## Layout

~~~
testbed/
  reference/            mini spreadsheet engine, 35 tests, all pass
  broken/               same code with 12 interacting bugs, 20 tests fail
  BUGS.md               answer key (never copied into runs)
harness/
  llm.py                OpenAI-compatible chat client (stdlib only): tools, retries, usage
  tools.py              sandboxed workspace tools + pytest runner (tests/ is read-only)
  agent.py              the one tool loop every agent uses, plus the shared Budget
  log.py                append-only events.jsonl
  board.py              items, TTL leases, raw observations, file locks, signal strength
  runners/single.py     baseline
  runners/hierarchy.py  manager + delegate(task, files_hint) -> fresh worker -> summary
  runners/edge.py       scheduler seeds board from pytest; N threaded agents loop on it
  run.py                run one mode on a fresh copy -> runs/<timestamp>-<mode>/
  compare.py            run all modes on one model, print a table
  analyze.py            look inside a run's event log
tests/test_harness.py   offline checks for the testbed, board and sandbox
~~~

## How the edge mode works

1. **Seed**: plain code runs pytest. Each failing test becomes an open item. No planner.
2. **Agents** (threads) run short episodes with a *fresh context each time*, so anything
   worth keeping has to go on the board. Each episode: read the board, claim an item
   (a lease with a TTL), read code and run targeted tests, post raw observations and new
   root-cause items, edit (a file lock is taken for you automatically), resolve or release.
3. **Scheduler** (the thermostat): after any edit it re-runs the suite and syncs the
   board. Items whose tests pass get resolved, newly failing tests get posted as
   regressions, and expired leases go back to open.
4. **Stop** when all tests pass, the token or time budget runs out, or the board goes quiet.

Signal strength is the item's priority plus 0.5 for each observation attached, so
problems with more evidence get louder. Root-cause items start stronger than seeded ones.

## Run it

~~~bash
cd /workspace/edge-harness
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt   # just pytest
.venv/bin/python -m pytest -q tests                                  # offline checks

# OpenRouter (default): needs a valid sk-or-... key in OPENROUTER_API_KEY
.venv/bin/python -m harness.run --mode edge --agents 3 --model openai/gpt-4.1-mini

# Any OpenAI-compatible provider, e.g. DeepInfra:
DI="--base-url https://api.deepinfra.com/v1/openai --api-key-env DEEPINFRA_API_KEY"
.venv/bin/python -m harness.run --mode single    --model Qwen/Qwen3-Coder-480B-A35B-Instruct-Turbo $DI
.venv/bin/python -m harness.run --mode hierarchy --model Qwen/Qwen3-Coder-480B-A35B-Instruct-Turbo $DI
.venv/bin/python -m harness.run --mode edge      --model Qwen/Qwen3-Coder-480B-A35B-Instruct-Turbo $DI --agents 3

# All three side by side with the same budgets
.venv/bin/python -m harness.compare --parallel --model Qwen/Qwen3-Coder-480B-A35B-Instruct-Turbo $DI \
    --max-turns 60 --max-tokens 600000 --max-seconds 300 --agents 3 [--repeats 3]

.venv/bin/python -m harness.analyze runs/<run-dir>
~~~

Shared budgets: --max-tokens and --max-seconds apply to the whole run (all agents
together), so compare modes on those. --max-turns is per agent (single), per worker
(hierarchy; the manager gets half), and edge episodes are fixed at 12 turns
(see runners/edge.py: episode_turns, lease_ttl, lock_ttl, quiet_seconds).

Each run directory has workspace/ (the agents' copy), events.jsonl, summary.json and, for
edge, board.json. Final scoring runs the pristine reference tests/ only.

## Knobs worth trying

- hierarchy.run(manager_reads_code=True): let the center see the code too
- edge: more agents, shorter leases, no fresh context per episode, stronger prompting to post root causes
- a scaling rule in the scheduler (add an agent when unclaimed items > X)
- evaporation: decay old observations so stale hypotheses fade

## Task 2: mini-WANDR (wide-and-deep research)

`testbed/mini_wandr/` is a local, deterministic stand-in for Perplexity's WANDR benchmark:
95 messy documents (~549 KB) about 20 fictional hardware companies, 6 cited attributes each
(120 cells), with errata that supersede earlier figures (6 cells), renamed companies whose
facts only appear under the old name (10 cells), genuinely undisclosed values (8 cells) and
look-alike decoy companies.

    .venv/bin/python testbed/mini_wandr/generate_corpus.py         # (re)build corpus/, task.md, ground_truth.json
    .venv/bin/python testbed/mini_wandr/grader.py runs/<run>/workspace
    .venv/bin/python -m harness.compare --task mini_wandr --parallel \
      --model deepseek-ai/DeepSeek-V4.1-Flash-1214 --base-url https://api.deepinfra.com/v1/openai \
      --api-key-env DEEPINFRA_API_KEY --max-turns 150 --max-tokens 3000000 --max-seconds 900 \
      --agents 3 --episode-turns 15 --llm-timeout 300

Agents only get `corpus/` + `task.md` (never `ground_truth.json`), read-only tools
(`list_files`, `read_file` with offset/limit, `grep`) and `submit_row` / `check_progress`.
Score = 0.5 + (correct - incorrect) / 240; "unverified" scores 0. `--task` defaults to
`spreadsheet`, so every earlier command is unchanged.
