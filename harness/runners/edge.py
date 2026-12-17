"""Edge-driven swarm: no LLM orchestrator, only a board and a dumb scheduler.

Scheduler (plain code, the "thermostat"):
  1. run pytest once; every failing test becomes an open item on the board
  2. start N edge agents in threads
  3. whenever someone edits a file, re-run pytest and sync the board: items whose
     tests now pass are resolved, newly failing tests (regressions) are posted
  4. stop when all tests pass, the budget runs out, or the board goes quiet

Edge agent (LLM), repeated in short episodes with a FRESH context each time, so
anything worth keeping must be written to the board, not remembered:
  read board -> claim an item (lease) -> read code / run targeted tests ->
  post raw observations and newly discovered root-cause items -> edit (file lock
  taken automatically) -> re-run tests -> resolve / release.

Communication (v2, borrowed from Perplexity's Hydra):
  - peers can send_message each other directly
  - team events (edits + test outcome, observations, posted/resolved items) and
    peer messages are piggybacked onto each agent's next tool result
  - each peer's turns are written live to workspace/.peer_transcripts/<peer>.jsonl
  - tool results carry "[episode turn k/12]"
  - the scheduler sets stop_event the moment a check shows all tests pass (after
    an edit, or after any agent's own run_tests), so other agents stop at once
"""
import json
import threading
import time
from pathlib import Path

from harness.agent import run_agent
from harness.board import Board
from harness.inbox import Inboxes
from harness.runners.common import TASK
from harness.tools import TRANSCRIPTS, ToolBox, _schema, run_pytest

S = {"type": "string"}

EDGE_SYSTEM = """You are one of several peer engineers fixing a codebase together. There is no
manager. You coordinate through a shared board of work items and raw observations, and
through direct messages. The board is the team's memory: your own memory is wiped after this episode.

Each episode:
1. Read the board (shown below; call view_board to refresh). Pick the most promising open item
   nobody holds - prefer root-cause items and items whose files you can see evidence for.
2. claim(item_id). You can hold at most ONE active claim at a time: finish, release or
   resolve the item you hold before claiming another (re-claiming the same item renews it).
   Then investigate: read the actual code, run the specific failing tests.
3. Post RAW observations as you learn things: concrete file:line, the failing assertion, what
   the code actually does. Not summaries. Others read these.
4. If the real cause is somewhere else than the item suggests, or one bug explains several
   failing tests, post_item a root_cause item naming the file and line, and link evidence.
5. Fix with small edit_file calls (file locks are taken for you; if a file is locked, work on
   something else). Re-run the tests you touched.
6. resolve(item_id) when its tests pass, mark_obsolete if another fix made it moot, or
   release(item_id) with a note if you're stuck. Then stop (reply with one line) to end
   the episode; you'll get a fresh one with the updated board.

Staying in sync with peers:
- After each tool call you may see a <peer-updates> block: direct <peer-message>s and
  <board-update> notices (who edited which file, the test count now, which items were
  resolved, new observations). Read them and adapt: don't redo work a peer already did or
  is doing, and drop an item whose tests a peer just fixed.
- send_message(receivers, text) messages specific peers (e.g. ["edge-2"]) or ["all"]. Keep it
  short and pass file paths instead of pasting code, e.g. "I'm fixing graph.py recalc_order,
  see .peer_transcripts/edge-1.jsonl".
- Every peer's turns are written live to .peer_transcripts/<peer_id>.jsonl. To verify what a
  peer actually saw or did, read or grep that file.
- Each tool result ends with [episode turn k/N]. Near the end, post your findings to the
  board (or message a peer) before the episode ends.
Never edit tests/."""


def _clip(s, n):
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[:n] + "..."


def run(ctx, episode_turns=12, lease_ttl=180, lock_ttl=90, quiet_seconds=60, poll=2.0):
    board = Board(f"{ctx.rundir}/board.json", ctx.log)
    dirty = threading.Event()
    stop = ctx.budget.stop_event
    peers = [f"edge-{i + 1}" for i in range(ctx.agents)]
    inbox = Inboxes(peers, ctx.log)
    tdir = Path(ctx.workdir) / TRANSCRIPTS
    tdir.mkdir(exist_ok=True)
    tlock = threading.Lock()
    edited = []          # (agent, path) writes not yet reflected in a scheduler sync

    # file locks: the workspace asks the board before every write
    def before_write(path, agent):
        ok, holder = board.acquire_lock(path, agent, ttl=lock_ttl)
        return None if ok else f"{path} is locked by {holder}; work on something else for now"

    def after_write(path, agent):
        with tlock:
            edited.append((agent, path))
        dirty.set()

    ctx.workspace.before_write = before_write
    ctx.workspace.after_write = after_write

    # ---- seed: failing tests -> items, no planner ----------------------------------
    res = run_pytest(ctx.workdir)
    suite_total = res["passed"] + res["failed"]
    ctx.log.emit("test_run", agent="scheduler", selector="", passed=res["passed"], failed=res["failed"])
    test_items = {}
    for test_id, msg in res["failures"].items():
        it = board.post_item(f"{test_id.split('::')[-1]} fails: {msg[:160]}", "failing_test",
                             "scheduler", priority=1.0, tests=[test_id])
        test_items[test_id] = it.id

    def all_pass(r):
        if r["failed"] == 0 and r["passed"] > 0 and not stop.is_set():
            stop.set()
            ctx.log.emit("all_tests_pass", passed=r["passed"])

    def sync():
        """Re-run the suite and reconcile board items with reality."""
        before = {i: it.status for i, it in board.items.items()}
        with tlock:
            writes, edited[:] = list(edited), []
        r = run_pytest(ctx.workdir)
        ctx.log.emit("test_run", agent="scheduler", selector="", passed=r["passed"], failed=r["failed"])
        failing = set(r["failures"])
        for test_id, item_id in list(test_items.items()):
            it = board.items[item_id]
            if test_id not in failing and it.status in ("open", "claimed"):
                board.resolve(item_id, "scheduler", note="test now passes")
            elif test_id in failing and it.status == "resolved":
                board.reopen(item_id, "scheduler", note="test fails again (regression)")
        for test_id in failing - set(test_items):
            it = board.post_item(f"REGRESSION {test_id.split('::')[-1]} fails: {r['failures'][test_id][:160]}",
                                 "failing_test", "scheduler", priority=2.0, tests=[test_id])
            test_items[test_id] = it.id
        # one compact notice per editor: who changed what, and what it did to the tests
        by_agent = {}
        for agent, path in writes:
            by_agent.setdefault(agent, [])
            if path not in by_agent[agent]:
                by_agent[agent].append(path)
        closed = [i for i, it in board.items.items() if it.status in ("resolved", "obsolete")
                  and before.get(i) in ("open", "claimed")]
        reopened = [i for i, it in board.items.items() if it.status == "open" and before.get(i) == "resolved"]
        total = r["passed"] + r["failed"]
        for agent, paths in by_agent.items():
            note = f"{agent} edited {', '.join(paths)}; tests now {r['passed']}/{total}"
            if closed:
                note += f" (resolved {', '.join(closed)})"
            if reopened:
                note += f" (reopened {', '.join(reopened)})"
            inbox.notify(agent, note)
        all_pass(r)
        return r

    # ---- board tools for agents ----------------------------------------------------------
    def tool_view_board(agent=None):
        return board.render()

    def tool_claim(item_id, agent=None):
        return board.claim(item_id, agent, ttl=lease_ttl)[1]

    def tool_observe(text, item_id=None, file=None, line=None, kind="evidence", agent=None):
        ob = board.observe(agent, text, kind=kind, item_id=item_id, file=file, line=line)
        where = f" {file}:{line}" if file else ""
        on = f" on {item_id}" if item_id else ""
        inbox.notify(agent, f"{agent} posted observation{on}{where}: {_clip(text, 140)}")
        return f"posted observation #{ob.id}"

    def tool_post_item(title, files="", tests="", kind="root_cause", agent=None):
        it = board.post_item(title, kind, agent, priority=2.0 if kind == "root_cause" else 1.5,
                             files=[f.strip() for f in files.split(",") if f.strip()],
                             tests=[t.strip() for t in tests.split(",") if t.strip()])
        inbox.notify(agent, f"{agent} posted {it.id} ({kind}): {_clip(title, 120)}")
        return f"posted {it.id}"

    def tool_resolve(item_id, note="", agent=None):
        ok, msg = board.resolve(item_id, agent, note)
        if ok:
            inbox.notify(agent, f"{agent} resolved {item_id}" + (f": {_clip(note, 100)}" if note else ""))
        return msg

    def tool_obsolete(item_id, note="", agent=None):
        ok, msg = board.resolve(item_id, agent, note, status="obsolete")
        if ok:
            inbox.notify(agent, f"{agent} marked {item_id} obsolete")
        return msg

    def tool_release(item_id, note="", agent=None):
        return board.release(item_id, agent, note)[1]

    def tool_send(receivers, text, agent=None):
        return inbox.send(agent, receivers, text)

    def toolbox():
        tb = ToolBox().add_workspace(ctx.workspace)
        tb.add(_schema("view_board", "Show the board: active items and recent raw observations.", {}), tool_view_board)
        tb.add(_schema("claim", "Lease an open item so others leave it alone (renews if you hold it). You may hold at most one active claim at a time.",
                       {"item_id": S}, ["item_id"]), tool_claim)
        tb.add(_schema("post_observation", "Append raw evidence to the board (concrete, with file/line).",
                       {"text": S, "item_id": S, "file": S, "line": {"type": "integer"},
                        "kind": {"type": "string", "enum": ["evidence", "hypothesis", "test_result", "fix"]}},
                       ["text"]), tool_observe)
        tb.add(_schema("post_item", "Post a new work item, e.g. a root cause you found that explains failures.",
                       {"title": S, "files": {"type": "string", "description": "comma-separated"},
                        "tests": {"type": "string", "description": "comma-separated test ids"},
                        "kind": {"type": "string", "enum": ["root_cause", "subproblem"]}}, ["title"]), tool_post_item)
        tb.add(_schema("resolve", "Mark an item resolved (its tests pass).", {"item_id": S, "note": S}, ["item_id"]), tool_resolve)
        tb.add(_schema("mark_obsolete", "Close an item made moot by another fix.", {"item_id": S, "note": S}, ["item_id"]), tool_obsolete)
        tb.add(_schema("release", "Give an item back (e.g. stuck), with a note for the next agent.",
                       {"item_id": S, "note": S}, ["item_id"]), tool_release)
        tb.add(_schema("send_message", "Send a short direct message to peer agents. Delivered with their next tool result.",
                       {"receivers": {"type": "array", "items": S,
                                      "description": "peer ids like 'edge-2', or ['all']"},
                        "text": S}, ["receivers", "text"]), tool_send)
        return tb

    # ---- live transcripts ------------------------------------------------------------------
    def transcript_writer(name):
        path = tdir / f"{name}.jsonl"
        ep = {"n": 0}

        def write(step):
            rec = {"episode": ep["n"], "turn": step["turn"], "text": _clip(step["text"], 600),
                   "tool_calls": [{"tool": c["tool"], "args": {k: _clip(v, 300) if isinstance(v, str) else v
                                                              for k, v in (c["args"] or {}).items()},
                                   "result": c["result"][:1500]} for c in step["tool_calls"]]}
            with tlock:
                with open(path, "a") as fh:
                    fh.write(json.dumps(rec, default=str) + "\n")
        return ep, write

    # ---- edge agent loop ---------------------------------------------------------------------
    episodes = {"n": 0}

    def edge_agent(name):
        tb = toolbox()
        ep, write = transcript_writer(name)

        def after_tool(result, turn, max_turns):
            # an agent's own FULL-suite run showing 0 failures ends the swarm right away
            # (a targeted selector like "-k cycle" can pass while other tests still fail)
            if result.split("\n", 1)[0] == f"{suite_total} passed, 0 failed":
                all_pass({"failed": 0, "passed": suite_total})
            return result + inbox.drain(name) + f"\n[episode turn {turn}/{max_turns}]"

        while not stop.is_set() and not ctx.budget.exhausted():
            open_items = [i for i in board.active() if i.status == "open"]
            if not open_items:
                if stop.wait(poll):   # idle until a new signal appears (or the run ends)
                    break
                continue
            episodes["n"] += 1
            ep["n"] += 1
            user = f"{TASK}\n\nYou are {name}. Peers: {', '.join(p for p in peers if p != name)}.\n\n{board.render()}"
            try:
                run_agent(ctx.llm, name, EDGE_SYSTEM, user, tb, ctx.log, ctx.budget, max_turns=episode_turns,
                          stop_event=stop, after_tool=after_tool, on_step=write)
            except Exception as e:      # one agent's crash must not stop the swarm
                ctx.log.emit("agent_error", agent=name, error=str(e)[:500])
                time.sleep(poll)
            finally:
                board.release_locks(name)
                for it in board.active():   # leave nothing claimed between episodes
                    if it.lease_agent == name:
                        board.release(it.id, name, note="episode ended")

    threads = [threading.Thread(target=edge_agent, args=(name,), daemon=True) for name in peers]
    for t in threads:
        t.start()

    def _verified_pass():
        r = run_pytest(ctx.workdir)
        ctx.log.emit("test_run", agent="scheduler", selector="", passed=r["passed"], failed=r["failed"])
        return r["failed"] == 0 and r["passed"] > 0

    # ---- scheduler: the thermostat -------------------------------------------------------------
    reason, last_change, last = None, time.time(), res
    while reason is None:
        stop.wait(poll)
        board.expire()
        if dirty.is_set():
            dirty.clear()
            last = sync()
            last_change = time.time()
        if stop.is_set() and not dirty.is_set():
            # all tests passed (seen by the scheduler's sync or by an agent's own full run)
            reason = "all tests pass" if last["failed"] == 0 or _verified_pass() else (ctx.budget.exhausted() or "stopped")
        elif last["failed"] == 0 and last["passed"] > 0:
            reason = "all tests pass"
        elif ctx.budget.exhausted():
            reason = ctx.budget.exhausted()
        elif not board.active() and time.time() - last_change > quiet_seconds:
            reason = "board quiet"
        elif all(not t.is_alive() for t in threads):
            reason = "agents exited"
    stop.set()
    for t in threads:
        t.join(timeout=180)
    ctx.log.emit("scheduler_stop", reason=reason)
    return {"stop_reason": reason, "episodes": episodes["n"], "board": board.stats(),
            "comm": {"peer_messages": ctx.log.counts.get("peer_message", 0),
                     "inbox_deliveries": inbox.delivered["deliveries"],
                     "messages_delivered": inbox.delivered["messages"],
                     "updates_delivered": inbox.delivered["updates"]}}
