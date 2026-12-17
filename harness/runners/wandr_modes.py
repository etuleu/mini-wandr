"""single / hierarchy / edge on the mini-WANDR research task.

All three get the same read-only corpus tools (list_files, read_file, grep) plus
submit_row / check_progress backed by one thread-safe Submission, so the only thing
that differs between modes is how the agents are organised.
"""
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from harness.agent import run_agent
from harness.board import Board
from harness.inbox import Inboxes
from harness.tools import TRANSCRIPTS, ToolBox, _schema
from harness.wandr import add_corpus_tools, task_prompt

S = {"type": "string"}


def _clip(s, n):
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[:n] + "..."


# ---- single ------------------------------------------------------------------------------
SINGLE_SYSTEM = ("You are a meticulous research analyst. Use the tools to find, verify and cite facts in "
                 "the corpus, and record them with submit_row.")


def run_single(ctx):
    tb = add_corpus_tools(ToolBox(), ctx.workspace, ctx.submission)
    user = (task_prompt(ctx.workdir) + "\nWork through all 20 companies. Submit each row as soon as it is "
            "researched (you can update it later). When every company is submitted and checked, reply with a "
            "short summary.")
    text, turns, why = run_agent(ctx.llm, "solo", SINGLE_SYSTEM, user, tb, ctx.log, ctx.budget,
                                 max_turns=ctx.max_turns)
    return {"stop_reason": why, "turns": turns}


# ---- hierarchy -----------------------------------------------------------------------------
MANAGER_SYSTEM = """You are the lead researcher managing a team of worker researchers. You do not read
the corpus yourself: you plan, delegate and check progress. Workers start with a FRESH context
(they only know what you put in their subtask) and submit rows themselves with submit_row.
- delegate(subtasks=[...]) runs up to {par} workers in parallel and returns their reports.
  Give each worker a clear subtask, e.g. a list of companies to research end to end, or a
  cross-cutting check (corrections that supersede earlier figures, renamed companies, etc.).
  Pass along anything earlier workers reported that later workers need.
- check_progress() shows which companies are submitted; list_files shows the corpus layout.
Keep delegating until all 20 companies are submitted and you are satisfied with quality,
then reply with a final summary."""

WORKER_SYSTEM = """You are a worker research analyst. Do exactly the subtask you are given using the
tools: search and read the corpus, verify facts, and save rows with submit_row (one cited
source file per cell; "unverified" when a value is not disclosed). Finish by replying with a
concise report: what you submitted and anything other researchers should know (e.g. where
corrections or former company names live)."""


def run_hierarchy(ctx, parallel=None, worker_turns=None, manager_turns=None):
    par = parallel or ctx.agents
    counter = {"n": 0}
    clock = threading.Lock()
    worker_turns = worker_turns or min(ctx.max_turns, 60)

    def one_worker(task, companies, manager):
        with clock:
            counter["n"] += 1
            name = f"worker-{counter['n']}"
        ctx.log.emit("delegate", agent=manager, worker=name, task=task, companies=companies)
        tb = add_corpus_tools(ToolBox(), ctx.workspace, ctx.submission)
        user = (task_prompt(ctx.workdir) + f"\n\nYOUR SUBTASK from the lead researcher:\n{task}\n\n"
                f"Companies: {companies or '(see subtask)'}")
        try:
            text, turns, why = run_agent(ctx.llm, name, WORKER_SYSTEM, user, tb, ctx.log, ctx.budget,
                                         max_turns=worker_turns)
        except Exception as e:
            text, turns, why = "", 0, f"error: {e}"
        report = text or f"(worker stopped: {why} after {turns} turns, no report)"
        ctx.log.emit("worker_report", agent=name, manager=manager, report=report[:3000])
        return f"== {name} ==\n{report}"

    def delegate(subtasks=None, task=None, companies="", agent=None):
        if task and not subtasks:
            subtasks = [{"task": task, "companies": companies}]
        if isinstance(subtasks, str):
            try:
                subtasks = json.loads(subtasks)
            except json.JSONDecodeError:
                subtasks = [{"task": subtasks}]
        subtasks = [s if isinstance(s, dict) else {"task": str(s)} for s in (subtasks or [])]
        if not subtasks:
            return "error: give at least one subtask"
        with ThreadPoolExecutor(min(par, len(subtasks))) as ex:
            reports = list(ex.map(lambda s: one_worker(s.get("task", ""), s.get("companies", ""), agent), subtasks))
        return "\n\n".join(reports) + "\n\n" + ctx.submission.check_progress()

    tb = add_corpus_tools(ToolBox(), ctx.workspace, None, names=("list_files",))
    tb.add(_schema("check_progress", "Show which target companies are submitted and which are missing.", {}),
           ctx.submission.check_progress)
    tb.add(_schema("delegate", f"Run one or more subtasks on fresh worker researchers (up to {par} in parallel). "
                   "Blocks until all report back.",
                   {"subtasks": {"type": "array", "items": {"type": "object", "properties": {
                       "task": S, "companies": {"type": "string", "description": "comma-separated company names"}},
                       "required": ["task"]}}}, ["subtasks"]), delegate)
    user = task_prompt(ctx.workdir) + "\n\nYou manage the research: plan the split, then delegate."
    text, turns, why = run_agent(ctx.llm, "manager", MANAGER_SYSTEM.format(par=par), user, tb, ctx.log,
                                 ctx.budget, max_turns=manager_turns or max(10, ctx.max_turns // 2))
    return {"stop_reason": why, "manager_turns": turns, "delegations": counter["n"]}


# ---- edge ------------------------------------------------------------------------------------
EDGE_SYSTEM = """You are one of several peer researchers building a cited fact table together. There
is no manager. The board has one item per target company (E01..E20). Your memory is wiped after
each episode: the board, peer messages and submission.json are the team's memory.

Each episode:
1. Read the board below: open items AND the team's observations. Observations often hold
   cross-cutting discoveries (where certain facts live, corrections, former names, unit quirks,
   look-alike decoy companies). Use them before you search.
2. claim(item_id) ONE open company (at most one active claim). Research it in corpus/ with
   grep / list_files / read_file (use offset/limit to read only the lines you need).
3. submit_row(company, fields) with all 6 attributes, each citing the one source_file that
   states the CURRENT value. Use "unverified" if a value is truly not disclosed - never guess.
4. resolve(item_id) once the row is complete (6/6), then reply with one line to end the episode.

Sharing is the point of this team:
- Whenever you learn something that helps OTHER companies (a directory of corrections that
  supersede earlier figures, a company that changed its name, a spreadsheet covering many
  companies, units that need converting, a decoy company with a similar name), post_observation
  it AND send_message(["all"], ...) right away - short, with file paths.
- If you see a fact that fixes another company's row, you may submit_row that company's field
  and tell the peer who did it.
- After each tool call you may see a <peer-updates> block with peer messages and board updates
  (rows submitted, items resolved, observations). Read and use them.
- Peers' turns are written live to .peer_transcripts/<peer>.jsonl (readable / greppable).
- Each tool result ends with [episode turn k/N]: submit_row before you run out of turns."""


def run_edge(ctx, episode_turns=None, lease_ttl=300, quiet_seconds=90, poll=2.0):
    episode_turns = episode_turns or ctx.episode_turns or min(ctx.max_turns, 15)
    board = Board(f"{ctx.rundir}/board.json", ctx.log)
    stop = ctx.budget.stop_event
    peers = [f"edge-{i + 1}" for i in range(ctx.agents)]
    inbox = Inboxes(peers, ctx.log)
    tdir = Path(ctx.workdir) / TRANSCRIPTS
    tdir.mkdir(exist_ok=True)
    tlock = threading.Lock()
    sub = ctx.submission
    companies = sub.companies
    item_of = {}
    for i, c in enumerate(companies, 1):
        it = board.post_item(f"Research {c}: all 6 attributes with citations, submit_row, then resolve",
                             "company", "scheduler", priority=1.0, item_id=f"E{i:02d}")
        item_of[c] = it.id
    company_of = {v: k for k, v in item_of.items()}

    def on_submit(company, fields, agent):
        filled = len(sub.rows.get(company, {}))
        unv = [a for a, v in fields.items() if v.get("value") == "unverified"]
        inbox.notify(agent, f"{agent} submitted {len(fields)} field(s) for {company} ({item_of[company]}), row now "
                            f"{filled}/6" + (f"; unverified: {', '.join(unv)}" if unv else ""))
    sub.on_submit = on_submit

    def tool_view_board(agent=None):
        return board.render(n_obs=30) + "\n" + sub.check_progress()

    def tool_claim(item_id, agent=None):
        return board.claim(item_id, agent, ttl=lease_ttl)[1]

    def tool_observe(text, item_id=None, file=None, kind="evidence", agent=None):
        ob = board.observe(agent, text, kind=kind, item_id=item_id, file=file)
        on = f" on {item_id}" if item_id else ""
        where = f" ({file})" if file else ""
        inbox.notify(agent, f"{agent} posted observation{on}{where}: {_clip(text, 200)}")
        return f"posted observation #{ob.id}"

    def tool_resolve(item_id, note="", agent=None):
        c = company_of.get(item_id)
        if c and not sub.is_complete(c):
            return (f"refused: {c}'s row has {len(sub.rows.get(c, {}))}/6 fields; submit_row all 6 "
                    "(use \"unverified\" where undisclosed) before resolving")
        ok, msg = board.resolve(item_id, agent, note)
        if ok:
            inbox.notify(agent, f"{agent} resolved {item_id} ({c})" + (f": {_clip(note, 100)}" if note else ""))
        return msg

    def tool_release(item_id, note="", agent=None):
        return board.release(item_id, agent, note)[1]

    def tool_send(receivers, text, agent=None):
        return inbox.send(agent, receivers, text)

    def toolbox():
        tb = add_corpus_tools(ToolBox(), ctx.workspace, sub)
        tb.add(_schema("view_board", "Show the board (items + recent observations) and submission progress.", {}),
               tool_view_board)
        tb.add(_schema("claim", "Lease an open company item so others leave it alone (renews if you hold it). "
                       "At most one active claim.", {"item_id": S}, ["item_id"]), tool_claim)
        tb.add(_schema("post_observation", "Append a raw finding to the board for every peer (concrete, with file paths).",
                       {"text": S, "item_id": S, "file": S,
                        "kind": {"type": "string", "enum": ["evidence", "discovery", "correction", "alias", "warning"]}},
                       ["text"]), tool_observe)
        tb.add(_schema("resolve", "Mark your company item resolved (its row must have all 6 fields).",
                       {"item_id": S, "note": S}, ["item_id"]), tool_resolve)
        tb.add(_schema("release", "Give an item back (e.g. stuck), with a note for the next agent.",
                       {"item_id": S, "note": S}, ["item_id"]), tool_release)
        tb.add(_schema("send_message", "Send a short direct message to peers; delivered with their next tool result.",
                       {"receivers": {"type": "array", "items": S, "description": "peer ids like 'edge-2', or ['all']"},
                        "text": S}, ["receivers", "text"]), tool_send)
        return tb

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

    episodes = {"n": 0}

    def edge_agent(name):
        tb = toolbox()
        ep, write = transcript_writer(name)

        def after_tool(result, turn, max_turns):
            return result + inbox.drain(name) + f"\n[episode turn {turn}/{max_turns}]"

        while not stop.is_set() and not ctx.budget.exhausted():
            if not [i for i in board.active() if i.status == "open"]:
                if stop.wait(poll):
                    break
                continue
            episodes["n"] += 1
            ep["n"] += 1
            user = (task_prompt(ctx.workdir) + f"\n\nYou are {name}. Peers: {', '.join(p for p in peers if p != name)}."
                    f"\n\n{board.render(n_obs=30)}\n{sub.check_progress()}")
            try:
                run_agent(ctx.llm, name, EDGE_SYSTEM, user, tb, ctx.log, ctx.budget, max_turns=episode_turns,
                          stop_event=stop, after_tool=after_tool, on_step=write)
            except Exception as e:
                ctx.log.emit("agent_error", agent=name, error=str(e)[:500])
                time.sleep(poll)
            finally:
                for it in board.active():
                    if it.lease_agent == name:
                        board.release(it.id, name, note="episode ended")

    threads = [threading.Thread(target=edge_agent, args=(n,), daemon=True) for n in peers]
    for t in threads:
        t.start()

    # ---- scheduler (plain code) ---------------------------------------------------------------
    reason, last_change, last_cells = None, time.time(), 0
    while reason is None:
        stop.wait(poll)
        board.expire()
        # an item whose row is complete but that nobody holds gets closed by the scheduler
        for c, iid in item_of.items():
            it = board.items[iid]
            if it.status == "open" and sub.is_complete(c):
                board.resolve(iid, "scheduler", note="row complete")
        cells = sum(len(r) for r in sub.rows.values())
        if cells != last_cells:
            last_cells, last_change = cells, time.time()
        if not board.active() and sub.all_complete():
            reason = "all companies submitted"
        elif ctx.budget.exhausted() and ctx.budget.exhausted() != "stopped":
            reason = ctx.budget.exhausted()
        elif not board.active() and time.time() - last_change > quiet_seconds:
            reason = "board quiet"
        elif all(not t.is_alive() for t in threads):
            reason = "agents exited"
    stop.set()
    ctx.log.emit("all_items_resolved" if reason == "all companies submitted" else "scheduler_note", reason=reason)
    for t in threads:
        t.join(timeout=180)
    ctx.log.emit("scheduler_stop", reason=reason)
    return {"stop_reason": reason, "episodes": episodes["n"], "episode_turns": episode_turns, "board": board.stats(),
            "comm": {"peer_messages": ctx.log.counts.get("peer_message", 0),
                     "observations": len(board.observations),
                     "inbox_deliveries": inbox.delivered["deliveries"],
                     "messages_delivered": inbox.delivered["messages"],
                     "updates_delivered": inbox.delivered["updates"]}}


RUNNERS = {"single": run_single, "hierarchy": run_hierarchy, "edge": run_edge}
