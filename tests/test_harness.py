"""Offline checks: testbed behaves as designed, board leases/locks work, tools sandbox."""
from pathlib import Path

import pytest

from harness.board import Board
from harness.log import EventLog
from harness.tools import ToolError, Workspace, run_pytest

ROOT = Path(__file__).resolve().parent.parent


def test_reference_passes_everything():
    r = run_pytest(ROOT / "testbed" / "reference")
    assert r["failed"] == 0 and r["passed"] >= 25


def test_broken_fails_a_substantial_set():
    r = run_pytest(ROOT / "testbed" / "broken")
    assert 12 <= r["failed"] <= 22


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def test_lease_claim_conflict_and_expiry(tmp_path):
    clock = Clock()
    b = Board(tmp_path / "board.json", EventLog(tmp_path / "e.jsonl"), clock=clock)
    it = b.post_item("t fails", "failing_test", "scheduler")
    assert b.claim(it.id, "a", ttl=10)[0]
    assert not b.claim(it.id, "b", ttl=10)[0]
    clock.t += 11
    assert b.items[it.id].status == "claimed"   # expiry is lazy...
    assert b.claim(it.id, "b", ttl=10)[0]       # ...and happens on the next operation
    assert b.items[it.id].lease_agent == "b"
    assert not b.release(it.id, "a")[0]
    assert b.resolve(it.id, "b")[0]
    assert not b.claim(it.id, "a")[0]
    assert (tmp_path / "board.json").exists()


def test_expired_lease_returns_item_to_open(tmp_path):
    clock = Clock()
    b = Board(clock=clock)
    it = b.post_item("x", "failing_test", "scheduler")
    b.claim(it.id, "a", ttl=5)
    clock.t += 6
    assert [i.id for i in b.active() if i.status == "open"] == [it.id]


def test_file_locks(tmp_path):
    clock = Clock()
    b = Board(clock=clock)
    assert b.acquire_lock("sheet.py", "a", ttl=30)[0]
    assert b.acquire_lock("sheet.py", "a", ttl=30)[0]          # re-entrant
    assert b.acquire_lock("sheet.py", "b", ttl=30) == (False, "a")
    b.release_locks("a")
    assert b.acquire_lock("sheet.py", "b", ttl=30)[0]
    clock.t += 31
    assert b.acquire_lock("sheet.py", "c", ttl=30)[0]          # expired lock is free


def test_observations_reinforce_signal():
    b = Board()
    it = b.post_item("x", "failing_test", "scheduler", priority=1.0)
    b.observe("a", "coords.py:60 range() excludes last row", item_id=it.id, file="coords.py", line=60)
    assert it.strength() == 1.5
    assert "coords.py:60" in b.render()


def test_workspace_sandbox(tmp_path):
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "t.py").write_text("x")
    (tmp_path / "a.py").write_text("x = 1\n")
    ws = Workspace(tmp_path, EventLog(tmp_path / "e.jsonl"))
    with pytest.raises(ToolError):
        ws.read_file("../etc/passwd")
    with pytest.raises(ToolError):
        ws.write_file("tests/t.py", "y")
    ws.edit_file("a.py", "x = 1", "x = 2")
    assert (tmp_path / "a.py").read_text() == "x = 2\n"



def test_one_active_claim_per_agent():
    clock = Clock()
    b = Board(clock=clock)
    a, c, d = (b.post_item(t, "failing_test", "scheduler") for t in "acd")
    assert b.claim(a.id, "x", ttl=10)[0]
    ok, msg = b.claim(c.id, "x", ttl=10)
    assert not ok and a.id in msg and "release or resolve" in msg   # can't hold two
    assert b.items[c.id].status == "open"
    assert b.claim(a.id, "x", ttl=10)[0]                           # renewing the same item is fine
    assert b.claim(c.id, "y", ttl=10)[0]                           # other agents unaffected
    assert b.release(a.id, "x")[0]
    assert b.claim(d.id, "x", ttl=10)[0]                           # after release
    assert b.resolve(d.id, "x")[0]
    assert b.claim(a.id, "x", ttl=5)[0]                            # after resolve
    ok, _ = b.claim(d.id, "x", ttl=5)
    assert not ok
    e = b.post_item("e", "failing_test", "scheduler")
    assert not b.claim(e.id, "x", ttl=5)[0]                        # still holding a
    clock.t += 6                                                   # x's lease on a expires
    assert b.claim(e.id, "x", ttl=5)[0]                            # after expiry


# ---- edge v2: peer inboxes, piggybacked delivery, stop_event, transcripts -----------------
import shutil
import threading

from harness.agent import Budget, run_agent
from harness.inbox import MAX_MESSAGE_BYTES, Inboxes
from harness.runners import edge
from harness.runners.common import RunContext
from harness.tools import ToolBox


def test_send_message_delivery_no_self_and_drain_once():
    ib = Inboxes(["edge-1", "edge-2", "edge-3"])
    assert ib.send("edge-1", ["edge-2", "edge-1"], "I'm on graph.py") == "sent to edge-2"
    assert ib.drain("edge-1") == ""                                   # never delivered to sender
    out = ib.drain("edge-2")
    assert '<peer-message from="edge-1">I\'m on graph.py</peer-message>' in out
    assert out.startswith("\n\n<peer-updates>")
    assert ib.drain("edge-2") == ""                                   # drain-once
    assert ib.drain("edge-3") == ""
    ib.send("edge-3", ["all"], "heads up")
    assert ib.drain("edge-3") == ""                                   # broadcast skips sender
    assert "heads up" in ib.drain("edge-1") and "heads up" in ib.drain("edge-2")
    assert ib.send("edge-1", "all", "string receivers ok").startswith("sent to")
    assert "error" in ib.send("edge-1", ["edge-9"], "x")
    assert "error" in ib.send("edge-1", ["edge-2"], "x" * (MAX_MESSAGE_BYTES + 1))


def test_board_update_piggybacking_skips_origin():
    ib = Inboxes(["edge-1", "edge-2"])
    ib.notify("edge-1", "edge-1 edited evaluator.py; tests now 28/35 (resolved I5, I10)")
    assert ib.drain("edge-1") == ""
    out = ib.drain("edge-2")
    assert "<board-update>edge-1 edited evaluator.py; tests now 28/35 (resolved I5, I10)</board-update>" in out
    assert ib.delivered == {"messages": 0, "updates": 1, "deliveries": 1}


class FakeLLM:
    def __init__(self, script):
        self.script, self.calls, self.seen = list(script), 0, []

    def chat(self, messages, tools=None, agent="agent"):
        self.calls += 1
        self.seen.append([m for m in messages if m["role"] == "tool"])
        return self.script.pop(0) if self.script else {"role": "assistant", "content": "done"}


def _call(i, name="noop", args="{}"):
    return {"id": f"c{i}", "type": "function", "function": {"name": name, "arguments": args}}


def test_stop_event_exits_before_next_llm_and_tool_call(tmp_path):
    stop = threading.Event()
    budget = Budget(type("U", (), {"total_tokens": 0})(), 10**9, 10**9, __import__("time").time())
    ran = []
    tb = ToolBox()
    from harness.tools import _schema
    def noop(agent=None):
        ran.append(1)
        stop.set()            # the swarm finishes while this tool runs
        return "ok"
    tb.add(_schema("noop", "noop", {}), noop)
    llm = FakeLLM([{"role": "assistant", "content": "", "tool_calls": [_call(1), _call(2)]},
                   {"role": "assistant", "content": "", "tool_calls": [_call(3)]}])
    _, turns, why = run_agent(llm, "edge-2", "s", "u", tb, EventLog(tmp_path / "e.jsonl"), budget,
                              max_turns=5, stop_event=stop)
    assert why == "stopped" and llm.calls == 1 and len(ran) == 1   # 2nd tool + next LLM never ran
    # already-stopped: no LLM call at all
    llm2 = FakeLLM([])
    assert run_agent(llm2, "edge-2", "s", "u", tb, EventLog(tmp_path / "e2.jsonl"), budget,
                     stop_event=stop)[2] == "stopped" and llm2.calls == 0


def test_after_tool_hook_and_on_step(tmp_path):
    budget = Budget(type("U", (), {"total_tokens": 0})(), 10**9, 10**9, __import__("time").time())
    from harness.tools import _schema
    tb = ToolBox().add(_schema("noop", "noop", {}), lambda agent=None: "ok")
    llm = FakeLLM([{"role": "assistant", "content": "hi", "tool_calls": [_call(1)]}])
    steps = []
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    run_agent(llm, "a", "s", "u", tb, EventLog(tmp_path / "e.jsonl"), budget, max_turns=3, messages=msgs,
              after_tool=lambda r, t, m: f"{r}\n[episode turn {t}/{m}]", on_step=steps.append)
    assert msgs[3]["content"] == "ok\n[episode turn 1/3]"
    assert steps[0]["tool_calls"][0]["result"] == "ok" and steps[1]["text"] == "done"


def test_peer_transcripts_read_only(tmp_path):
    (tmp_path / ".peer_transcripts").mkdir()
    (tmp_path / ".peer_transcripts" / "edge-1.jsonl").write_text('{"turn": 1, "text": "parser bug"}\n')
    ws = Workspace(tmp_path, EventLog(tmp_path / "e.jsonl"))
    with pytest.raises(ToolError):
        ws.write_file(".peer_transcripts/edge-1.py", "x")
    with pytest.raises(ToolError):
        ws.edit_file(".peer_transcripts/edge-1.jsonl", "parser", "x")
    with pytest.raises(ToolError):
        ws.write_file(".peer_transcripts/new.py", "x")
    assert "parser bug" in ws.read_file(".peer_transcripts/edge-1.jsonl")
    assert ".peer_transcripts/edge-1.jsonl:1" in ws.grep("parser bug")
    assert ".peer_transcripts/edge-1.jsonl" in ws.list_files()


class ScriptedSwarmLLM:
    """Drives a real edge run offline: edge-1 fixes everything in one write, edge-2/3 keep working."""
    def __init__(self):
        self.usage = type("U", (), {"total_tokens": 0})()
        self.lock = threading.Lock()
        self.n = {}

    def chat(self, messages, tools=None, agent="agent"):
        import time
        with self.lock:
            k = self.n.get(agent, 0)
            self.n[agent] = k + 1
        names = [t["function"]["name"] for t in tools]
        assert "send_message" in names
        if agent == "edge-1" and k == 0:
            ref = ROOT / "testbed" / "reference"
            files = {p.name: p.read_text() for p in ref.glob("*.py")}
            return {"role": "assistant", "content": "", "tool_calls": [
                {"id": f"w{i}", "function": {"name": "write_file",
                                             "arguments": __import__("json").dumps({"path": f, "content": c})}}
                for i, (f, c) in enumerate(files.items())] + [
                {"id": "m", "function": {"name": "send_message",
                                         "arguments": '{"receivers": ["all"], "text": "fixed all, see sheet.py"}'}}]}
        time.sleep(0.3)
        return {"role": "assistant", "content": "", "tool_calls": [
            {"id": f"r{k}", "function": {"name": "view_board", "arguments": "{}"}}]}


def test_edge_run_piggybacks_updates_writes_transcripts_and_stops(tmp_path):
    import time
    workdir = tmp_path / "workspace"
    shutil.copytree(ROOT / "testbed" / "broken", workdir)
    log = EventLog(tmp_path / "events.jsonl")
    llm = ScriptedSwarmLLM()
    budget = Budget(llm.usage, 10**9, 120, time.time())
    ctx = RunContext(workdir=str(workdir), rundir=str(tmp_path), llm=llm, log=log, budget=budget,
                     workspace=Workspace(workdir, log), agents=3)
    t0 = time.time()
    out = edge.run(ctx, poll=0.2)
    assert out["stop_reason"] == "all tests pass"
    assert time.time() - t0 < 30
    from harness.log import read_events
    ev = read_events(tmp_path / "events.jsonl")
    assert sum(e["type"] == "peer_message" for e in ev) == 1
    delivered = [e for e in ev if e["type"] == "inbox_delivery"]
    assert delivered and all(e["agent"] != "edge-1" for e in delivered)        # no self-delivery
    assert any(e["agent"] == "edge-2" and e["reason"] == "stopped" for e in ev if e["type"] == "agent_stop")
    tr = workdir / ".peer_transcripts"
    assert (tr / "edge-1.jsonl").exists()
    assert run_pytest(workdir)["failed"] == 0                                  # transcripts don't disturb pytest
    views = [e for e in ev if e["type"] == "tool_call" and e["agent"] != "edge-1" and e["tool"] == "view_board"]
    assert views
    lines = [__import__("json").loads(l) for f in tr.glob("*.jsonl") for l in f.read_text().splitlines()]
    assert lines and all({"episode", "turn", "text", "tool_calls"} <= set(l) for l in lines)
