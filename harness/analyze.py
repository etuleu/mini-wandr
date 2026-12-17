"""Quick look inside a run: python -m harness.analyze runs/<run-dir>"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from harness.log import read_events


def analyze(rundir):
    ev = read_events(Path(rundir) / "events.jsonl")
    print(f"== {rundir}  ({len(ev)} events)")
    print("events:", dict(Counter(e["type"] for e in ev)))
    tools = defaultdict(Counter)
    for e in ev:
        if e["type"] == "tool_call":
            tools[e["agent"]][e["tool"]] += 1
    for agent, c in sorted(tools.items()):
        print(f"  {agent:10s} {dict(c)}")
    traj = [(e["t"], e["passed"]) for e in ev if e["type"] == "test_run" and not e.get("selector")]
    print("full-suite passes over time:", " ".join(f"{p}@{t:.0f}s" for t, p in traj[:40]))
    conflicts = [e for e in ev if e["type"] == "tool_call" and "locked by" in e.get("result", "")]
    claims_refused = [e for e in ev if e["type"] == "tool_call" and e["tool"] == "claim" and ("claimed by" in e.get("result", "") or "already hold" in e.get("result", ""))]
    print(f"lock conflicts: {len(conflicts)}  refused claims: {len(claims_refused)}  "
          f"lease expiries: {sum(e['type'] == 'lease_expired' for e in ev)}")
    for e in ev:
        if e["type"] == "board_post" and e["by"] != "scheduler":
            print(f"  POST {e['item']} by {e['by']} @{e['t']:.0f}s: {e['title'][:150]} files={e.get('files')}")
    for e in [e for e in ev if e["type"] == "board_observe"][:8]:
        print(f"  OBS {e['agent']} [{e['kind']}] {e.get('file')}:{e.get('line')} {e['text'][:160]}")
    for e in ev:
        if e["type"] == "delegate":
            print(f"  DELEGATE {e['worker']} @{e['t']:.0f}s: {e['task'][:200]} | files: {e.get('files_hint')}")
        if e["type"] == "worker_report":
            print(f"  REPORT {e['agent']}: {e['report'][:200]}")
    comm = communication(rundir, ev)
    if comm:
        print("communication:", comm)
    s = Path(rundir) / "summary.json"
    if s.exists():
        d = json.loads(s.read_text())
        print("still failing:", d.get("still_failing"))


def communication(rundir, ev):
    """Edge v2 stats: direct messages, piggybacked deliveries, stop tail, transcript reads."""
    if not any(e["type"] in ("peer_message", "inbox_delivery") for e in ev):
        return None
    full = [e for e in ev if e["type"] == "test_run" and not e.get("selector")]
    first35 = next((e["t"] for e in full if e["passed"] and not e["failed"]), None)
    end = next((e["t"] for e in ev if e["type"] == "run_end"), ev[-1]["t"])
    reads = [e for e in ev if e["type"] == "tool_call" and e["tool"] in ("read_file", "grep", "list_files")
             and ".peer_transcripts" in json.dumps(e.get("args", {}))]
    stops = Counter(e["reason"] for e in ev if e["type"] == "agent_stop")
    edits = Counter(e["agent"] for e in ev if e["type"] == "file_edit")
    return {
        "peer_messages": sum(e["type"] == "peer_message" for e in ev),
        "inbox_deliveries": sum(e["type"] == "inbox_delivery" for e in ev),
        "messages_delivered": sum(e.get("messages", 0) for e in ev if e["type"] == "inbox_delivery"),
        "updates_delivered": sum(e.get("updates", 0) for e in ev if e["type"] == "inbox_delivery"),
        "first_all_pass_s": first35,
        "tail_after_all_pass_s": round(end - first35, 1) if first35 is not None else None,
        "transcript_reads": len(reads),
        "agent_stops": dict(stops),
        "edits_by_agent": dict(edits),
    }


if __name__ == "__main__":
    for d in sys.argv[1:]:
        analyze(d)
