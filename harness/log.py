"""Append-only JSONL event log. Every LLM call, tool call, board action and
test run becomes one line in events.jsonl, so a run can be replayed or
analysed afterwards."""
import json
import threading
import time
from datetime import datetime, timezone


class EventLog:
    def __init__(self, path):
        self.path = path
        self.t0 = time.time()
        self._lock = threading.Lock()
        self.counts = {}

    def emit(self, type, **fields):
        rec = {"ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
               "t": round(time.time() - self.t0, 3), "type": type, **fields}
        line = json.dumps(rec, default=str)
        with self._lock:
            self.counts[type] = self.counts.get(type, 0) + 1
            with open(self.path, "a") as fh:
                fh.write(line + "\n")
        return rec


def read_events(path):
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]
