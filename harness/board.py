"""The shared stigmergic board for edge-driven runs.

Agents never message each other. They coordinate only through this board:

  items         units of work. Seeded from failing tests by plain code, then
                added by agents when they discover a root cause or sub-problem.
                status: open -> claimed -> resolved | obsolete
  leases        a claim is a lease with a TTL. If the agent stalls or dies the
                lease expires and the item goes back to open.
  observations  append-only raw evidence (file:line, traceback, hypothesis,
                test result). Never summarised, never edited.
  file locks    short leases on files so two agents don't edit one file at once.

Signal strength = base priority + reinforcement from observations attached to
the item (like pheromone: things many agents found evidence for get louder).
State is in memory behind one lock and persisted to board.json after each change.
"""
import json
import threading
import time
from dataclasses import asdict, dataclass, field

OPEN, CLAIMED, RESOLVED, OBSOLETE = "open", "claimed", "resolved", "obsolete"


@dataclass
class Item:
    id: str
    title: str
    kind: str                    # failing_test | root_cause | subproblem
    priority: float
    created_by: str
    created_at: float
    tests: list = field(default_factory=list)
    files: list = field(default_factory=list)
    status: str = OPEN
    lease_agent: str = None
    lease_expires: float = None
    resolved_by: str = None
    note: str = ""
    n_obs: int = 0

    def strength(self):
        return self.priority + 0.5 * self.n_obs


@dataclass
class Observation:
    id: int
    t: float
    agent: str
    kind: str                    # evidence | hypothesis | test_result | fix
    text: str
    item_id: str = None
    file: str = None
    line: int = None


class Board:
    def __init__(self, path=None, log=None, clock=time.time):
        self.path, self.log, self.clock = path, log, clock
        self._lock = threading.RLock()
        self.items = {}
        self.observations = []
        self.locks = {}          # file -> (agent, expires)
        self._next = 1

    # ---- internals -------------------------------------------------------------
    def _emit(self, type, **kw):
        if self.log:
            self.log.emit(type, **kw)

    def _expire(self):
        """Return expired leases and locks to the pool. Called on every operation."""
        now = self.clock()
        for it in self.items.values():
            if it.status == CLAIMED and it.lease_expires is not None and it.lease_expires <= now:
                self._emit("lease_expired", item=it.id, agent=it.lease_agent)
                it.status, it.lease_agent, it.lease_expires = OPEN, None, None
        for path, (agent, exp) in list(self.locks.items()):
            if exp <= now:
                self._emit("lock_expired", file=path, agent=agent)
                del self.locks[path]

    def _save(self):
        if self.path:
            state = {"items": [asdict(i) for i in self.items.values()],
                     "observations": [asdict(o) for o in self.observations],
                     "locks": {p: {"agent": a, "expires": e} for p, (a, e) in self.locks.items()}}
            with open(self.path, "w") as fh:
                json.dump(state, fh, indent=1)

    def _get(self, item_id):
        it = self.items.get(item_id)
        if it is None:
            raise KeyError(f"no item {item_id}")
        return it

    # ---- items -------------------------------------------------------------------
    def post_item(self, title, kind, created_by, priority=1.0, tests=(), files=(), item_id=None):
        with self._lock:
            if item_id is not None and item_id in self.items:
                raise ValueError(f"item {item_id} already exists")
            it = Item(id=item_id or f"I{self._next}", title=title, kind=kind, priority=priority,
                      created_by=created_by, created_at=self.clock(),
                      tests=list(tests), files=list(files))
            self._next += 1
            self.items[it.id] = it
            self._emit("board_post", item=it.id, kind=kind, by=created_by, title=title,
                       files=it.files, tests=it.tests)
            self._save()
            return it

    def claim(self, item_id, agent, ttl=120):
        """Take a lease on an open item (or renew your own). Returns (ok, message)."""
        with self._lock:
            self._expire()
            it = self._get(item_id)
            if it.status in (RESOLVED, OBSOLETE):
                return False, f"{item_id} is already {it.status}"
            if it.status == CLAIMED and it.lease_agent != agent:
                left = int(it.lease_expires - self.clock())
                return False, f"{item_id} is claimed by {it.lease_agent} for another {left}s"
            held = [x.id for x in self.items.values()
                    if x.status == CLAIMED and x.lease_agent == agent and x.id != item_id]
            if held:
                self._emit("lease_refused_cap", item=item_id, agent=agent, holding=held)
                return False, (f"refused: you already hold {', '.join(held)}; each agent may hold at most "
                               f"one active claim, so release or resolve {held[0]} before claiming {item_id}")
            renew = it.status == CLAIMED
            it.status, it.lease_agent, it.lease_expires = CLAIMED, agent, self.clock() + ttl
            self._emit("lease_renew" if renew else "lease_claim", item=item_id, agent=agent, ttl=ttl)
            self._save()
            return True, f"{'renewed' if renew else 'claimed'} {item_id} for {ttl}s"

    def release(self, item_id, agent, note=""):
        with self._lock:
            self._expire()
            it = self._get(item_id)
            if it.status != CLAIMED or it.lease_agent != agent:
                return False, f"you don't hold {item_id}"
            it.status, it.lease_agent, it.lease_expires = OPEN, None, None
            self._emit("lease_release", item=item_id, agent=agent, note=note)
            self._save()
            return True, f"released {item_id}"

    def resolve(self, item_id, agent, note="", status=RESOLVED):
        with self._lock:
            self._expire()
            it = self._get(item_id)
            if it.status in (RESOLVED, OBSOLETE):
                return False, f"{item_id} is already {it.status}"
            it.status, it.resolved_by, it.note = status, agent, note
            it.lease_agent = it.lease_expires = None
            self._emit("board_" + status, item=item_id, agent=agent, note=note)
            self._save()
            return True, f"{item_id} marked {status}"

    def reopen(self, item_id, by, note=""):
        with self._lock:
            it = self._get(item_id)
            it.status, it.resolved_by, it.lease_agent, it.lease_expires = OPEN, None, None, None
            self._emit("board_reopen", item=item_id, by=by, note=note)
            self._save()

    # ---- observations ------------------------------------------------------------
    def observe(self, agent, text, kind="evidence", item_id=None, file=None, line=None):
        with self._lock:
            if item_id and item_id in self.items:
                self.items[item_id].n_obs += 1
            ob = Observation(id=len(self.observations) + 1, t=self.clock(), agent=agent,
                             kind=kind, text=text, item_id=item_id, file=file, line=line)
            self.observations.append(ob)
            self._emit("board_observe", agent=agent, kind=kind, item=item_id, file=file,
                       line=line, text=text[:1000])
            self._save()
            return ob

    # ---- file locks ----------------------------------------------------------------
    def acquire_lock(self, path, agent, ttl=60):
        """Lock (or re-lock) a file. Returns (ok, holder)."""
        with self._lock:
            self._expire()
            holder = self.locks.get(path)
            if holder and holder[0] != agent:
                return False, holder[0]
            self.locks[path] = (agent, self.clock() + ttl)
            if not holder:
                self._emit("lock_acquire", file=path, agent=agent, ttl=ttl)
            self._save()
            return True, agent

    def release_locks(self, agent):
        with self._lock:
            for path, (a, _) in list(self.locks.items()):
                if a == agent:
                    del self.locks[path]
                    self._emit("lock_release", file=path, agent=agent)
            self._save()

    # ---- views -----------------------------------------------------------------------
    def expire(self):
        with self._lock:
            self._expire()
            self._save()

    def active(self):
        with self._lock:
            self._expire()
            return [i for i in self.items.values() if i.status in (OPEN, CLAIMED)]

    def render(self, n_obs=20):
        """Plain-text view of the board that agents read."""
        with self._lock:
            self._expire()
            now = self.clock()
            act = sorted(self.active(), key=lambda i: -i.strength())
            lines = ["ACTIVE ITEMS (strongest signal first):"]
            for it in act:
                who = (f" [claimed by {it.lease_agent}, {int(it.lease_expires - now)}s left]"
                       if it.status == CLAIMED else "")
                extra = "".join([f" files={it.files}" if it.files else "",
                                 f" tests={[t.split('::')[-1] for t in it.tests]}" if it.tests else ""])
                lines.append(f"- {it.id} ({it.kind}, strength {it.strength():.1f}, by {it.created_by})"
                             f"{who}: {it.title}{extra}")
            if not act:
                lines.append("(none)")
            done = [i for i in self.items.values() if i.status in (RESOLVED, OBSOLETE)]
            if done:
                lines.append("CLOSED: " + ", ".join(f"{i.id}({i.status} by {i.resolved_by})" for i in done))
            if self.locks:
                lines.append("FILE LOCKS: " + ", ".join(f"{p}->{a}" for p, (a, _) in self.locks.items()))
            lines.append(f"RECENT RAW OBSERVATIONS (last {n_obs} of {len(self.observations)}):")
            for ob in self.observations[-n_obs:]:
                where = f" {ob.file}:{ob.line}" if ob.file else ""
                on = f" on {ob.item_id}" if ob.item_id else ""
                lines.append(f"  #{ob.id} {ob.agent} [{ob.kind}{on}{where}] {ob.text}")
            return "\n".join(lines)

    def stats(self):
        with self._lock:
            by = lambda pred: sum(1 for i in self.items.values() if pred(i))
            return {"items_total": len(self.items),
                    "items_seeded": by(lambda i: i.created_by == "scheduler"),
                    "items_by_agents": by(lambda i: i.created_by != "scheduler"),
                    "items_resolved": by(lambda i: i.status == RESOLVED),
                    "items_obsolete": by(lambda i: i.status == OBSOLETE),
                    "items_open": by(lambda i: i.status in (OPEN, CLAIMED)),
                    "observations": len(self.observations)}
