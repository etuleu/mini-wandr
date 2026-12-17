"""Per-peer inboxes for edge agents (Hydra-style piggybacked delivery).

Peers can message each other directly (send_message), and the harness drops
compact one-line notices about team events (an edit + its test outcome, a new
observation, a posted/resolved item) into every OTHER peer's inbox. An agent
never has to poll: after each of its tool calls its inbox is drained and
appended to the tool result as a <peer-updates> block. Delivery is drain-once,
and nobody receives their own messages or notices.
"""
import threading

MAX_MESSAGE_BYTES = 16384


class Inboxes:
    def __init__(self, peers, log=None):
        self.peers = list(peers)
        self.log = log
        self._lock = threading.Lock()
        self._pending = {p: [] for p in self.peers}   # peer -> [(kind, line)]
        self.delivered = {"messages": 0, "updates": 0, "deliveries": 0}

    def _put(self, origin, targets, kind, line):
        with self._lock:
            for t in targets:
                if t != origin:
                    self._pending[t].append((kind, line))

    def send(self, sender, receivers, text):
        """send_message tool. receivers: list of peer ids or ["all"] (a bare string works too)."""
        if isinstance(receivers, str):
            receivers = [r.strip() for r in receivers.split(",") if r.strip()]
        receivers = list(receivers or [])
        text = str(text or "")
        if len(text.encode()) > MAX_MESSAGE_BYTES:
            return f"error: message is {len(text.encode())} bytes; limit is {MAX_MESSAGE_BYTES}"
        if "all" in receivers:
            targets = list(self.peers)
        else:
            unknown = [r for r in receivers if r not in self.peers]
            if unknown or not receivers:
                return f"error: unknown receivers {unknown or receivers}; peers are {', '.join(self.peers)} or 'all'"
            targets = receivers
        targets = [t for t in dict.fromkeys(targets) if t != sender]
        self._put(sender, targets, "message", f'<peer-message from="{sender}">{text}</peer-message>')
        if self.log:
            self.log.emit("peer_message", sender=sender, receivers=targets, bytes=len(text.encode()),
                          text=text[:2000])
        return f"sent to {', '.join(targets)}" if targets else "nobody to send to"

    def notify(self, origin, text):
        """Compact team notice from origin to every other peer."""
        self._put(origin, self.peers, "update", f"<board-update>{' '.join(str(text).split())}</board-update>")

    def drain(self, agent):
        """Take everything waiting for agent; returns a <peer-updates> block or ''."""
        with self._lock:
            items = self._pending.get(agent, [])
            self._pending[agent] = []
            if not items:
                return ""
            n_msg = sum(1 for k, _ in items if k == "message")
            self.delivered["messages"] += n_msg
            self.delivered["updates"] += len(items) - n_msg
            self.delivered["deliveries"] += 1
        if self.log:
            self.log.emit("inbox_delivery", agent=agent, messages=n_msg, updates=len(items) - n_msg)
        return "\n\n<peer-updates>\n" + "\n".join(line for _, line in items) + "\n</peer-updates>"
