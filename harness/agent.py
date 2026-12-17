"""The one agent loop everything uses: call the model, run the tools it asks
for, feed results back, repeat until it stops calling tools or runs out of turns.

Optional hooks (used by edge mode, default off so single/hierarchy are unchanged):
  stop_event    checked before each LLM call and before/after each tool call; ends the loop
  after_tool    (result, turn, max_turns) -> result, e.g. piggyback inbox updates + turn hint
  on_step       called once per turn with {turn, text, tool_calls:[{tool,args,result}]}
"""
import json
import threading


class Budget:
    """Shared stop conditions for a run: total tokens and wall-clock seconds."""

    def __init__(self, usage, max_tokens, max_seconds, t0):
        self.usage, self.max_tokens, self.max_seconds, self.t0 = usage, max_tokens, max_seconds, t0
        self.stop_event = threading.Event()

    def exhausted(self):
        import time
        if self.stop_event.is_set():
            return "stopped"
        if self.usage.total_tokens >= self.max_tokens:
            return "token budget"
        if time.time() - self.t0 >= self.max_seconds:
            return "time budget"
        return None


def run_agent(llm, name, system, user, toolbox, log, budget, max_turns=20, messages=None,
              stop_event=None, after_tool=None, on_step=None):
    """Returns (final_text, turns_used, stop_reason)."""
    messages = messages or [{"role": "system", "content": system}, {"role": "user", "content": user}]
    log.emit("agent_start", agent=name, max_turns=max_turns, task=user[:1000])

    def stopped():
        return stop_event is not None and stop_event.is_set()

    def halt(turn):
        log.emit("agent_stop", agent=name, reason="stopped", turns=turn)
        return "", turn, "stopped"

    for turn in range(1, max_turns + 1):
        why = "stopped" if stopped() else budget.exhausted()
        if why:
            if why == "stopped":
                return halt(turn - 1)
            log.emit("agent_stop", agent=name, reason=why, turns=turn - 1)
            return "", turn - 1, why
        msg = llm.chat(messages, tools=toolbox.schemas(), agent=name)
        messages.append({k: v for k, v in msg.items() if k in ("role", "content", "tool_calls")})
        calls = msg.get("tool_calls") or []
        step = {"turn": turn, "text": msg.get("content") or "", "tool_calls": []}
        if not calls:
            if on_step:
                on_step(step)
            text = msg.get("content") or ""
            log.emit("agent_stop", agent=name, reason="done", turns=turn, final=text[:2000])
            return text, turn, "done"
        for tc in calls:
            fn = tc["function"]["name"]
            if stopped():
                if on_step:
                    on_step(step)
                return halt(turn)
            try:
                args = json.loads(tc["function"].get("arguments") or "{}")
            except json.JSONDecodeError:
                args, result = {}, "error: arguments were not valid JSON"
            else:
                result = toolbox.call(fn, args, agent=name)
            step["tool_calls"].append({"tool": fn, "args": args, "result": result})
            log.emit("tool_call", agent=name, tool=fn,
                     args={k: (v[:300] if isinstance(v, str) else v) for k, v in args.items()},
                     result=result[:800])
            if after_tool and not stopped():
                result = after_tool(result, turn, max_turns)
            messages.append({"role": "tool", "tool_call_id": tc["id"], "content": result})
        if on_step:
            on_step(step)
        if stopped():
            return halt(turn)
    log.emit("agent_stop", agent=name, reason="max turns", turns=max_turns)
    return "", max_turns, "max turns"
