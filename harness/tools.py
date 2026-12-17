"""Sandboxed workspace tools. Every path is resolved inside the run's own copy
of the testbed; the agents can't touch anything else. tests/ is read-only so
nobody "fixes" a bug by editing the test."""
import os
import re
import subprocess
import sys
from pathlib import Path

MAX_OUTPUT = 6000
TRANSCRIPTS = ".peer_transcripts"   # edge mode: live peer transcripts, readable but never writable


class ToolError(Exception):
    pass


class Workspace:
    def __init__(self, root, log, before_write=None, after_write=None):
        self.root = Path(root).resolve()
        self.log = log
        self.before_write = before_write   # hook(path, agent) -> error str or None
        self.after_write = after_write     # hook(path, agent)

    # ---- helpers --------------------------------------------------------------
    def path(self, rel):
        p = (self.root / rel).resolve()
        if p != self.root and self.root not in p.parents:
            raise ToolError(f"path escapes workspace: {rel}")
        return p

    def rel(self, p):
        return str(Path(p).relative_to(self.root))

    def _check_write(self, rel, agent):
        p = self.path(rel)
        if self.rel(p).split(os.sep)[0] == "tests":
            raise ToolError("tests/ is read-only: fix the code, not the tests")
        if self.rel(p).split(os.sep)[0] == TRANSCRIPTS:
            raise ToolError(f"{TRANSCRIPTS}/ is read-only: it holds the peers' transcripts")
        if not p.name.endswith(".py"):
            raise ToolError("only .py files can be written")
        if self.before_write:
            err = self.before_write(self.rel(p), agent)
            if err:
                raise ToolError(err)
        return p

    # ---- tools ------------------------------------------------------------------
    def list_files(self, path=".", agent=None):
        base = self.path(path)
        out = []
        for p in sorted(base.rglob("*")):
            hidden = any(part.startswith(".") for part in p.relative_to(self.root).parts)
            if p.is_file() and "__pycache__" not in p.parts and (not hidden or TRANSCRIPTS in p.parts):
                out.append(f"{self.rel(p)} ({sum(1 for _ in open(p, errors='replace'))} lines)")
        return "\n".join(out) or "(empty)"

    def read_file(self, path, start=1, end=None, agent=None):
        lines = self.path(path).read_text().splitlines()
        start = max(1, int(start or 1))
        end = min(len(lines), int(end or len(lines)))
        return "\n".join(f"{i:4d}| {lines[i - 1]}" for i in range(start, end + 1)) or "(empty file)"

    def write_file(self, path, content, agent=None):
        p = self._check_write(path, agent)
        p.write_text(content)
        self._written(path, agent, "write", len(content))
        return f"wrote {path} ({len(content.splitlines())} lines)"

    def edit_file(self, path, old, new, agent=None):
        p = self._check_write(path, agent)
        text = p.read_text()
        n = text.count(old)
        if n != 1:
            raise ToolError(f"'old' must match exactly once in {path}, matched {n} times")
        p.write_text(text.replace(old, new))
        self._written(path, agent, "edit", None, old=old[:400], new=new[:400])
        return f"edited {path}"

    def grep(self, pattern, path=".", agent=None):
        rx = re.compile(pattern)
        hits = []
        base = self.path(path)
        files = [base] if base.is_file() else [p for p in sorted(base.rglob("*"))
                                              if p.suffix == ".py" or (p.suffix == ".jsonl" and TRANSCRIPTS in p.parts)]
        for p in files:
            if "__pycache__" in p.parts:
                continue
            for i, line in enumerate(p.read_text().splitlines(), 1):
                if rx.search(line):
                    hits.append(f"{self.rel(p)}:{i}: {line.strip()}")
        return "\n".join(hits[:100]) or "(no matches)"

    def run_tests(self, selector="", agent=None):
        res = run_pytest(self.root, selector)
        self.log.emit("test_run", agent=agent, selector=selector,
                      passed=res["passed"], failed=res["failed"])
        out = res["output"]
        if len(out) > MAX_OUTPUT:
            out = out[:1500] + "\n...[truncated]...\n" + out[-(MAX_OUTPUT - 1500):]
        return f"{res['passed']} passed, {res['failed']} failed\n{out}"

    def _written(self, path, agent, how, size, **extra):
        self.log.emit("file_edit", agent=agent, path=path, how=how, **extra)
        if self.after_write:
            self.after_write(path, agent)


def run_pytest(root, selector="", timeout=120):
    """Run pytest in root. Returns counts, failing test ids with messages, and output."""
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--tb=short", "-rf"]
    cmd += (selector or "tests").split()   # only the real suite, not stray test files agents create
    try:
        proc = subprocess.run(cmd, cwd=root, capture_output=True, text=True, timeout=timeout,
                              env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        out = proc.stdout + proc.stderr
    except subprocess.TimeoutExpired:
        return {"passed": 0, "failed": 0, "failures": {}, "output": "pytest timed out"}
    failures = {}
    for m in re.finditer(r"^FAILED (\S+?)(?: - (.*))?$", out, re.M):
        failures[m.group(1)] = (m.group(2) or "").strip()
    count = lambda word: sum(int(n) for n in re.findall(rf"(\d+) {word}", out.splitlines()[-1] if out.strip() else ""))
    return {"passed": count("passed"), "failed": count("failed") + count("error"),
            "failures": failures, "output": out}


# ---- tool schemas (OpenAI function-calling format) -------------------------------
def _schema(name, desc, props, required=()):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": props, "required": list(required)}}}


S = {"type": "string"}
I = {"type": "integer"}
WORKSPACE_SCHEMAS = {
    "list_files": _schema("list_files", "List files in the workspace.", {"path": S}),
    "read_file": _schema("read_file", "Read a file with line numbers. Optional 1-based start/end lines.",
                         {"path": S, "start": I, "end": I}, ["path"]),
    "edit_file": _schema("edit_file", "Replace one exact, unique snippet 'old' with 'new' in a file.",
                         {"path": S, "old": S, "new": S}, ["path", "old", "new"]),
    "write_file": _schema("write_file", "Overwrite a whole file.", {"path": S, "content": S},
                          ["path", "content"]),
    "grep": _schema("grep", "Regex search across .py files; returns file:line: text.",
                    {"pattern": S, "path": S}, ["pattern"]),
    "run_tests": _schema("run_tests", "Run pytest. selector is optional, e.g. "
                         "'tests/test_spreadsheet.py::test_sum_range' or '-k cycle'.", {"selector": S}),
}


class ToolBox:
    """A named set of tools an agent may call: name -> (schema, function)."""

    def __init__(self):
        self.tools = {}

    def add(self, schema, fn):
        self.tools[schema["function"]["name"]] = (schema, fn)
        return self

    def add_workspace(self, ws, names=tuple(WORKSPACE_SCHEMAS)):
        for n in names:
            self.add(WORKSPACE_SCHEMAS[n], getattr(ws, n))
        return self

    def schemas(self):
        return [s for s, _ in self.tools.values()]

    def call(self, name, args, agent):
        if name not in self.tools:
            return f"error: unknown tool {name}"
        try:
            return str(self.tools[name][1](**args, agent=agent))
        except ToolError as e:
            return f"error: {e}"
        except TypeError as e:
            return f"error: bad arguments: {e}"
        except Exception as e:  # tools should never crash an agent
            return f"error: {type(e).__name__}: {e}"
