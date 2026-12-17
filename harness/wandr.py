"""mini-WANDR task plumbing: read-only corpus tools, the atomic submit_row store,
and scoring. Used by run.py and the mini_wandr runners when --task mini_wandr."""
import importlib.util
import json
import os
import re
import shutil
import threading
from pathlib import Path

from harness.tools import TRANSCRIPTS, ToolError, Workspace, _schema

ROOT = Path(__file__).resolve().parent.parent
TESTBED = ROOT / "testbed" / "mini_wandr"
ATTRS = ["hq_city", "founded_year", "q4_2025_revenue_musd", "headcount", "soc2_certified", "lead_product"]
READ_DEFAULT_LIMIT = 120     # lines per read_file call unless the agent asks for more
READ_MAX_LIMIT = 400
READ_MAX_CHARS = 16000
GREP_MAX_HITS = 80

TASK = """You are researching a local document corpus to build a cited fact table.
The full task specification is in task.md (shown below). All documents are under corpus/.
Tools: list_files, read_file (use offset/limit to read only the lines you need), grep (regex,
case-insensitive by default), submit_row (writes submission.json for you; merges), check_progress.
Cite exactly one corpus file per cell: the file that states the CURRENT value. If a value is
not disclosed anywhere, submit "unverified" - wrong or guessed values cost points.

----- task.md -----
"""


def load_grader():
    spec = importlib.util.spec_from_file_location("mini_wandr_grader", TESTBED / "grader.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def ensure_corpus(testbed=TESTBED):
    testbed = Path(testbed)
    if not (testbed / "corpus").exists() or not (testbed / "ground_truth.json").exists():
        spec = importlib.util.spec_from_file_location("mini_wandr_gen", testbed / "generate_corpus.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.main(testbed)


def target_companies(testbed=TESTBED):
    """Parse the 20 target names from task.md (the agents' view; not the ground truth)."""
    text = (Path(testbed) / "task.md").read_text()
    block = text.split("## Target companies", 1)[1].split("##", 1)[0]
    return [m.group(1).strip() for m in re.finditer(r"^\d+\.\s+(.+)$", block, re.M)]


def prepare_workspace(workdir, testbed=TESTBED):
    """Copy ONLY corpus/ and task.md (never ground_truth.json or the generator/grader)."""
    ensure_corpus(testbed)
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(Path(testbed) / "corpus", workdir / "corpus")
    shutil.copy(Path(testbed) / "task.md", workdir / "task.md")


def task_prompt(workdir):
    return TASK + (Path(workdir) / "task.md").read_text()


class CorpusWorkspace(Workspace):
    """Read-only view of the run workspace: corpus/, task.md, .peer_transcripts/."""

    def list_files(self, path=".", agent=None):
        base = self.path(path)
        if base.is_file():
            return f"{self.rel(base)} ({base.stat().st_size / 1024:.1f} KB)"
        out = []
        for p in sorted(base.rglob("*")):
            parts = p.relative_to(self.root).parts
            hidden = any(x.startswith(".") for x in parts)
            if p.is_file() and (not hidden or TRANSCRIPTS in parts):
                n = sum(1 for _ in open(p, errors="replace"))
                out.append(f"{self.rel(p)} ({n} lines, {p.stat().st_size / 1024:.1f} KB)")
        return "\n".join(out) or "(empty)"

    def read_file(self, path, offset=1, limit=None, agent=None, start=None, end=None):
        p = self.path(path)
        if not p.is_file():
            raise ToolError(f"no such file: {path}")
        lines = p.read_text(errors="replace").splitlines()
        if start is not None:            # tolerate the spreadsheet-task argument names
            offset = start
            if end is not None:
                limit = int(end) - int(start) + 1
        offset = max(1, int(offset or 1))
        limit = min(READ_MAX_LIMIT, max(1, int(limit or READ_DEFAULT_LIMIT)))
        last = min(len(lines), offset + limit - 1)
        out, size = [], 0
        for i in range(offset, last + 1):
            ln = f"{i:4d}| {lines[i - 1]}"
            if size + len(ln) > READ_MAX_CHARS:
                last = i - 1
                break
            out.append(ln)
            size += len(ln) + 1
        if not lines:
            return "(empty file)"
        tail = (f"\n[lines {offset}-{last} of {len(lines)}; call read_file with offset={last + 1} for more]"
                if last < len(lines) else f"\n[end of file, {len(lines)} lines]")
        return "\n".join(out) + tail

    def grep(self, pattern, path=".", ignore_case=True, agent=None):
        try:
            rx = re.compile(pattern, re.I if ignore_case in (True, None, "true") else 0)
        except re.error as e:
            raise ToolError(f"bad regex: {e}")
        base = self.path(path)
        files = [base] if base.is_file() else sorted(p for p in base.rglob("*") if p.is_file())
        hits, n = [], 0
        for p in files:
            parts = p.relative_to(self.root).parts
            if any(x.startswith(".") for x in parts) and TRANSCRIPTS not in parts:
                continue
            for i, line in enumerate(p.read_text(errors="replace").splitlines(), 1):
                if rx.search(line):
                    n += 1
                    if len(hits) < GREP_MAX_HITS:
                        s = line.strip()
                        hits.append(f"{self.rel(p)}:{i}: {s[:300] + ('...' if len(s) > 300 else '')}")
        if not hits:
            return "(no matches)"
        more = f"\n[{n - GREP_MAX_HITS} more matches not shown; narrow the pattern or path]" if n > GREP_MAX_HITS else ""
        return "\n".join(hits) + more


class Submission:
    """Thread-safe, atomic store for submission.json. Validates schema only, never peeks at truth."""

    def __init__(self, workdir, companies, log=None, on_submit=None):
        self.workdir = Path(workdir)
        self.path = self.workdir / "submission.json"
        self.companies = list(companies)
        self.lookup = {c.lower(): c for c in self.companies}
        self.log = log
        self.on_submit = on_submit          # hook(company, fields_saved, agent)
        self._lock = threading.Lock()
        self.rows = {}
        self._write()

    def _write(self):
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"rows": self.rows}, indent=1, default=str))
        os.replace(tmp, self.path)

    def _progress(self):
        filled = sum(len(r) for r in self.rows.values())
        unv = sum(1 for r in self.rows.values() for v in r.values() if str(v.get("value")).lower() == "unverified")
        complete = sum(1 for r in self.rows.values() if len(r) == len(ATTRS))
        return (f"{len(self.rows)}/{len(self.companies)} companies submitted ({complete} complete), "
                f"{filled}/{len(self.companies) * len(ATTRS)} cells filled ({unv} marked unverified)")

    def is_complete(self, company):
        return len(self.rows.get(company, {})) == len(ATTRS)

    def all_complete(self):
        return all(self.is_complete(c) for c in self.companies)

    def submit_row(self, company, fields, agent=None):
        name = self.lookup.get(str(company).strip().lower())
        if not name:
            raise ToolError(f"unknown company {company!r}: use one of the exact target names from task.md")
        if isinstance(fields, str):
            try:
                fields = json.loads(fields)
            except json.JSONDecodeError:
                raise ToolError("fields must be an object mapping attribute -> {value, source_file}")
        if not isinstance(fields, dict) or not fields:
            raise ToolError("fields must be a non-empty object mapping attribute -> {value, source_file}")
        clean, errors = {}, []
        for a, cell in fields.items():
            if a not in ATTRS:
                errors.append(f"unknown attribute {a!r} (allowed: {', '.join(ATTRS)})")
                continue
            if not isinstance(cell, dict):
                cell = {"value": cell}
            if "value" not in cell:
                errors.append(f"{a}: missing 'value'")
                continue
            v = cell["value"]
            src = str(cell.get("source_file") or cell.get("source") or "").strip()
            if isinstance(v, str) and v.strip().lower() == "unverified":
                clean[a] = {"value": "unverified"}
                continue
            if not src:
                errors.append(f"{a}: a source_file is required unless value is 'unverified'")
                continue
            rel = src.lstrip("./").lstrip("/")
            if not rel.startswith("corpus/"):
                rel = "corpus/" + rel
            p = (self.workdir / rel).resolve()
            if not p.is_file() or (self.workdir / "corpus").resolve() not in p.parents:
                errors.append(f"{a}: source_file {src!r} is not a file under corpus/")
                continue
            clean[a] = {"value": v, "source_file": rel}
        if errors and not clean:
            raise ToolError("; ".join(errors))
        with self._lock:
            self.rows.setdefault(name, {}).update(clean)
            self._write()
            prog = self._progress()
            missing = [a for a in ATTRS if a not in self.rows[name]]
        if self.log:
            self.log.emit("submit_row", agent=agent, company=name, fields=clean)
        if self.on_submit:
            self.on_submit(name, clean, agent)
        msg = f"saved {len(clean)} field(s) for {name}."
        if missing:
            msg += f" Still missing for {name}: {', '.join(missing)}."
        if errors:
            msg += " Rejected: " + "; ".join(errors)
        return msg + " Progress: " + prog

    def check_progress(self, agent=None):
        with self._lock:
            done = [f"{c} ({len(self.rows[c])}/6)" for c in self.companies if c in self.rows]
            missing = [c for c in self.companies if c not in self.rows]
            prog = self._progress()
        return (prog + "\nSubmitted: " + (", ".join(done) or "(none)") +
                "\nNot yet submitted: " + (", ".join(missing) or "(none)"))


FIELD = {"type": "object", "properties": {"value": {"description": "the value, or \"unverified\""},
                                          "source_file": {"type": "string", "description": "corpus/... path"}},
         "required": ["value"]}
CORPUS_SCHEMAS = {
    "list_files": _schema("list_files", "List files (with line counts and sizes) under a directory, e.g. 'corpus/errata'.",
                          {"path": {"type": "string"}}),
    "read_file": _schema("read_file", f"Read part of a file with line numbers. offset is the 1-based first line, "
                         f"limit the number of lines (default {READ_DEFAULT_LIMIT}, max {READ_MAX_LIMIT}).",
                         {"path": {"type": "string"}, "offset": {"type": "integer"}, "limit": {"type": "integer"}},
                         ["path"]),
    "grep": _schema("grep", "Regex search across all files under path (default: everything). Case-insensitive "
                    f"unless ignore_case=false. Returns file:line: text (max {GREP_MAX_HITS} hits).",
                    {"pattern": {"type": "string"}, "path": {"type": "string"}, "ignore_case": {"type": "boolean"}},
                    ["pattern"]),
}
SUBMIT_SCHEMAS = {
    "submit_row": _schema("submit_row", "Save (or update/merge) one company's row in submission.json. fields maps "
                          "attribute -> {\"value\": ..., \"source_file\": \"corpus/...\"}; use {\"value\": \"unverified\"} "
                          "for values not disclosed anywhere. Returns overall progress.",
                          {"company": {"type": "string"},
                           "fields": {"type": "object", "properties": {a: FIELD for a in ATTRS}}},
                          ["company", "fields"]),
    "check_progress": _schema("check_progress", "Show which target companies are submitted and which are missing.", {}),
}


def add_corpus_tools(tb, ws, sub=None, names=("list_files", "read_file", "grep")):
    for n in names:
        tb.add(CORPUS_SCHEMAS[n], getattr(ws, n))
    if sub is not None:
        tb.add(SUBMIT_SCHEMAS["submit_row"], sub.submit_row)
        tb.add(SUBMIT_SCHEMAS["check_progress"], sub.check_progress)
    return tb


def score(workdir, testbed=TESTBED):
    g = load_grader()
    truth = json.loads((Path(testbed) / "ground_truth.json").read_text())
    res = g.grade(g.load_submission(workdir), truth)
    return res
