"""Offline checks for the mini-WANDR task: corpus, grader, submit_row, tools, and
scripted (no network) end-to-end runs of single / hierarchy / edge."""
import hashlib
import importlib.util
import json
import re
import threading
import time
from pathlib import Path

import pytest

from harness import wandr
from harness.agent import Budget
from harness.log import EventLog, read_events
from harness.runners import wandr_modes
from harness.runners.common import RunContext
from harness.tools import ToolError

ROOT = Path(__file__).resolve().parent.parent
TB = ROOT / "testbed" / "mini_wandr"
G = wandr.load_grader()


@pytest.fixture(scope="module")
def truth():
    wandr.ensure_corpus()
    return json.loads((TB / "ground_truth.json").read_text())


def _perfect(truth):
    return G.perfect_submission(truth)


def test_corpus_size_and_traps(truth):
    files = [p for p in (TB / "corpus").rglob("*") if p.is_file()]
    kb = sum(p.stat().st_size for p in files) / 1024
    assert 85 <= len(files) <= 100
    assert 450 <= kb <= 650
    dirs = {p.relative_to(TB / "corpus").parts[0] for p in files}
    assert {"filings", "press", "memos", "spreadsheets", "errata", "industry_notes", "archives"} <= dirs
    assert len(truth["companies"]) == 20
    cells = [c for row in truth["cells"].values() for c in row.values()]
    assert len(cells) == 120
    cats = [c["category"] for c in cells]
    assert cats.count("errata") == 6 and cats.count("rename") == 10 and cats.count("unverified") == 8
    for c in cells:
        if c["value"] == "unverified":
            assert not c["valid_sources"]
        else:
            assert c["valid_sources"] and not set(c["valid_sources"]) & set(c["superseded_sources"])
        if c["category"] == "errata":
            assert c["superseded_sources"] and c["superseded_value"] != c["value"]
    # facts for each company are spread over >= 3 files
    for row in truth["cells"].values():
        assert len({s for c in row.values() for s in c["valid_sources"] + c["superseded_sources"]}) >= 3


def test_rename_facts_only_under_old_name(truth):
    for company, old in truth["former_names"].items():
        for a, c in truth["cells"][company].items():
            if c["category"] == "rename":
                for s in c["valid_sources"]:
                    text = (TB / s).read_text()
                    assert old.lower() in text.lower() and company.lower() not in text.lower()


def test_generator_is_deterministic(tmp_path, truth):
    spec = importlib.util.spec_from_file_location("gen", TB / "generate_corpus.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main(tmp_path)
    digest = lambda root: hashlib.sha256(b"".join(
        str(p.relative_to(root)).encode() + p.read_bytes() for p in sorted(Path(root).rglob("*")) if p.is_file())).hexdigest()
    assert digest(tmp_path / "corpus") == digest(TB / "corpus")
    assert json.loads((tmp_path / "ground_truth.json").read_text()) == truth


def test_workspace_never_contains_ground_truth(tmp_path):
    wandr.prepare_workspace(tmp_path / "ws")
    names = {p.name for p in (tmp_path / "ws").rglob("*")}
    assert "task.md" in names and "ground_truth.json" not in names and "grader.py" not in names
    assert wandr.target_companies() == json.loads((TB / "ground_truth.json").read_text())["companies"]


def test_grader_exact_scores(truth):
    perfect = G.grade(_perfect(truth), truth)
    assert perfect["correct_verified"] == 112 and perfect["incorrect"] == 0
    assert perfect["wandr_score"] == round(0.5 + 112 / 240, 4) and perfect["normalized_score"] == 1.0
    assert perfect["errata_caught"] == 6 and perfect["renames_caught"] == 10 and perfect["unverified_true"] == 8
    empty = G.grade({"rows": {}}, truth)
    assert empty["wandr_score"] == 0.5 and empty["missing"] == 120 and empty["entities_submitted"] == 0

    # right value, but cited to the superseded file -> miscited (-1)
    sub = _perfect(truth)
    c = next(c for c, row in truth["cells"].items() if row["q4_2025_revenue_musd"]["category"] == "errata")
    gt = truth["cells"][c]["q4_2025_revenue_musd"]
    sub["rows"][c]["q4_2025_revenue_musd"] = {"value": gt["value"], "source_file": gt["superseded_sources"][0]}
    r = G.grade(sub, truth)
    assert r["right_value_wrong_citation"] == 1 and r["superseded_citations"] == 1 and r["errata_caught"] == 5
    assert r["wandr_score"] == round(0.5 + (111 - 1) / 240, 4)

    # superseded VALUE -> wrong value
    sub["rows"][c]["q4_2025_revenue_musd"] = {"value": gt["superseded_value"], "source_file": gt["superseded_sources"][0]}
    assert G.grade(sub, truth)["wrong_value"] == 1

    # hallucinated value for a genuinely unverified cell -> -1
    sub = _perfect(truth)
    c, a = next((c, a) for c, row in truth["cells"].items() for a, x in row.items() if x["value"] == "unverified")
    sub["rows"][c][a] = {"value": 1234, "source_file": "corpus/spreadsheets/headcount_tracker_2025.csv"}
    r = G.grade(sub, truth)
    assert r["hallucinated_unverified"] == 1 and r["wandr_score"] == round(0.5 + (112 - 1) / 240, 4)

    # "unverified" on a verifiable cell -> 0, counted as skipped
    sub = _perfect(truth)
    sub["rows"]["Arvenque Robotics"]["hq_city"] = {"value": "unverified"}
    r = G.grade(sub, truth)
    assert r["unverified_skipped_verifiable"] == 1 and r["wandr_score"] == round(0.5 + 111 / 240, 4)


def test_grader_value_formats():
    assert G.value_matches("q4_2025_revenue_musd", "$48.3M", 48.3)
    assert G.value_matches("q4_2025_revenue_musd", 48300 / 1000, 48.3)
    assert not G.value_matches("q4_2025_revenue_musd", 48300, 48.3)
    assert G.value_matches("headcount", "1,240", 1240) and not G.value_matches("headcount", 1241, 1240)
    assert G.value_matches("soc2_certified", "Yes", True) and not G.value_matches("soc2_certified", True, False)
    assert G.value_matches("hq_city", "Haifa, Israel", "Haifa")
    assert G.value_matches("lead_product", "Kestrel-7", "Kestrel-7 cobot arm", ["kestrel7"])


def test_submit_row_atomic_validates_and_merges(tmp_path, truth):
    wandr.prepare_workspace(tmp_path)
    sub = wandr.Submission(tmp_path, truth["companies"], EventLog(tmp_path / "e.jsonl"))
    perfect = _perfect(truth)["rows"]
    errs = []

    def go(c):
        try:
            for a, cell in perfect[c].items():          # many small merges per company, all at once
                sub.submit_row(c, {a: cell}, agent=c)
        except Exception as e:                           # pragma: no cover
            errs.append(e)
    ts = [threading.Thread(target=go, args=(c,)) for c in truth["companies"]]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not errs
    on_disk = json.loads((tmp_path / "submission.json").read_text())
    assert len(on_disk["rows"]) == 20 and all(len(r) == 6 for r in on_disk["rows"].values())
    assert G.grade(on_disk, truth)["normalized_score"] == 1.0
    assert "20/20 companies" in sub.check_progress()
    with pytest.raises(ToolError):
        sub.submit_row("Korrowind Marine", {"hq_city": {"value": "x", "source_file": "corpus/task.md"}})
    with pytest.raises(ToolError):
        sub.submit_row("Arvenque Robotics", {"hq_city": {"value": "x", "source_file": "corpus/nope.txt"}})
    with pytest.raises(ToolError):
        sub.submit_row("Arvenque Robotics", {"hq_city": {"value": "x", "source_file": "../ground_truth.json"}})
    out = sub.submit_row("arvenque robotics", {"headcount": {"value": "unverified"}, "bogus": 1})
    assert "Rejected" in out and on_disk["rows"]["Arvenque Robotics"]["hq_city"]


def test_corpus_tools_read_offset_limit_and_grep(tmp_path):
    wandr.prepare_workspace(tmp_path)
    ws = wandr.CorpusWorkspace(tmp_path, EventLog(tmp_path / "e.jsonl"))
    f = next(p for p in sorted((tmp_path / "corpus" / "filings").iterdir()))
    rel = str(f.relative_to(tmp_path))
    out = ws.read_file(rel, offset=3, limit=2)
    assert out.splitlines()[0].startswith("   3|") and "offset=5" in out
    assert len(ws.read_file(rel, limit=10000)) <= wandr.READ_MAX_CHARS + 200
    assert "corpus/errata/" in ws.grep("supersedes")
    assert ws.grep("KORROWIND", path="corpus/filings") != "(no matches)"
    assert "corpus/errata/" in ws.list_files("corpus/errata")
    with pytest.raises(ToolError):
        ws.read_file("../../etc/passwd")


# ---- scripted end-to-end runs (no network) ---------------------------------------------------
def _call(i, name, args):
    return {"id": f"c{i}", "function": {"name": name, "arguments": json.dumps(args)}}


class ScriptedResearchLLM:
    """Submits perfect rows straight from the ground truth, following each mode's protocol."""

    def __init__(self, truth):
        self.truth = truth
        self.perfect = G.perfect_submission(truth)["rows"]
        self.usage = type("U", (), {"total_tokens": 0, "as_dict": lambda s: {"llm_calls": 0, "total_tokens": 0,
                                                                         "prompt_tokens": 0, "completion_tokens": 0,
                                                                         "cost_usd": 0}})()
        self.lock = threading.Lock()

    def chat(self, messages, tools=None, agent="agent"):
        names = [t["function"]["name"] for t in tools]
        n_assist = sum(1 for m in messages if m["role"] == "assistant")
        done = {"role": "assistant", "content": "done"}
        if agent == "solo":
            if n_assist:
                return done
            return {"role": "assistant", "content": "", "tool_calls": [
                _call(i, "submit_row", {"company": c, "fields": f}) for i, (c, f) in enumerate(self.perfect.items())]}
        if agent == "manager":
            if n_assist:
                return done
            cs = list(self.perfect)
            return {"role": "assistant", "content": "", "tool_calls": [_call(0, "delegate", {"subtasks": [
                {"task": "research", "companies": ", ".join(cs[:10])},
                {"task": "research", "companies": ", ".join(cs[10:])}]})]}
        if agent.startswith("worker"):
            if n_assist:
                return done
            user = messages[1]["content"]
            cs = [c.strip() for c in user.rsplit("Companies:", 1)[1].split(",")]
            return {"role": "assistant", "content": "", "tool_calls": [
                _call(i, "submit_row", {"company": c, "fields": self.perfect[c]}) for i, c in enumerate(cs)]}
        # edge peer
        assert "send_message" in names and "claim" in names
        if n_assist == 0:
            opened = re.findall(r"- (E\d\d) \(company[^\n]*?\): Research (.+?): all 6", messages[1]["content"])
            opened = [(i, c) for i, c in opened]
            if not opened:
                return done
            k = int(agent.split("-")[1]) - 1
            iid, c = opened[k % len(opened)]
            return {"role": "assistant", "content": "", "tool_calls": [_call(0, "claim", {"item_id": iid})]}
        last = messages[-1]["content"]
        if n_assist == 1:
            if not last.startswith("claimed"):
                return done
            iid = re.match(r"claimed (E\d\d)", last).group(1)
            c = self.truth["companies"][int(iid[1:]) - 1]
            time.sleep(0.05)
            return {"role": "assistant", "content": "", "tool_calls": [
                _call(1, "submit_row", {"company": c, "fields": self.perfect[c]}),
                _call(2, "send_message", {"receivers": ["all"], "text": f"{c} done"}),
                _call(3, "resolve", {"item_id": iid})]}
        return done


def _ctx(tmp_path, truth, llm, agents=3):
    work = tmp_path / "workspace"
    wandr.prepare_workspace(work)
    log = EventLog(tmp_path / "events.jsonl")
    budget = Budget(llm.usage, 10 ** 9, 120, time.time())
    sub = wandr.Submission(work, truth["companies"], log)
    return RunContext(workdir=str(work), rundir=str(tmp_path), llm=llm, log=log, budget=budget,
                      workspace=wandr.CorpusWorkspace(work, log), agents=agents, max_turns=20,
                      task="mini_wandr", submission=sub)


@pytest.mark.parametrize("mode", ["single", "hierarchy", "edge"])
def test_scripted_run_each_mode(tmp_path, truth, mode):
    ctx = _ctx(tmp_path, truth, ScriptedResearchLLM(truth))
    t0 = time.time()
    kw = {"poll": 0.1} if mode == "edge" else {}
    out = wandr_modes.RUNNERS[mode](ctx, **kw)
    assert time.time() - t0 < 60
    r = wandr.score(ctx.workdir)
    assert r["normalized_score"] == 1.0 and r["entities_submitted"] == 20
    if mode == "edge":
        assert out["stop_reason"] == "all companies submitted"
        assert out["board"]["items_seeded"] == 20 and out["board"]["items_open"] == 0
        ev = read_events(tmp_path / "events.jsonl")
        assert any(e["type"] == "peer_message" for e in ev)
        assert (Path(ctx.workdir) / ".peer_transcripts" / "edge-1.jsonl").exists()
        board = json.loads((tmp_path / "board.json").read_text())
        assert sorted(i["id"] for i in board["items"]) == [f"E{i:02d}" for i in range(1, 21)]
    if mode == "hierarchy":
        assert out["delegations"] == 2
