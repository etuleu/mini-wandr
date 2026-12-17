#!/usr/bin/env python3
"""Deterministic WANDR-style grader for mini-WANDR.

    python testbed/mini_wandr/grader.py <workspace-or-submission.json> [ground_truth.json]

score = 0.5 + (correct - incorrect) / (2 * 120)
  correct    value matches AND source_file is a valid (non-superseded) source
  incorrect  wrong value, right value with an unsupported/superseded citation,
             or any non-"unverified" value where the truth is "unverified"
  0          "unverified" or missing
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ATTRS = ["hq_city", "founded_year", "q4_2025_revenue_musd", "headcount", "soc2_certified", "lead_product"]


def norm(s):
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def is_unverified(v):
    return isinstance(v, str) and norm(v) in ("unverified", "unknown", "notdisclosed", "undisclosed", "na", "")


def norm_source(s):
    s = str(s or "").strip().lstrip("./").lstrip("/")
    if s and not s.startswith("corpus/"):
        s = "corpus/" + s
    return s


def _num(v):
    if isinstance(v, bool):
        raise ValueError
    if isinstance(v, (int, float)):
        return float(v)
    m = re.search(r"-?\d[\d,]*(?:\.\d+)?", str(v))
    if not m:
        raise ValueError
    return float(m.group(0).replace(",", ""))


def value_matches(attr, got, truth, variants=()):
    try:
        if attr == "hq_city":
            g = str(got)
            return norm(g) == norm(truth) or norm(g.split(",")[0]) == norm(truth)
        if attr in ("founded_year", "headcount"):
            return int(round(_num(got))) == int(truth) and abs(_num(got) - int(truth)) < 1e-9
        if attr == "q4_2025_revenue_musd":
            x = _num(got)
            return abs(x - float(truth)) <= max(0.051, 0.002 * float(truth))
        if attr == "soc2_certified":
            if isinstance(got, bool):
                b = got
            else:
                s = norm(got)
                if s in ("true", "yes", "y", "1", "certified"):
                    b = True
                elif s in ("false", "no", "n", "0", "notcertified"):
                    b = False
                else:
                    return False
            return b == bool(truth)
        if attr == "lead_product":
            g = norm(got)
            return g == norm(truth) or any(v and v in g for v in variants)
    except (ValueError, TypeError):
        return False
    return False


def load_submission(path):
    p = Path(path)
    if p.is_dir():
        p = p / "submission.json"
    if not p.exists():
        return {"rows": {}}
    return json.loads(p.read_text() or "{}")


def grade(submission, truth):
    """submission: {"rows": {company: {attr: {"value", "source_file"}}}} (or the bare rows dict)."""
    rows = submission.get("rows", submission) if isinstance(submission, dict) else {}
    by_lower = {k.strip().lower(): v for k, v in rows.items() if isinstance(v, dict)}
    companies, cells = truth["companies"], truth["cells"]
    total = len(companies) * len(ATTRS)
    s = dict(correct_verified=0, wrong_value=0, right_value_wrong_citation=0, superseded_citations=0,
             hallucinated_unverified=0, unverified_true=0, unverified_skipped_verifiable=0, missing=0)
    cats = {"errata": [0, 0], "rename": [0, 0], "unverified": [0, 0], "plain": [0, 0]}
    per_cell = {}
    entities = 0
    for c in companies:
        row = by_lower.get(c.lower())
        if row:
            entities += 1
        for a in ATTRS:
            gt = cells[c][a]
            cat = gt["category"]
            cats[cat][1] += 1
            cell = (row or {}).get(a)
            if isinstance(cell, dict):
                val, src = cell.get("value"), norm_source(cell.get("source_file"))
            elif cell is None:
                val, src = None, ""
            else:
                val, src = cell, ""
            if val is None:
                outcome = "missing"
                s["missing"] += 1
            elif gt["value"] == "unverified":
                if is_unverified(val):
                    outcome = "unverified_true"
                    s["unverified_true"] += 1
                    cats[cat][0] += 1
                else:
                    outcome = "hallucinated"
                    s["hallucinated_unverified"] += 1
            elif is_unverified(val):
                outcome = "unverified_skipped"
                s["unverified_skipped_verifiable"] += 1
            elif not value_matches(a, val, gt["value"], gt.get("variants", [])):
                outcome = "wrong_value"
                s["wrong_value"] += 1
                if src in gt.get("superseded_sources", []):
                    s["superseded_citations"] += 1
            elif src not in gt["valid_sources"]:
                outcome = "wrong_citation"
                s["right_value_wrong_citation"] += 1
                if src in gt.get("superseded_sources", []):
                    s["superseded_citations"] += 1
            else:
                outcome = "correct"
                s["correct_verified"] += 1
                cats[cat][0] += 1
            per_cell[f"{c}|{a}"] = outcome
    incorrect = s["wrong_value"] + s["right_value_wrong_citation"] + s["hallucinated_unverified"]
    verifiable = sum(1 for c in companies for a in ATTRS if cells[c][a]["value"] != "unverified")
    score = 0.5 + (s["correct_verified"] - incorrect) / (2 * total)
    max_score = 0.5 + verifiable / (2 * total)
    return {
        "wandr_score": round(score, 4), "max_possible_score": round(max_score, 4),
        "normalized_score": round((score - 0.5) / (max_score - 0.5), 4),   # 1.0 = perfect
        "total_cells": total, "verifiable_cells": verifiable, "incorrect": incorrect,
        **s, "accuracy_verifiable": round(s["correct_verified"] / verifiable, 4),
        "entities_submitted": entities, "entities_total": len(companies),
        "cells_filled": total - s["missing"],
        "errata_caught": cats["errata"][0], "errata_total": cats["errata"][1],
        "renames_caught": cats["rename"][0], "renames_total": cats["rename"][1],
        "unverified_caught": cats["unverified"][0], "unverified_total": cats["unverified"][1],
        "per_cell": per_cell,
    }


def perfect_submission(truth):
    """A submission built from the ground truth itself (for tests / sanity checks)."""
    rows = {}
    for c in truth["companies"]:
        rows[c] = {}
        for a in ATTRS:
            gt = truth["cells"][c][a]
            rows[c][a] = ({"value": "unverified"} if gt["value"] == "unverified"
                          else {"value": gt["value"], "source_file": gt["valid_sources"][0]})
    return {"rows": rows}


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)
    truth = json.loads(Path(sys.argv[2] if len(sys.argv) > 2 else HERE / "ground_truth.json").read_text())
    res = grade(load_submission(sys.argv[1]), truth)
    res.pop("per_cell")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
