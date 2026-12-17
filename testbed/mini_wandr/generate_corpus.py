#!/usr/bin/env python3
"""Deterministic generator for the local mini-WANDR corpus.

    python testbed/mini_wandr/generate_corpus.py      # writes corpus/, task.md, ground_truth.json

20 fictional robotics / hardware / semiconductor companies x 6 attributes = 120 cells.
Everything is driven by one seeded random.Random, so the output is byte-identical
on every run. Every time a document states a fact the generator records it:
  cite(company, attr, path)   -> path states the CURRENT value (a valid source)
  stale(company, attr, path)  -> path states a superseded / older value
so ground_truth.json is exact by construction.

Traps:
  errata      6 cells: a filing / spreadsheet states one figure, a later correction
              in errata/ or memos/ supersedes it (citing the original = wrong)
  renames     5 companies (10 cells): facts live only in files using the OLD name
  unverified  8 cells: not stated for FY2025 anywhere (or explicitly undisclosed)
  decoys      look-alike companies (Korrowind Marine, Arvenk Robotics, ...), 2023/2024
              archives, Q3-2025 / Q4-2024 / FY figures, revenue in USD thousands, mid-year
              headcount rows, relocated HQs.
"""
import csv
import io
import json
import random
import re
import shutil
from pathlib import Path

SEED = 20261217
HERE = Path(__file__).resolve().parent
ATTRS = ["hq_city", "founded_year", "q4_2025_revenue_musd", "headcount", "soc2_certified", "lead_product"]

COMPANIES = [
    "Arvenque Robotics", "Tessaline Microdevices", "Korrowind Automation", "Quillmere Semiconductor",
    "Vossenkar Dynamics", "Halcyra Motion Systems", "Nimbrel Photonics", "Oskaveth Machines",
    "Prendalix Sensors", "Ruvenna Systems", "Selquor Robotics", "Thrennic Hardware",
    "Ulvaris Silicon", "Wendrake Industrial", "Yorvessa Labs", "Zephrine Actuators",
    "Cadmoral Devices", "Delvantis Fabrication", "Ferrowisp Robotics", "Gantrelle Microsystems",
]
RENAMES = {"Ruvenna Systems": "Ostrakon Motion", "Selquor Robotics": "Bluefen Automata",
           "Ulvaris Silicon": "Carnath Semiconductor", "Yorvessa Labs": "Mireweld Labs",
           "Gantrelle Microsystems": "Pellmont Devices"}
# attr -> old-name carrier: OS old-name security-matrix row, OR old-name revenue-survey row,
#                           OF old-name results filing,     OM old-name memo
RENAME_ATTRS = {
    "Ruvenna Systems": {"soc2_certified": "OS", "q4_2025_revenue_musd": "OR"},
    "Selquor Robotics": {"headcount": "OF", "lead_product": "OM"},
    "Ulvaris Silicon": {"q4_2025_revenue_musd": "OF", "soc2_certified": "OM"},
    "Yorvessa Labs": {"soc2_certified": "OS", "headcount": "OM"},
    "Gantrelle Microsystems": {"lead_product": "OM", "q4_2025_revenue_musd": "OM"},
}
# company -> (attr, carrier holding the superseded figure, correcting document)
ERRATA = {
    "Korrowind Automation": ("q4_2025_revenue_musd", "F", "errata/korrowind_automation_q4_2025_restatement.txt"),
    "Nimbrel Photonics": ("q4_2025_revenue_musd", "R", "errata/revenue_survey_q4_2025_corrections.txt"),
    "Delvantis Fabrication": ("q4_2025_revenue_musd", "R", "errata/revenue_survey_q4_2025_corrections.txt"),
    "Thrennic Hardware": ("q4_2025_revenue_musd", "F", "memos/thrennic_cfo_restatement_thread.txt"),
    "Prendalix Sensors": ("headcount", "H", "errata/headcount_tracker_2025_erratum.txt"),
    "Wendrake Industrial": ("headcount", "F", "memos/wendrake_hr_headcount_correction.txt"),
}
UNVERIFIED = {("Halcyra Motion Systems", "headcount"), ("Zephrine Actuators", "headcount"),
              ("Ferrowisp Robotics", "headcount"), ("Cadmoral Devices", "q4_2025_revenue_musd"),
              ("Oskaveth Machines", "q4_2025_revenue_musd"), ("Tessaline Microdevices", "soc2_certified"),
              ("Vossenkar Dynamics", "soc2_certified"), ("Quillmere Semiconductor", "founded_year")}
FILERS = ["Arvenque Robotics", "Korrowind Automation", "Quillmere Semiconductor", "Vossenkar Dynamics",
          "Halcyra Motion Systems", "Oskaveth Machines", "Ruvenna Systems", "Thrennic Hardware",
          "Wendrake Industrial", "Zephrine Actuators", "Cadmoral Devices", "Ferrowisp Robotics",
          "Tessaline Microdevices", "Delvantis Fabrication"]
RELOCATED = {"Arvenque Robotics": "Oulu", "Zephrine Actuators": "Brno"}   # company -> 2024 HQ
DECOYS = ["Korrowind Marine", "Arvenk Robotics", "Tessalyne Micro", "Nimbrel Optics Holdings",
          "Selquor Capital", "Halcyra Biotech", "Prendal Sensorik", "Gantry Microsystems"]

CITIES = ["Austin", "Pittsburgh", "Boston", "San Jose", "Raleigh", "Denver", "Portland", "Toronto",
          "Montreal", "Munich", "Stuttgart", "Eindhoven", "Grenoble", "Zurich", "Lyon", "Turin",
          "Gothenburg", "Tampere", "Cambridge", "Bristol", "Dublin", "Haifa", "Hsinchu", "Taichung",
          "Osaka", "Nagoya", "Daejeon", "Busan", "Bangalore", "Singapore", "Melbourne", "Auckland",
          "Krakow", "Tallinn", "Vancouver", "Ann Arbor", "Leuven", "Aarhus", "Bilbao", "Kyoto"]
PRODUCT_NAMES = ["Kestrel", "Marlin", "Otter", "Talon", "Heron", "Lynx", "Vireo", "Corvid", "Pika", "Tern",
                 "Wren", "Gecko", "Ibis", "Saker", "Quoll", "Numbat", "Merlin", "Fennec", "Caracal", "Osprey",
                 "Jacana", "Bittern", "Dunlin", "Petrel", "Shrike", "Avocet", "Grebe", "Plover", "Godwit",
                 "Sika", "Tahr", "Serow", "Dhole", "Margay", "Oncilla", "Kinkajou", "Tayra", "Olingo"]
PRODUCT_TYPES = ["cobot arm", "autonomous mobile robot", "adaptive gripper", "edge AI SoC", "solid-state lidar",
                 "harmonic actuator", "machine-vision module", "motion controller", "radiation-hardened FPGA",
                 "MEMS IMU", "wafer-handling robot", "servo drive", "time-of-flight sensor", "power-management IC"]
SECTORS = [("Warehouse and Logistics Robotics", "intralogistics"),
           ("Industrial Automation and Motion Control", "factory automation"),
           ("Semiconductors for Robotics and Edge AI", "edge silicon"),
           ("Sensing, Perception and Photonics", "perception hardware"),
           ("Precision Hardware and Advanced Fabrication", "precision manufacturing")]


def slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def core(product):
    """'Kestrel-7 cobot arm' -> 'kestrel7' (what the grader matches on)."""
    return re.sub(r"[^a-z0-9]", "", product.split(" ")[0].lower())


class Gen:
    def __init__(self):
        self.r = random.Random(SEED)
        self.files = {}                      # rel path (under corpus/) -> text
        self.valid = {c: {a: set() for a in ATTRS} for c in COMPANIES}
        self.stale_src = {c: {a: set() for a in ATTRS} for c in COMPANIES}
        self.stale_val = {}
        self.truth = {}
        self.extra = {}

    # ---- registry ------------------------------------------------------------------
    def cite(self, c, a, path):
        assert (c, a) not in UNVERIFIED, (c, a, path)
        self.valid[c][a].add("corpus/" + path)

    def stale(self, c, a, path, value):
        self.stale_src[c][a].add("corpus/" + path)
        self.stale_val[(c, a)] = value

    def add(self, path, text):
        assert path not in self.files, path
        self.files[path] = text.rstrip() + "\n"

    # ---- filler prose ----------------------------------------------------------------
    FILL = [
        "Order intake in the {seg} segment was uneven through the period, with {pct}% of bookings concentrated in the final six weeks.",
        "Management reiterated that component lead times for {part} have normalised, although spot pricing remained roughly {pct}% above pre-2022 levels.",
        "Several integrators noted that customers now ask for {feat} as a baseline requirement rather than an optional add-on.",
        "The regulatory picture in {region} continues to evolve, and procurement teams are budgeting extra time for {cert} paperwork.",
        "Channel checks suggest inventory at distributors fell by roughly {pct}% quarter over quarter, which should support pricing into the next cycle.",
        "Gross margin commentary was cautious: freight, {part} costs and warranty reserves all moved against suppliers in the second half.",
        "Analysts we spoke with expect consolidation, arguing that sub-scale vendors in {seg} will struggle to fund the next generation of {feat}.",
        "Pilot deployments in {region} have moved faster than expected, though most remain below {pct} units per site.",
        "Customer surveys continue to rank uptime, service coverage and {feat} ahead of list price when shortlisting vendors.",
        "The working-capital cycle lengthened modestly as larger customers pushed payment terms out to {days} days.",
        "Engineering teams across the sector report that firmware validation, not hardware, is now the gating item for {feat}.",
        "We caution readers that figures quoted from trade-show conversations are indicative only and were not independently verified.",
        "Pricing for {part} softened late in the year, and several buyers used the window to lock in twelve-month supply agreements.",
        "Interest from {region} logistics operators picked up after two large retailers published automation targets for 2027.",
        "A recurring theme in interviews was the shortage of field-service technicians, with some vendors quoting {days}-day response times.",
        "Insurance underwriters have begun to request {cert} evidence before quoting product-liability cover for autonomous equipment.",
        "Capital expenditure plans for {year} point to continued investment in test automation and reliability labs.",
        "Several vendors restructured their reseller agreements, shifting from volume rebates to service-level incentives.",
        "Energy costs in {region} remained a drag on fabrication-heavy suppliers, adding an estimated {pct}% to unit cost.",
        "Open-source tooling around {feat} matured noticeably, lowering the integration burden for small manufacturers.",
        "Trade-compliance reviews delayed a number of cross-border shipments, mostly involving {part}.",
        "The share of revenue from recurring software and service contracts rose for most vendors, typically to between {pct}% and {pct2}%.",
        "Sell-side estimates for {year} were trimmed slightly after mixed guidance from two large incumbents.",
        "Customer concentration remains a risk; for many smaller vendors the top three accounts exceed {pct}% of sales.",
        "Standards bodies are expected to publish revised safety guidance for {feat} before the end of {year}.",
    ]
    VOC = {"seg": ["intralogistics", "semiconductor capital equipment", "collaborative robotics", "machine vision",
                   "motion control", "edge inference", "precision optics", "contract fabrication"],
           "part": ["harmonic reducers", "image sensors", "power semiconductors", "rare-earth magnets", "FPGAs",
                    "lidar emitters", "encoders", "DRAM", "bearings", "PCB substrates"],
           "feat": ["fleet orchestration", "safety-rated speed monitoring", "on-device inference", "remote diagnostics",
                    "functional-safety certification", "over-the-air updates", "vision-guided picking",
                    "predictive maintenance", "digital-twin simulation"],
           "region": ["the EU", "North America", "Japan", "South Korea", "Southeast Asia", "the Nordics", "the UK",
                      "Germany", "Taiwan", "India"],
           "cert": ["CE marking", "ISO 13849", "IEC 61508", "UL 3300", "ISO 10218", "export-control"],
           "year": ["2026", "2027"]}

    def sentence(self):
        t = self.r.choice(self.FILL)
        r = self.r
        return t.format(seg=r.choice(self.VOC["seg"]), part=r.choice(self.VOC["part"]),
                        feat=r.choice(self.VOC["feat"]), region=r.choice(self.VOC["region"]),
                        cert=r.choice(self.VOC["cert"]), year=r.choice(self.VOC["year"]),
                        pct=r.randint(4, 38), pct2=r.randint(40, 65), days=r.choice([45, 60, 75, 90, 120]))

    def para(self, n=None):
        return " ".join(self.sentence() for _ in range(n or self.r.randint(4, 7)))

    def pad(self, parts, target, heading=None):
        """Append filler paragraphs until the document reaches ~target bytes."""
        heads = heading or ["Market context", "Operating environment", "Additional commentary", "Outlook",
                            "Risk discussion", "Supply chain", "Customer dynamics", "Notes"]
        while sum(len(p) + 2 for p in parts) < target:
            if self.r.random() < 0.3:
                parts.append("## " + self.r.choice(heads))
            parts.append(self.para())
        return "\n\n".join(parts)

    # ---- truth + plan ----------------------------------------------------------------------
    def make_truth(self):
        r = self.r
        cities = r.sample([c for c in CITIES if c not in RELOCATED.values()], len(COMPANIES))
        names = r.sample(PRODUCT_NAMES, len(PRODUCT_NAMES))
        for i, c in enumerate(COMPANIES):
            prod = f"{names[i]}-{r.randint(2, 9)} {r.choice(PRODUCT_TYPES)}"
            self.truth[c] = {"hq_city": cities[i], "founded_year": r.randint(1996, 2020),
                             "q4_2025_revenue_musd": round(r.uniform(6, 380), 1),
                             "headcount": r.randint(45, 3800), "soc2_certified": r.random() < 0.6,
                             "lead_product": prod}
            self.extra[c] = {"legacy_product": f"{names[20 + i % 18]}-{r.randint(1, 3)} {r.choice(PRODUCT_TYPES)}",
                             "satellite": r.choice([x for x in CITIES if x != cities[i]])}
        carriers = {"hq_city": ["L", "F", "M"], "founded_year": ["L", "F"],
                    "q4_2025_revenue_musd": ["F", "R", "M"], "headcount": ["F", "H", "M"],
                    "soc2_certified": ["S", "Q", "M"], "lead_product": ["L", "P", "M"]}
        self.plan = {}
        for c in COMPANIES:
            p = {}
            for a in ATTRS:
                if (c, a) in UNVERIFIED:
                    p[a] = []
                    continue
                if c in RENAME_ATTRS and a in RENAME_ATTRS[c]:
                    p[a] = [RENAME_ATTRS[c][a]]
                    continue
                if c in ERRATA and ERRATA[c][0] == a:
                    p[a] = []          # handled by the errata builders only
                    continue
                opts = [x for x in carriers[a] if x != "F" or c in FILERS]
                if a == "soc2_certified" and not self.truth[c][a]:
                    opts = [x for x in opts if x != "Q"]
                first = r.choice(opts)
                chosen = [first]
                rest = [x for x in opts if x != first]
                if rest and r.random() < 0.35:
                    chosen.append(r.choice(rest))
                p[a] = chosen
            docs = lambda: {x for v in p.values() for x in v}
            tries = 0
            while len(docs()) < 3 and tries < 50:
                tries += 1
                a = r.choice([a for a in ATTRS if p[a] and len(p[a]) == 1 and not (c in RENAME_ATTRS and a in RENAME_ATTRS[c])])
                opts = [x for x in carriers[a] if (x != "F" or c in FILERS) and x not in p[a]
                        and not (a == "soc2_certified" and x == "Q" and not self.truth[c][a])]
                if opts:
                    p[a].append(r.choice(opts))
            self.plan[c] = p

    def has(self, c, a, carrier):
        return carrier in self.plan[c][a]

    # ---- value renderers -----------------------------------------------------------------
    def rev_text(self, v, style=None):
        style = style or self.r.choice(["m", "m", "k"])
        if style == "k":
            return "$" + f"{v * 1000:,.0f} thousand"
        return "$" + f"{v:.1f} million"

    # ---- builders --------------------------------------------------------------------------
    def build_landscapes(self):
        r = self.r
        order = COMPANIES[:]
        r.shuffle(order)
        groups = [order[i * 4:(i + 1) * 4] for i in range(5)]
        decoys = DECOYS[:]
        for gi, (group, (title, seg)) in enumerate(zip(groups, SECTORS)):
            path = f"industry_notes/{slug(title)}_landscape_jan2026.md"
            parts = [f"# Sector Landscape: {title}", "Prepared by Lindqvist & Okafor Research - January 2026 edition",
                     "Coverage universe, competitive positioning and operating notes for private and listed "
                     f"vendors in {seg}. Figures are as reported by the companies or gathered in management meetings.",
                     self.para(), self.para()]
            for c in group:
                t, x = self.truth[c], self.extra[c]
                parts.append(f"## {c}")
                s = []
                if self.has(c, "hq_city", "L"):
                    if c in RELOCATED:
                        s.append(f"{c} moved its headquarters from {RELOCATED[c]} to {t['hq_city']} in mid-2025, "
                                 f"keeping a small office in {RELOCATED[c]}.")
                    else:
                        s.append(f"{c} is headquartered in {t['hq_city']}, with a satellite engineering office in {x['satellite']}.")
                    self.cite(c, "hq_city", path)
                else:
                    s.append(f"{c} runs an applications lab in {x['satellite']} for customer trials.")
                if self.has(c, "founded_year", "L"):
                    s.append(f"The company was founded in {t['founded_year']} and has been venture-backed through most of its history.")
                    self.cite(c, "founded_year", path)
                if self.has(c, "lead_product", "L"):
                    s.append(f"Its lead product is the {t['lead_product']}; the older {x['legacy_product']} is now sold only as a spare-parts line.")
                    self.cite(c, "lead_product", path)
                else:
                    s.append(f"The company still supports the {x['legacy_product']}, a legacy line it no longer actively markets.")
                s.append(self.para(3))
                parts.append(" ".join(s))
                parts.append(self.para())
            d = decoys[gi]
            dc = r.choice(CITIES)
            parts.append(f"## {d}")
            parts.append(f"{d} (not to be confused with similarly named vendors) is headquartered in {dc}, was founded in "
                         f"{r.randint(1990, 2018)}, employs about {r.randint(80, 4000):,} people and reported Q4 2025 revenue of "
                         f"{self.rev_text(round(r.uniform(5, 300), 1), 'm')}. Its lead product is the "
                         f"{r.choice(PRODUCT_NAMES)}-{r.randint(2, 9)} {r.choice(PRODUCT_TYPES)}. " + self.para(3))
            self.add(path, self.pad(parts, r.randint(13000, 16000)))
        for title in ["Macro outlook for robotics capex 2026", "Component supply-chain tracker Q4 2025"]:
            parts = [f"# {title}", "Lindqvist & Okafor Research", self.para(), self.para()]
            self.add(f"industry_notes/{slug(title)}.md", self.pad(parts, r.randint(9000, 12000)))

    def build_filings(self):
        r = self.r
        for c in FILERS:
            t, x = self.truth[c], self.extra[c]
            path = f"filings/{slug(c)}_annual_report_fy2025.txt"
            p = ["ANNUAL REPORT - FISCAL YEAR ENDED DECEMBER 31, 2025", f"{c.upper()}",
                 "Filed: 2026-02-03", "", "PART I - BUSINESS", ""]
            ov = [f"{c} (the \"Company\") designs and sells robotics and hardware products to industrial customers."]
            if self.has(c, "hq_city", "F"):
                if c in RELOCATED:
                    ov.append(f"In 2025 we relocated our principal executive offices from {RELOCATED[c]} to {t['hq_city']}.")
                else:
                    ov.append(f"Our principal executive offices are located in {t['hq_city']}.")
                self.cite(c, "hq_city", path)
            if self.has(c, "founded_year", "F"):
                ov.append(f"The Company was incorporated in {t['founded_year']}.")
                self.cite(c, "founded_year", path)
            ov.append(f"We also operate an engineering site in {x['satellite']}.")
            p.append(" ".join(ov))
            p.append(self.para())
            p.append("Products. " + f"Our portfolio includes the {x['legacy_product']} (legacy) and related service contracts. " + self.para(3))
            p.append("PART II - WORKFORCE")
            if (c, "headcount") in UNVERIFIED:
                p.append("The Company does not publicly disclose its employee headcount. " + self.para(2))
            elif c in ERRATA and ERRATA[c][0] == "headcount":
                wrong = int(t["headcount"] * r.uniform(1.12, 1.3))
                p.append(f"As of December 31, 2025, we had {wrong:,} full-time employees. " + self.para(2))
                self.stale(c, "headcount", path, wrong)
            elif self.has(c, "headcount", "F"):
                contractors = r.randint(10, 400)
                p.append(f"As of December 31, 2025, we had {t['headcount']:,} full-time employees and approximately "
                         f"{contractors} contractors. We target roughly {int(t['headcount'] * 1.4):,} employees by 2027. " + self.para(2))
                self.cite(c, "headcount", path)
            else:
                p.append("Workforce figures are discussed in our quarterly investor materials. " + self.para(2))
            p.append("PART III - SELECTED FINANCIAL DATA")
            rev = t["q4_2025_revenue_musd"]
            style = r.choice(["m", "m", "k"])
            if (c, "q4_2025_revenue_musd") in UNVERIFIED:
                p.append("As a privately held company, we do not report quarterly revenue publicly. Full-year results "
                         "were in line with our internal plan. " + self.para(2))
            else:
                q3 = round(rev * r.uniform(0.82, 0.97), 1)
                q4_24 = round(rev * r.uniform(0.7, 0.92), 1)
                fy = round(rev + q3 + rev * 0.9 + rev * 0.85, 1)
                if c in ERRATA and ERRATA[c][0] == "q4_2025_revenue_musd":
                    shown = round(rev * r.uniform(1.09, 1.22), 1)
                    self.stale(c, "q4_2025_revenue_musd", path, shown)
                    say = True
                elif self.has(c, "q4_2025_revenue_musd", "F"):
                    shown = rev
                    self.cite(c, "q4_2025_revenue_musd", path)
                    say = True
                else:
                    say = False
                if say:
                    p.append(f"Revenue for the fourth quarter of 2025 was {self.rev_text(shown, style)}, compared with "
                             f"{self.rev_text(q4_24, style)} in the fourth quarter of 2024 and {self.rev_text(q3, style)} in "
                             f"the third quarter of 2025. Full-year 2025 revenue was {self.rev_text(fy, style)}. " + self.para(2))
                else:
                    p.append(f"Full-year 2025 revenue was {self.rev_text(fy, style)}; quarterly detail is provided in our "
                             "supplemental investor materials. " + self.para(2))
            p.append("PART IV - RISK FACTORS")
            self.add(path, self.pad(p, r.randint(8500, 11500), ["Risk factors", "Liquidity", "Legal proceedings",
                                                                 "Controls and procedures", "Customers", "Competition"]))
        for c, attrs in RENAME_ATTRS.items():
            if "OF" not in attrs.values():
                continue
            old, t = RENAMES[c], self.truth[c]
            path = f"filings/{slug(old)}_q4_2025_results.txt"
            p = [f"{old.upper()} - FOURTH QUARTER AND FULL YEAR 2025 RESULTS", "Released: 2026-01-20", "", self.para()]
            if attrs.get("headcount") == "OF":
                p.append(f"Headcount: {old} ended 2025 with {t['headcount']:,} full-time employees.")
                self.cite(c, "headcount", path)
            if attrs.get("q4_2025_revenue_musd") == "OF":
                p.append(f"{old} Q4 2025 revenue: {self.rev_text(t['q4_2025_revenue_musd'], 'm')} (Q3 2025: "
                         f"{self.rev_text(round(t['q4_2025_revenue_musd'] * 0.9, 1), 'm')}).")
                self.cite(c, "q4_2025_revenue_musd", path)
            self.add(path, self.pad(p, r.randint(5000, 7000)))
        for d in ["Korrowind Marine", "Nimbrel Optics Holdings"]:
            path = f"filings/{slug(d)}_annual_report_fy2025.txt"
            p = ["ANNUAL REPORT - FISCAL YEAR ENDED DECEMBER 31, 2025", d.upper(), "Filed: 2026-02-10", "",
                 f"{d} is headquartered in {r.choice(CITIES)} and was incorporated in {r.randint(1985, 2015)}. "
                 f"As of December 31, 2025, we had {r.randint(100, 5000):,} full-time employees. Revenue for the fourth "
                 f"quarter of 2025 was {self.rev_text(round(r.uniform(10, 300), 1))}. We hold a SOC 2 Type II report.", self.para()]
            self.add(path, self.pad(p, r.randint(7000, 9000)))

    def build_spreadsheets(self):
        r = self.r
        rows = []
        for c in COMPANIES:
            t = self.truth[c]
            if c in ERRATA and ERRATA[c][:2] == ("q4_2025_revenue_musd", "R"):
                wrong = round(t["q4_2025_revenue_musd"] * r.uniform(0.78, 0.9), 1)
                rows.append([c, "Q4 2025", f"{wrong * 1000:.0f}", "company-reported"])
                self.stale(c, "q4_2025_revenue_musd", "spreadsheets/q4_2025_revenue_survey.csv", wrong)
            elif self.has(c, "q4_2025_revenue_musd", "R"):
                rows.append([c, "Q4 2025", f"{t['q4_2025_revenue_musd'] * 1000:.0f}", "company-reported"])
                self.cite(c, "q4_2025_revenue_musd", "spreadsheets/q4_2025_revenue_survey.csv")
            elif c in RENAME_ATTRS and RENAME_ATTRS[c].get("q4_2025_revenue_musd") == "OR":
                rows.append([RENAMES[c], "Q4 2025", f"{t['q4_2025_revenue_musd'] * 1000:.0f}", "company-reported"])
                self.cite(c, "q4_2025_revenue_musd", "spreadsheets/q4_2025_revenue_survey.csv")
            if (c, "q4_2025_revenue_musd") not in UNVERIFIED and r.random() < 0.4:
                rows.append([c, "Q3 2025", f"{t['q4_2025_revenue_musd'] * r.uniform(0.8, 0.95) * 1000:.0f}", "company-reported"])
        for d in DECOYS[:5]:
            rows.append([d, "Q4 2025", f"{r.uniform(5, 300) * 1000:.0f}", "estimate"])
        r.shuffle(rows)
        self.add("spreadsheets/q4_2025_revenue_survey.csv",
                 self.csv(["company", "fiscal_period", "revenue_usd_thousands", "basis"], rows))
        rows = []
        for c in COMPANIES:
            t = self.truth[c]
            if c in ERRATA and ERRATA[c][:2] == ("headcount", "H"):
                wrong = int(t["headcount"] * r.uniform(0.7, 0.85))
                rows.append([c, "2025-12-31", str(wrong), ""])
                self.stale(c, "headcount", "spreadsheets/headcount_tracker_2025.csv", wrong)
            elif self.has(c, "headcount", "H"):
                rows.append([c, "2025-12-31", str(t["headcount"]), "FTE"])
                self.cite(c, "headcount", "spreadsheets/headcount_tracker_2025.csv")
            else:
                continue
            rows.append([c, "2025-06-30", str(int(t["headcount"] * r.uniform(0.85, 0.97))), "FTE (mid-year)"])
        for d in DECOYS[3:]:
            rows.append([d, "2025-12-31", str(r.randint(60, 3000)), "FTE"])
        r.shuffle(rows)
        self.add("spreadsheets/headcount_tracker_2025.csv",
                 self.csv(["company", "as_of", "full_time_employees", "notes"], rows))
        rows = []
        for c in COMPANIES:
            t = self.truth[c]
            name = None
            if self.has(c, "soc2_certified", "S"):
                name = c
            elif c in RENAME_ATTRS and RENAME_ATTRS[c].get("soc2_certified") == "OS":
                name = RENAMES[c]
            if name:
                rows.append([name, "Yes" if t["soc2_certified"] else "No", r.choice(["Yes", "No", "In progress"]),
                             f"2025-{r.randint(3, 12):02d}-{r.randint(1, 28):02d}" if t["soc2_certified"] else "",
                             r.choice(["", "", "bridge letter on file", "pen test 2025"])])
                self.cite(c, "soc2_certified", "spreadsheets/vendor_security_matrix_2025.csv")
        for d in DECOYS:
            rows.append([d, r.choice(["Yes", "No"]), r.choice(["Yes", "No"]), "", "not an approved vendor"])
        r.shuffle(rows)
        self.add("spreadsheets/vendor_security_matrix_2025.csv",
                 self.csv(["vendor", "soc2_type_ii", "iso_27001", "soc2_report_date", "notes"], rows))
        rows = [[f"{r.choice(DECOYS + ['Brightloom Tools', 'Castellan Gear', 'Ostra Pumps'])}", r.choice(CITIES),
                 f"Hall {r.randint(1, 9)}", f"B{r.randint(100, 999)}"] for _ in range(60)]
        self.add("spreadsheets/automatica_2025_exhibitors.csv", self.csv(["exhibitor", "city", "hall", "booth"], rows))
        rows = [[f"SUP-{1000 + i}", r.choice(["Brightloom Tools", "Castellan Gear", "Ostra Pumps", "Vantrel Castings",
                                               "Medrow Plastics"] + DECOYS), r.choice(self.VOC["part"]),
                 f"{r.uniform(1, 900):.2f}", r.choice(["2024-03", "2024-07", "2024-11"])] for i in range(90)]
        self.add("spreadsheets/supplier_price_list_2024.csv", self.csv(["sku", "supplier", "part", "unit_price_usd", "period"], rows))

    def csv(self, header, rows):
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)
        return buf.getvalue()

    def build_press(self):
        r = self.r
        for c in COMPANIES:
            t, x = self.truth[c], self.extra[c]
            if self.has(c, "lead_product", "P"):
                path = f"press/{slug(c)}_{core(t['lead_product'])}_launch.md"
                p = [f"# {c} makes the {t['lead_product']} its lead product",
                     f"*Press release - {r.choice(['2025-09', '2025-10', '2025-11'])}-{r.randint(1, 28):02d}*",
                     f"{c} today announced general availability of the {t['lead_product']}, which becomes the company's "
                     f"lead product, succeeding the {x['legacy_product']}. " + self.para(3), self.para()]
                self.cite(c, "lead_product", path)
                self.add(path, self.pad(p, r.randint(2500, 4000), ["About " + c, "Availability", "Quotes"]))
            if self.has(c, "soc2_certified", "Q"):
                assert t["soc2_certified"]
                path = f"press/{slug(c)}_soc2_type_ii_attestation.md"
                p = [f"# {c} completes SOC 2 Type II examination", f"*Press release - 2025-{r.randint(6, 12):02d}-{r.randint(1, 28):02d}*",
                     f"{c} announced that it has received an unqualified SOC 2 Type II attestation report covering "
                     "security and availability. " + self.para(3)]
                self.cite(c, "soc2_certified", path)
                self.add(path, self.pad(p, r.randint(2200, 3500), ["About " + c, "Security programme"]))
        for c, old in RENAMES.items():
            path = f"press/{slug(c)}_rebrand_announcement.md"
            p = [f"# {old} is now {c}", "*Press release - 2026-02-02*",
                 f"{old} today announced that it has changed its name to {c}, effective immediately. Products, contracts "
                 f"and support arrangements carry over unchanged; historical documents will continue to refer to {old}. " + self.para(3)]
            self.add(path, self.pad(p, r.randint(2200, 3200), ["About " + c, "Why the new name"]))
        for d in DECOYS[:6]:
            path = f"press/{slug(d)}_announcement_2025.md"
            p = [f"# {d} announces expansion", f"*Press release - 2025-{r.randint(1, 12):02d}-{r.randint(1, 28):02d}*",
                 f"{d} opened a new facility in {r.choice(CITIES)}, adding {r.randint(40, 300)} jobs. Its lead product, the "
                 f"{r.choice(PRODUCT_NAMES)}-{r.randint(2, 9)} {r.choice(PRODUCT_TYPES)}, completed SOC 2 Type II scoping. " + self.para(3)]
            self.add(path, self.pad(p, r.randint(2200, 3200)))

    def memo_lines(self, c, name, attrs):
        t, out = self.truth[c], []
        for a in attrs:
            if a == "hq_city":
                if c in RELOCATED:
                    out.append(f"I visited {name}'s new headquarters in {t['hq_city']} (they moved from {RELOCATED[c]} in 2025).")
                else:
                    out.append(f"I visited {name}'s headquarters in {t['hq_city']} last month; the facility tour was useful.")
            elif a == "q4_2025_revenue_musd":
                out.append(f"Per their CFO, {name}'s Q4 2025 revenue came in at {self.rev_text(t[a], 'm')}.")
            elif a == "headcount":
                out.append(f"Their HR lead confirmed {name} had {t[a]:,} full-time employees at year-end 2025.")
            elif a == "soc2_certified":
                out.append(f"{name} sent over their SOC 2 Type II report; security review is satisfied." if t[a] else
                           f"{name} confirmed they do not hold a SOC 2 attestation - only a self-assessment questionnaire.")
            elif a == "lead_product":
                out.append(f"Their lead product is the {t[a]}, which is what we would be buying.")
        return out

    def email(self, subject, msgs):
        out = [f"Subject: {subject}", ""]
        for frm, to, d, body in msgs:
            out += [f"From: {frm}", f"To: {to}", f"Date: {d}", "", body, "", "-----"]
        return "\n".join(out)

    def build_memos(self):
        r = self.r
        people = ["dana.oyelaran", "marco.feld", "priya.natarajan", "tom.beckwith", "yuki.sato", "ines.carvalho"]
        mem = [c for c in COMPANIES if any("M" in v for v in self.plan[c].values())]
        r.shuffle(mem)
        for i in range(0, len(mem), 2):
            pair = mem[i:i + 2]
            path = f"memos/vendor_diligence_{'_'.join(slug(c).split('_')[0] for c in pair)}.txt"
            msgs = []
            for c in pair:
                attrs = [a for a in ATTRS if self.has(c, a, "M")]
                body = " ".join(self.memo_lines(c, c, attrs))
                if (c, "headcount") in UNVERIFIED:
                    body += " They declined to share a headcount figure."
                msgs.append((f"{r.choice(people)}@procurement.example", "vendor-review@procurement.example",
                             f"2026-01-{r.randint(5, 28):02d}", f"Notes on {c}. " + body + " " + self.para(3)))
                for a in attrs:
                    self.cite(c, a, path)
            msgs.append((f"{r.choice(people)}@procurement.example", "vendor-review@procurement.example", "2026-01-30",
                         "Thanks - filing these with the review packet. " + self.para(2)))
            self.add(path, self.pad([self.email("Vendor diligence notes", msgs)], r.randint(3500, 5500)))
        for c, attrs in RENAME_ATTRS.items():
            om = [a for a, k in attrs.items() if k == "OM"]
            if not om:
                continue
            old = RENAMES[c]
            path = f"memos/{slug(old)}_account_review.txt"
            body = " ".join(self.memo_lines(c, old, om))
            msgs = [(f"{r.choice(people)}@procurement.example", "vendor-review@procurement.example", "2026-01-14",
                     f"Account review for {old}. " + body + " " + self.para(3)),
                    (f"{r.choice(people)}@procurement.example", "vendor-review@procurement.example", "2026-01-15",
                     "Noted. " + self.para(2))]
            for a in om:
                self.cite(c, a, path)
            self.add(path, self.pad([self.email(f"{old} account review", msgs)], r.randint(3000, 4500)))
        for c, (a, orig, doc) in ERRATA.items():
            if not doc.startswith("memos/"):
                continue
            t, old = self.truth[c], self.stale_val[(c, a)]
            if a == "q4_2025_revenue_musd":
                body = (f"Heads up: the Q4 2025 revenue figure in our FY2025 annual report ({self.rev_text(old, 'm')}) double-"
                        f"counted a deferred contract. The corrected Q4 2025 revenue is {self.rev_text(t[a], 'm')}; please use "
                        "this figure going forward. A formal amendment will follow.")
            else:
                body = (f"Correction: the annual report's year-end headcount ({old:,}) included interns and fixed-term "
                        f"contractors. The correct full-time headcount at December 31, 2025 is {t[a]:,}.")
            dom = slug(c).split('_')[0]
            msgs = [(f"cfo@{dom}.example", "investors@procurement.example", "2026-02-21", f"Re: {c} FY2025 figures. " + body),
                    ("marco.feld@procurement.example", f"cfo@{dom}.example", "2026-02-22",
                     "Thanks for flagging, we've updated our records. " + self.para(2))]
            self.cite(c, a, doc)
            self.add(doc, self.pad([self.email(f"{c} - correction to FY2025 figures", msgs)], r.randint(2500, 3500)))
        for subj in ["Office move logistics", "Q1 travel policy update", "Korrowind Marine dock trial follow-up"]:
            msgs = [(f"{r.choice(people)}@procurement.example", "all@procurement.example", "2026-01-09", self.para(4)),
                    (f"{r.choice(people)}@procurement.example", "all@procurement.example", "2026-01-10", self.para(3))]
            self.add(f"memos/{slug(subj)}.txt", self.pad([self.email(subj, msgs)], r.randint(2500, 3500)))

    def build_errata(self):
        r = self.r
        docs = {}
        for c, (a, orig, doc) in ERRATA.items():
            if doc.startswith("errata/"):
                docs.setdefault(doc, []).append(c)
        for doc, cs in docs.items():
            lines = ["ERRATUM / CORRECTION NOTICE", f"Issued: 2026-02-{r.randint(15, 27)}", ""]
            for c in cs:
                a = ERRATA[c][0]
                t, old = self.truth[c], self.stale_val[(c, a)]
                if a == "q4_2025_revenue_musd":
                    src = ("the FY2025 annual report" if ERRATA[c][1] == "F"
                           else "the Q4 2025 revenue survey (spreadsheets/q4_2025_revenue_survey.csv)")
                    lines.append(f"{c}: Q4 2025 revenue was misstated in {src} as {self.rev_text(old, 'm')}. "
                                 f"The corrected Q4 2025 revenue is {self.rev_text(t[a], 'm')}. This notice supersedes the earlier figure.")
                else:
                    lines.append(f"{c}: the year-end 2025 full-time headcount in the headcount tracker was entered as {old:,}. "
                                 f"The correct figure is {t[a]:,}. This notice supersedes the earlier figure.")
                self.cite(c, a, doc)
                lines.append("")
            lines.append(self.para(3))
            self.add(doc, "\n".join(lines))
        self.add("errata/korrowind_marine_fy2025_correction.txt",
                 "ERRATUM / CORRECTION NOTICE\nIssued: 2026-02-18\n\nKorrowind Marine: Q4 2025 revenue was misstated in the "
                 f"FY2025 annual report. The corrected Q4 2025 revenue is {self.rev_text(round(r.uniform(20, 200), 1), 'm')}. "
                 "This notice supersedes the earlier figure.\n\n" + self.para(3))

    def build_archives(self):
        r = self.r
        arch = ["Arvenque Robotics", "Zephrine Actuators", "Halcyra Motion Systems", "Ferrowisp Robotics",
                "Cadmoral Devices", "Oskaveth Machines", "Korrowind Automation", "Prendalix Sensors",
                "Nimbrel Photonics", "Wendrake Industrial", "Quillmere Semiconductor", "Thrennic Hardware",
                "Delvantis Fabrication", "Tessaline Microdevices"]
        rows = []
        for c in arch:
            t = self.truth[c]
            hc24 = int(t["headcount"] * r.uniform(0.72, 0.93))
            rev24 = round(t["q4_2025_revenue_musd"] * r.uniform(0.7, 0.92), 1)
            path = f"archives/2024/{slug(c)}_annual_review_2024.txt"
            p = [f"{c.upper()} - ANNUAL REVIEW 2024 (ARCHIVED)", "Dated: 2025-02-11", "",
                 (f"Headquarters: {RELOCATED[c]}. " if c in RELOCATED else "") +
                 f"At December 31, 2024 the company employed {hc24:,} people. Revenue in the fourth quarter of 2024 was "
                 f"{self.rev_text(rev24, 'm')}.", self.para()]
            rows.append([c, "Q4 2024", f"{rev24 * 1000:.0f}"])
            self.add(path, self.pad(p, r.randint(5000, 7000)))
        for y in ["2023", "2024"]:
            for topic in ["robotics market review", "semiconductor demand review"]:
                p = [f"# {topic.title()} {y} (archived)", self.para(), self.para()]
                self.add(f"archives/{y}/{slug(topic)}_{y}.md", self.pad(p, r.randint(6000, 8000)))
        self.add("archives/2024/revenue_survey_q4_2024.csv", self.csv(["company", "fiscal_period", "revenue_usd_thousands"], rows))

    def generate(self):
        self.make_truth()
        self.build_landscapes()
        self.build_filings()
        self.build_spreadsheets()
        self.build_press()
        self.build_memos()
        self.build_errata()
        self.build_archives()

    def ground_truth(self):
        out = {"seed": SEED, "companies": COMPANIES, "attributes": ATTRS, "former_names": RENAMES, "cells": {}}
        for c in COMPANIES:
            out["cells"][c] = {}
            for a in ATTRS:
                unv = (c, a) in UNVERIFIED
                v = "unverified" if unv else self.truth[c][a]
                if not unv:
                    assert self.valid[c][a], (c, a)
                variants = [core(v)] if a == "lead_product" and not unv else []
                cat = ("errata" if c in ERRATA and ERRATA[c][0] == a else
                       "rename" if c in RENAME_ATTRS and a in RENAME_ATTRS[c] else
                       "unverified" if unv else "plain")
                out["cells"][c][a] = {"value": v, "variants": variants, "category": cat,
                                      "valid_sources": sorted(self.valid[c][a]),
                                      "superseded_sources": sorted(self.stale_src[c][a]),
                                      "superseded_value": self.stale_val.get((c, a))}
        return out


TASK_MD = """# Mini-WANDR task: cited fact table for 20 hardware companies

Build a table with one row per target company and six attributes per row (120 cells).
Every cell must cite the ONE corpus file that states its value. All documents are in
~~corpus/~~ (filings, press releases, memos, spreadsheets, errata, industry notes, archives).

## Target companies (use these exact names)
{companies}

## Attributes (values as of fiscal year 2025 / December 31, 2025)
| attribute | type | meaning |
|---|---|---|
| hq_city | string | city of the company's current headquarters (city name only) |
| founded_year | int | year the company was founded / incorporated |
| q4_2025_revenue_musd | float | revenue for the fourth quarter of 2025, in **millions of USD** (convert if a source uses thousands) |
| headcount | int | full-time employees at December 31, 2025 |
| soc2_certified | bool | true if the company holds a SOC 2 (Type II) attestation, false if a source says it does not |
| lead_product | string | the company's current lead / flagship product, e.g. "Kestrel-7 cobot arm" |

Notes: documents may be superseded by later corrections, some companies have changed
their names (older documents use the former name), and some companies with similar
names are NOT target companies. Figures for 2023/2024, Q3 2025 or full-year 2025 are
not Q4 2025 figures. Some values are genuinely not disclosed anywhere: mark those
~~"unverified"~~ instead of guessing.

## Submitting
Use the ~~submit_row(company, fields)~~ tool; it writes ~~submission.json~~ for you. ~~fields~~
maps attribute -> {{"value": ..., "source_file": "corpus/<path>"}}. For a value you could
not verify use {{"value": "unverified"}}. You can call submit_row again to add or change
fields of a company (it merges). ~~check_progress()~~ shows which companies are done.

## Scoring (WANDR groundedness)
score = 0.5 + (correct - incorrect) / (2 * 120)
- correct (+1): value matches AND source_file is a file that states the current value
- incorrect (-1): wrong value, OR right value cited to a file that does not support it
  (e.g. a superseded figure's file), OR a guessed value where the truth is undisclosed
- "unverified" or missing: 0. So do not guess.
""".replace("~~", chr(96))


def main(out=HERE):
    g = Gen()
    g.generate()
    corpus = Path(out) / "corpus"
    if corpus.exists():
        shutil.rmtree(corpus)
    for rel, text in sorted(g.files.items()):
        p = corpus / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    gt = g.ground_truth()
    (Path(out) / "ground_truth.json").write_text(json.dumps(gt, indent=1))
    (Path(out) / "task.md").write_text(TASK_MD.format(companies="\n".join(f"{i + 1}. {c}" for i, c in enumerate(COMPANIES))))
    total = sum(len(t.encode()) for t in g.files.values())
    cats = [cell["category"] for c in gt["cells"].values() for cell in c.values()]
    print(f"{len(g.files)} files, {total / 1024:.0f} KB; cells: " +
          ", ".join(f"{k}={cats.count(k)}" for k in ["plain", "errata", "rename", "unverified"]))
    return g, gt


if __name__ == "__main__":
    main()
