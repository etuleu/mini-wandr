# Mini-WANDR task: cited fact table for 20 hardware companies

Build a table with one row per target company and six attributes per row (120 cells).
Every cell must cite the ONE corpus file that states its value. All documents are in
`corpus/` (filings, press releases, memos, spreadsheets, errata, industry notes, archives).

## Target companies (use these exact names)
1. Arvenque Robotics
2. Tessaline Microdevices
3. Korrowind Automation
4. Quillmere Semiconductor
5. Vossenkar Dynamics
6. Halcyra Motion Systems
7. Nimbrel Photonics
8. Oskaveth Machines
9. Prendalix Sensors
10. Ruvenna Systems
11. Selquor Robotics
12. Thrennic Hardware
13. Ulvaris Silicon
14. Wendrake Industrial
15. Yorvessa Labs
16. Zephrine Actuators
17. Cadmoral Devices
18. Delvantis Fabrication
19. Ferrowisp Robotics
20. Gantrelle Microsystems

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
`"unverified"` instead of guessing.

## Submitting
Use the `submit_row(company, fields)` tool; it writes `submission.json` for you. `fields`
maps attribute -> {"value": ..., "source_file": "corpus/<path>"}. For a value you could
not verify use {"value": "unverified"}. You can call submit_row again to add or change
fields of a company (it merges). `check_progress()` shows which companies are done.

## Scoring (WANDR groundedness)
score = 0.5 + (correct - incorrect) / (2 * 120)
- correct (+1): value matches AND source_file is a file that states the current value
- incorrect (-1): wrong value, OR right value cited to a file that does not support it
  (e.g. a superseded figure's file), OR a guessed value where the truth is undisclosed
- "unverified" or missing: 0. So do not guess.
