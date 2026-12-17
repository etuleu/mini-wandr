# Answer key (don't show this to agents)

Runs copy only testbed/broken/, so agents never see this file. 12 bugs, 13 edits,
20 of 35 tests fail initially.

| # | file | bug | what the traceback suggests instead |
|---|------|-----|------|
| 1 | coords.py | expand_range uses range(r1, r2): drops the last row | SUM/AVG math wrong in evaluator; stale recalc in graph |
| 2 | coords.py | col_to_index off by one for multi-letter columns (AA -> 0) | sheet arithmetic wrong (AA1 silently aliases A1) |
| 3 | coords.py | shift_ref checks abs_row for the column and abs_col for the row | copy_cell / shift_formula bug |
| 4 | parser.py | additive() recurses right: 10-3-2 = 9 | evaluator subtraction bug |
| 5 | parser.py | token regex lists single-char ops before <=, >=, <> | shows as #NAME? ("unknown function") |
| 6 | evaluator.py | _binary skips the right-operand error check AND to_number no longer passes errors through (2 edits) | 1+#DIV/0! shows #VALUE!, looks like a coercion bug |
| 7 | evaluator.py | AVG divides by len(values) incl. blanks/text | masked/compounded by bug 1 |
| 8 | evaluator.py | IF evaluated after the generic eager error check | looks like a division bug |
| 9 | evaluator.py | to_text uses str(float): "3.0 items" | |
| 10 | graph.py | Tarjan ignores self-loops: =A1+1 gives 1, not #CYCLE! | evaluator/sheet bug |
| 11 | graph.py | recalc_order not reversed: dependents computed before inputs | stale values, looks like sheet caching |
| 12 | sheet.py | set() of a literal doesn't clear the old deps | phantom #CYCLE!, looks like a graph.py cycle-detection bug |
