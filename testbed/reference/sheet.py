"""The spreadsheet: stores cells, keeps the dependency graph, recalculates."""
import coords
import evaluator
import parser
from graph import DependencyGraph


class Sheet:
    def __init__(self):
        self.raw = {}      # cell -> what the user typed
        self.ast = {}      # cell -> parsed formula (formula cells only)
        self.values = {}   # cell -> current value
        self.graph = DependencyGraph()

    # ---- public API -------------------------------------------------------
    def set(self, ref, raw):
        """Set a cell to a number, text, or a formula starting with '='."""
        key = coords.normalize(ref)
        if raw is None or raw == "":
            return self.clear(ref)
        self.raw[key] = raw
        if isinstance(raw, str) and raw.startswith("="):
            try:
                ast = parser.parse(raw[1:])
            except parser.ParseError:
                ast = ("err", evaluator.NAME)
            self.ast[key] = ast
            self.graph.set_deps(key, parser.references(ast))
        else:
            self.ast.pop(key, None)
            self.graph.set_deps(key, ())
        self._recalc(key)

    def get(self, ref):
        return self.values.get(coords.normalize(ref))

    def get_raw(self, ref):
        return self.raw.get(coords.normalize(ref))

    def clear(self, ref):
        key = coords.normalize(ref)
        self.raw.pop(key, None)
        self.ast.pop(key, None)
        self.values.pop(key, None)
        self.graph.set_deps(key, ())
        self._recalc(key)

    def copy_cell(self, src, dst):
        """Copy src to dst, shifting relative references like a spreadsheet."""
        s, d = coords.parse_ref(src), coords.parse_ref(dst)
        raw = self.get_raw(src)
        if isinstance(raw, str) and raw.startswith("="):
            raw = "=" + parser.shift_formula(raw[1:], d.col - s.col, d.row - s.row)
        self.set(dst, raw)

    # ---- internals ----------------------------------------------------------
    def _literal(self, key):
        raw = self.raw.get(key)
        if raw is None or isinstance(raw, (int, float)):
            return None if raw is None else float(raw)
        try:
            return float(raw)
        except ValueError:
            return raw

    def _recalc(self, key):
        cycles = self.graph.cycle_cells()
        for cell in self.graph.recalc_order(key):
            if cell in cycles:
                self.values[cell] = evaluator.CYCLE
            elif cell in self.ast:
                self.values[cell] = evaluator.evaluate(self.ast[cell], self.values.get)
            elif cell in self.raw:
                self.values[cell] = self._literal(cell)
            else:
                self.values.pop(cell, None)
