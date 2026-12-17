"""Dependency graph between cells: who reads whom, recalc order, cycles."""
from collections import defaultdict


class DependencyGraph:
    def __init__(self):
        self.deps = {}                    # cell -> set of cells it reads
        self.rdeps = defaultdict(set)     # cell -> set of cells that read it

    def set_deps(self, cell, deps):
        """Replace the cells that 'cell' depends on."""
        for old in self.deps.get(cell, ()):
            self.rdeps[old].discard(cell)
        self.deps[cell] = set(deps)
        for d in self.deps[cell]:
            self.rdeps[d].add(cell)

    def remove(self, cell):
        self.set_deps(cell, ())
        del self.deps[cell]

    def dependents(self, cell):
        """All cells that directly or indirectly read 'cell'."""
        seen, stack = set(), [cell]
        while stack:
            for d in self.rdeps.get(stack.pop(), ()):
                if d not in seen:
                    seen.add(d)
                    stack.append(d)
        return seen

    def recalc_order(self, cell):
        """'cell' followed by its dependents, each after everything it reads."""
        order, visited = [], set()

        def visit(c):
            visited.add(c)
            for d in sorted(self.rdeps.get(c, ())):
                if d not in visited:
                    visit(d)
            order.append(c)

        visit(cell)
        order.reverse()
        return order

    def cycle_cells(self):
        """Cells that sit on a dependency cycle (Tarjan's SCC algorithm)."""
        index, low, on_stack, stack = {}, {}, set(), []
        result = set()
        counter = [0]

        def strongconnect(v):
            index[v] = low[v] = counter[0]
            counter[0] += 1
            stack.append(v)
            on_stack.add(v)
            for w in self.deps.get(v, ()):
                if w not in index:
                    strongconnect(w)
                    low[v] = min(low[v], low[w])
                elif w in on_stack:
                    low[v] = min(low[v], index[w])
            if low[v] == index[v]:
                component = []
                while True:
                    w = stack.pop()
                    on_stack.discard(w)
                    component.append(w)
                    if w == v:
                        break
                if len(component) > 1 or v in self.deps.get(v, ()):
                    result.update(component)

        for v in list(self.deps):
            if v not in index:
                strongconnect(v)
        return result
