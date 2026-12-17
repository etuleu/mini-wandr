"""Evaluate a parsed formula against cell values.

Values are float, str, bool, None (empty cell) or ErrorValue. Errors are
values, not exceptions: they flow through formulas like in a real spreadsheet.
"""
import coords


class ErrorValue(str):
    """A spreadsheet error such as #DIV/0!. Subclasses str so it prints nicely."""

    def __repr__(self):
        return f"ErrorValue({str(self)!r})"


DIV0 = ErrorValue("#DIV/0!")
REF = ErrorValue("#REF!")
VALUE = ErrorValue("#VALUE!")
NAME = ErrorValue("#NAME?")
CYCLE = ErrorValue("#CYCLE!")


def is_error(v):
    return isinstance(v, ErrorValue)


def is_number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def to_number(v):
    """Coerce for arithmetic: empty -> 0, TRUE -> 1, "5" -> 5, "abc" -> #VALUE!."""
    if is_error(v):
        return v
    if v is None:
        return 0.0
    if isinstance(v, bool):
        return 1.0 if v else 0.0
    if is_number(v):
        return float(v)
    try:
        return float(v.strip()) if v.strip() else 0.0
    except ValueError:
        return VALUE


def to_text(v):
    """Coerce for '&' and text functions: 3.0 -> '3', 2.5 -> '2.5'."""
    if v is None:
        return ""
    if isinstance(v, bool):
        return "TRUE" if v else "FALSE"
    if is_number(v):
        return str(int(v)) if float(v).is_integer() else repr(float(v))
    return str(v)


def truthy(v):
    if isinstance(v, str) and not is_error(v):
        if v.upper() in ("TRUE", "FALSE"):
            return v.upper() == "TRUE"
        return VALUE
    n = to_number(v)
    return n if is_error(n) else n != 0


def evaluate(node, lookup):
    """Evaluate an AST. lookup(ref) returns the current value of a cell."""
    kind = node[0]
    if kind == "num":
        return node[1]
    if kind == "str":
        return node[1]
    if kind == "err":
        return ErrorValue(node[1])
    if kind == "ref":
        return _cell(node[1], lookup)
    if kind == "range":
        return VALUE  # a bare range is only meaningful inside a function
    if kind == "neg":
        n = to_number(evaluate(node[1], lookup))
        return n if is_error(n) else -n
    if kind == "bin":
        _, op, left, right = node
        return _binary(op, evaluate(left, lookup), evaluate(right, lookup))
    if kind == "call":
        return _call(node[1], node[2], lookup)
    raise ValueError(f"unknown node {node!r}")


def _cell(ref, lookup):
    try:
        return lookup(coords.normalize(ref))
    except coords.RefError:
        return REF


def _binary(op, left, right):
    if is_error(left):
        return left
    if is_error(right):
        return right
    if op == "&":
        return to_text(left) + to_text(right)
    if op in ("=", "<>", "<", ">", "<=", ">="):
        return _compare(op, left, right)
    a, b = to_number(left), to_number(right)
    if is_error(a):
        return a
    if is_error(b):
        return b
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op == "*":
        return a * b
    if op == "/":
        return DIV0 if b == 0 else a / b
    if op == "^":
        try:
            result = a ** b
        except (OverflowError, ZeroDivisionError):
            return VALUE
        return VALUE if isinstance(result, complex) else result
    raise ValueError(f"unknown operator {op}")


def _compare(op, left, right):
    if (is_number(left) or left is None) and (is_number(right) or right is None):
        a, b = to_number(left), to_number(right)
    else:
        a, b = to_text(left).lower(), to_text(right).lower()
    return {"=": a == b, "<>": a != b, "<": a < b,
            ">": a > b, "<=": a <= b, ">=": a >= b}[op]


def _arg_values(node, lookup):
    """A function argument as a list of values (a range gives many)."""
    if node[0] == "range":
        try:
            return [lookup(ref) for ref in coords.expand_range(node[1], node[2])]
        except coords.RefError:
            return [REF]
    return [evaluate(node, lookup)]


def _numbers(values):
    """Numbers inside a function's arguments; text and blanks are skipped."""
    return [float(v) for v in values if is_number(v)]


def _call(name, arg_nodes, lookup):
    if name == "IF":
        if len(arg_nodes) not in (2, 3):
            return VALUE
        cond = truthy(evaluate(arg_nodes[0], lookup))
        if is_error(cond):
            return cond
        if cond:
            return evaluate(arg_nodes[1], lookup)
        return evaluate(arg_nodes[2], lookup) if len(arg_nodes) == 3 else False

    values = []
    for node in arg_nodes:
        values.extend(_arg_values(node, lookup))
    for v in values:
        if is_error(v):
            return v

    if name == "SUM":
        return sum(_numbers(values))
    if name == "AVG":
        nums = _numbers(values)
        return sum(nums) / len(nums) if nums else DIV0
    if name == "MIN":
        nums = _numbers(values)
        return min(nums) if nums else 0.0
    if name == "MAX":
        nums = _numbers(values)
        return max(nums) if nums else 0.0
    if name == "COUNT":
        return float(len(_numbers(values)))
    if name == "CONCAT":
        return "".join(to_text(v) for v in values)
    if name == "LEN":
        return float(len(to_text(values[0]))) if len(values) == 1 else VALUE
    if name == "ABS":
        n = to_number(values[0]) if len(values) == 1 else VALUE
        return n if is_error(n) else abs(n)
    return NAME
