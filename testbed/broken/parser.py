"""Formula tokenizer and recursive-descent parser.

Grammar, lowest precedence first:
    comparison := concat (("=" | "<>" | "<" | ">" | "<=" | ">=") concat)*
    concat     := additive ("&" additive)*
    additive   := term (("+" | "-") term)*        left-associative
    term       := unary (("*" | "/") unary)*      left-associative
    unary      := ("-" | "+") unary | power       so -2^2 == -4
    power      := primary ("^" unary)?
    primary    := number | "string" | #ERROR | ref | range | NAME(args) | "(" comparison ")"

AST nodes are tuples:
    ("num", float) ("str", s) ("err", "#REF!") ("ref", "A1") ("range", "A1", "B2")
    ("neg", node) ("bin", op, left, right) ("call", NAME, [nodes])
"""
import re

import coords

TOKEN_RE = re.compile(r"""
    \s*(?:
      (?P<num>\d+(?:\.\d+)?)
    | (?P<str>"[^"]*")
    | (?P<err>\#(?:DIV/0!|REF!|VALUE!|NAME\?|CYCLE!))
    | (?P<range>\$?[A-Za-z]+\$?\d+:\$?[A-Za-z]+\$?\d+)
    | (?P<ref>\$?[A-Za-z]+\$?\d+)
    | (?P<name>[A-Za-z_][A-Za-z0-9_]*)
    | (?P<op>[-+*/^&=<>(),]|<=|>=|<>)
    )""", re.VERBOSE)

COMPARISONS = ("=", "<>", "<", ">", "<=", ">=")


class ParseError(ValueError):
    pass


def tokenize(text):
    """Return a list of (kind, value, raw_text) tuples."""
    tokens, pos = [], 0
    text = text.rstrip()
    while pos < len(text):
        m = TOKEN_RE.match(text, pos)
        if not m or m.end() == pos:
            raise ParseError(f"unexpected character at {pos}: {text[pos:]!r}")
        kind = m.lastgroup
        raw = m.group(kind)
        if kind == "num":
            value = float(raw)
        elif kind == "str":
            value = raw[1:-1]
        elif kind in ("ref", "range", "name"):
            value = raw.upper()
        else:
            value = raw
        tokens.append((kind, value, raw))
        pos = m.end()
    return tokens


class _Parser:
    def __init__(self, tokens):
        self.tokens = tokens
        self.i = 0

    def peek(self):
        return self.tokens[self.i] if self.i < len(self.tokens) else (None, None, None)

    def peek_op(self, *ops):
        kind, value, _ = self.peek()
        return kind == "op" and value in ops

    def take(self):
        tok = self.peek()
        if tok[0] is None:
            raise ParseError("unexpected end of formula")
        self.i += 1
        return tok

    def expect(self, op):
        if not self.peek_op(op):
            raise ParseError(f"expected {op!r}, got {self.peek()[2]!r}")
        self.take()

    def parse(self):
        node = self.comparison()
        if self.peek()[0] is not None:
            raise ParseError(f"unexpected token {self.peek()[2]!r}")
        return node

    def comparison(self):
        left = self.concat()
        while self.peek_op(*COMPARISONS):
            op = self.take()[1]
            left = ("bin", op, left, self.concat())
        return left

    def concat(self):
        left = self.additive()
        while self.peek_op("&"):
            self.take()
            left = ("bin", "&", left, self.additive())
        return left

    def additive(self):
        left = self.term()
        if self.peek_op("+", "-"):
            op = self.take()[1]
            return ("bin", op, left, self.additive())
        return left

    def term(self):
        left = self.unary()
        while self.peek_op("*", "/"):
            op = self.take()[1]
            left = ("bin", op, left, self.unary())
        return left

    def unary(self):
        if self.peek_op("-"):
            self.take()
            return ("neg", self.unary())
        if self.peek_op("+"):
            self.take()
            return self.unary()
        return self.power()

    def power(self):
        base = self.primary()
        if self.peek_op("^"):
            self.take()
            return ("bin", "^", base, self.unary())
        return base

    def primary(self):
        kind, value, raw = self.take()
        if kind == "num":
            return ("num", value)
        if kind == "str":
            return ("str", value)
        if kind == "err":
            return ("err", value)
        if kind == "ref":
            return ("ref", value)
        if kind == "range":
            start, end = value.split(":")
            return ("range", start, end)
        if kind == "name":
            self.expect("(")
            args = []
            if not self.peek_op(")"):
                args.append(self.comparison())
                while self.peek_op(","):
                    self.take()
                    args.append(self.comparison())
            self.expect(")")
            return ("call", value, args)
        if kind == "op" and value == "(":
            node = self.comparison()
            self.expect(")")
            return node
        raise ParseError(f"unexpected token {raw!r}")


def parse(text):
    """Parse a formula body (without the leading '=') into an AST."""
    return _Parser(tokenize(text)).parse()


def references(node):
    """Every cell (normalized, e.g. 'A1') the formula reads, ranges expanded."""
    out = []
    kind = node[0]
    try:
        if kind == "ref":
            out.append(coords.normalize(node[1]))
        elif kind == "range":
            out.extend(coords.expand_range(node[1], node[2]))
    except coords.RefError:
        pass
    if kind == "neg":
        out.extend(references(node[1]))
    elif kind == "bin":
        out.extend(references(node[2]))
        out.extend(references(node[3]))
    elif kind == "call":
        for arg in node[2]:
            out.extend(references(arg))
    return out


def shift_formula(text, dcol, drow):
    """Rewrite a formula body as if it were copied (dcol, drow) cells away.

    References that fall off the sheet become #REF!. Whitespace is dropped.
    """
    parts = []
    for kind, value, raw in tokenize(text):
        if kind == "ref":
            parts.append(coords.shift_ref(raw, dcol, drow) or "#REF!")
        elif kind == "range":
            start, end = (coords.shift_ref(p, dcol, drow) for p in raw.split(":"))
            parts.append(f"{start}:{end}" if start and end else "#REF!")
        else:
            parts.append(raw)
    return "".join(parts)
