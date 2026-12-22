# premise_factory/copi_engine.py
"""
Layer 3: Copi Symbolic Logic AST, 19 Rules Engine, and Truth Table Evaluator.

Implements:
- Canonical AST node model supporting propositional & first-order predicate logic:
    Copi Symbol | Logical Meaning        | Normalized ASCII Token | AST Node Format
    ~           | Negation               | NOT                    | (NOT p)
    •           | Conjunction            | AND                    | (AND p q)
    ∨           | Disjunction            | OR                     | (OR p q)
    ⊃           | Material Conditional   | IMP                    | (IMP p q)
    ≡           | Material Biconditional | IFF                    | (IFF p q)
    (x)         | Universal Quantifier   | FORALL                 | (FORALL x (P x))
    (∃x)        | Existential Quantifier | EXISTS                 | (EXISTS x (P x))

- Bidirectional Parser (accepts S-expression ASTs AND Copi / standard infix notation)
- Part A: Rules of Inference (Forward-chaining state transitions on top-level lines)
    1. MP  (Modus Ponens)
    2. MT  (Modus Tollens)
    3. HS  (Hypothetical Syllogism)
    4. DS  (Disjunctive Syllogism)
    5. CD  (Constructive Dilemma)
    6. DD  (Destructive Dilemma) & Abs (Absorption)
    7. Simp (Simplification)
    8. Conj (Conjunction)
    9. Add  (Addition — target-goal constrained)
    + UI   (Universal Instantiation for quantified arguments)
- Part B: Rules of Replacement (Context-free bidirectional AST sub-tree rewrites)
    10. DeM   (De Morgan's Theorems)
    11. Com   (Commutation)
    12. Assoc (Association)
    13. Dist  (Distribution)
    14. DN    (Double Negation)
    15. Trans (Transposition)
    16. Impl  (Material Implication)
    17. Equiv (Material Equivalence)
    18. Exp   (Exportation)
    19. Taut  (Tautology)
- Copi 2^n Truth Table Validity Tester (with Critical/Premise Row highlighting,
  counterexample extraction, predicate ground instantiation, and SymPy SAT cross-check).
"""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

from sympy import Symbol as SympySymbol
from sympy.logic.boolalg import And as SympyAnd, Or as SympyOr, Not as SympyNot, Implies as SympyImplies, Equivalent as SympyEquiv
from sympy.logic.inference import satisfiable


# =============================================================================
# 1. Immutable AST Node Hierarchy
# =============================================================================

class Formula:
    """Base class for all Copi symbolic logic AST nodes."""

    def to_ast(self) -> str:
        raise NotImplementedError

    def to_copi(self, top_level: bool = True) -> str:
        raise NotImplementedError

    def to_ascii(self, top_level: bool = True) -> str:
        raise NotImplementedError

    def __str__(self) -> str:
        return self.to_ast()


@dataclass(frozen=True)
class Prop(Formula):
    """Propositional variable (e.g., P, Q, R, P1)."""
    name: str

    def to_ast(self) -> str:
        return self.name

    def to_copi(self, top_level: bool = True) -> str:
        return self.name

    def to_ascii(self, top_level: bool = True) -> str:
        return self.name


@dataclass(frozen=True)
class Pred(Formula):
    """First-order predicate application: (H x), (M s), (Loves a b)."""
    predicate: str
    args: Tuple[str, ...]

    def to_ast(self) -> str:
        if not self.args:
            return self.predicate
        return f"({self.predicate} {' '.join(self.args)})"

    def to_copi(self, top_level: bool = True) -> str:
        if not self.args:
            return self.predicate
        if len(self.predicate) == 1 and all(len(a) == 1 for a in self.args):
            return f"{self.predicate}{''.join(self.args)}"
        return f"{self.predicate}({', '.join(self.args)})"

    def to_ascii(self, top_level: bool = True) -> str:
        if not self.args:
            return self.predicate
        return f"{self.predicate}({', '.join(self.args)})"


@dataclass(frozen=True)
class Not(Formula):
    operand: Formula

    def to_ast(self) -> str:
        return f"(NOT {self.operand.to_ast()})"

    def to_copi(self, top_level: bool = True) -> str:
        if isinstance(self.operand, (Prop, Pred, Not, ForAll, Exists)):
            return f"~{self.operand.to_copi(top_level=False)}"
        return f"~{self.operand.to_copi(top_level=False)}"

    def to_ascii(self, top_level: bool = True) -> str:
        inner = self.operand.to_ascii(top_level=False)
        return f"NOT {inner}" if isinstance(self.operand, (Prop, Pred)) else f"NOT ({inner.strip('()')})"


@dataclass(frozen=True)
class BinOp(Formula):
    op: str  # "AND" | "OR" | "IMP" | "IFF"
    left: Formula
    right: Formula

    def to_ast(self) -> str:
        return f"({self.op} {self.left.to_ast()} {self.right.to_ast()})"

    def to_copi(self, top_level: bool = True) -> str:
        sym_map = {"AND": "•", "OR": "∨", "IMP": "⊃", "IFF": "≡"}
        s = f"{self.left.to_copi(top_level=False)} {sym_map[self.op]} {self.right.to_copi(top_level=False)}"
        return s if top_level else f"({s})"

    def to_ascii(self, top_level: bool = True) -> str:
        s = f"{self.left.to_ascii(top_level=False)} {self.op} {self.right.to_ascii(top_level=False)}"
        return s if top_level else f"({s})"


@dataclass(frozen=True)
class ForAll(Formula):
    var: str
    body: Formula

    def to_ast(self) -> str:
        return f"(FORALL {self.var} {self.body.to_ast()})"

    def to_copi(self, top_level: bool = True) -> str:
        body_str = self.body.to_copi(top_level=False)
        if not body_str.startswith("(") and isinstance(self.body, (BinOp, Not)):
            body_str = f"({body_str})"
        return f"({self.var}){body_str}"

    def to_ascii(self, top_level: bool = True) -> str:
        return f"FORALL {self.var} ({self.body.to_ascii(top_level=True)})"


@dataclass(frozen=True)
class Exists(Formula):
    var: str
    body: Formula

    def to_ast(self) -> str:
        return f"(EXISTS {self.var} {self.body.to_ast()})"

    def to_copi(self, top_level: bool = True) -> str:
        body_str = self.body.to_copi(top_level=False)
        if not body_str.startswith("(") and isinstance(self.body, (BinOp, Not)):
            body_str = f"({body_str})"
        return f"(∃{self.var}){body_str}"

    def to_ascii(self, top_level: bool = True) -> str:
        return f"EXISTS {self.var} ({self.body.to_ascii(top_level=True)})"


def And(l: Formula, r: Formula) -> BinOp:
    return BinOp("AND", l, r)


def Or(l: Formula, r: Formula) -> BinOp:
    return BinOp("OR", l, r)


def Imp(l: Formula, r: Formula) -> BinOp:
    return BinOp("IMP", l, r)


def Iff(l: Formula, r: Formula) -> BinOp:
    return BinOp("IFF", l, r)


def format_copi(f: Formula) -> str:
    return f.to_copi(top_level=True)


def format_ast(f: Formula) -> str:
    return f.to_ast()


def format_ascii(f: Formula) -> str:
    return f.to_ascii(top_level=True)


# =============================================================================
# 2. Bidirectional Parser (S-Expression AST & Copi / Standard Infix Notation)
# =============================================================================

_SEXP_OPS = {"NOT", "AND", "OR", "IMP", "IFF", "FORALL", "EXISTS"}


def _tokenize_sexp(s: str) -> List[str]:
    return re.findall(r"\(|\)|[^\s()]+", s)


def _parse_sexp_tokens(tokens: List[str], idx: int = 0) -> Tuple[Formula, int]:
    if idx >= len(tokens):
        raise ValueError("Unexpected end of S-expression")
    tok = tokens[idx]
    if tok == "(":
        idx += 1
        if idx >= len(tokens):
            raise ValueError("Empty parentheses in S-expression")
        head = tokens[idx]
        head_up = head.upper()
        idx += 1

        if head_up == "NOT":
            operand, idx = _parse_sexp_tokens(tokens, idx)
            if idx >= len(tokens) or tokens[idx] != ")":
                raise ValueError("Expected ')' after NOT")
            return Not(operand), idx + 1

        if head_up in ("AND", "OR", "IMP", "IFF"):
            args: List[Formula] = []
            while idx < len(tokens) and tokens[idx] != ")":
                arg, idx = _parse_sexp_tokens(tokens, idx)
                args.append(arg)
            if idx >= len(tokens) or tokens[idx] != ")":
                raise ValueError(f"Expected ')' after {head_up}")
            if len(args) < 2:
                raise ValueError(f"Operator {head_up} requires at least 2 operands")
            node = args[0]
            for nxt in args[1:]:
                node = BinOp(head_up, node, nxt)
            return node, idx + 1

        if head_up in ("FORALL", "EXISTS"):
            if idx >= len(tokens):
                raise ValueError(f"Expected variable after {head_up}")
            var = tokens[idx]
            idx += 1
            body, idx = _parse_sexp_tokens(tokens, idx)
            if idx >= len(tokens) or tokens[idx] != ")":
                raise ValueError(f"Expected ')' after {head_up}")
            return (ForAll(var, body) if head_up == "FORALL" else Exists(var, body)), idx + 1

        # Predicate application: (H x) or (M s) or (Loves a b)
        p_args: List[str] = []
        while idx < len(tokens) and tokens[idx] != ")":
            p_args.append(tokens[idx])
            idx += 1
        if idx >= len(tokens) or tokens[idx] != ")":
            raise ValueError(f"Expected ')' after predicate {head}")
        if not p_args:
            return Prop(head), idx + 1
        return Pred(head, tuple(p_args)), idx + 1

    if tok == ")":
        raise ValueError("Unexpected ')'")
    return Prop(tok), idx + 1


def _is_sexp_style(s: str) -> bool:
    s = s.strip()
    if not s.startswith("(") or not s.endswith(")"):
        return False
    m = re.match(r"^\(\s*([A-Za-z_][A-Za-z0-9_]*)\b", s)
    if not m:
        return False
    head = m.group(1)
    if head.upper() in _SEXP_OPS:
        return True
    # Also detect predicate S-expr like (H s) or (M x) where no infix operator is present
    if re.match(r"^\(\s*[A-Z][A-Za-z0-9_]*(\s+[a-z][A-Za-z0-9_]*)+\s*\)$", s):
        return True
    return False


# Infix Tokenizer & Recursive Descent Parser
_INFIX_TOKEN_RE = re.compile(
    r"""
    \s*(
        \(\s*∃\s*[a-z][a-z0-9_]*\s*\)   |  # (∃x)
        ∃[a-z][a-z0-9_]*                |  # ∃x
        ∀[a-z][a-z0-9_]*                |  # ∀x
        <->|<=>|≡|↔                     |  # IFF
        ->|=>|⊃|→                       |  # IMP
        \bIFF\b|\bIMP\b|\bAND\b|\bOR\b|\bNOT\b|\bFORALL\b|\bEXISTS\b |
        &&|&|∧|•|∙|\*                   |  # AND
        \|\||\||∨|\bv\b                 |  # OR
        ~|¬|!                           |  # NOT
        \(|\)|\[|\]|,                   |  # Delimiters
        [A-Za-z][A-Za-z0-9_]*              # Identifiers
    )
    """,
    re.VERBOSE,
)


class _InfixParser:
    def __init__(self, text: str):
        # Normalize brackets to parens
        cleaned = text.replace("[", "(").replace("]", ")").strip()
        self.tokens = [m.group(1) for m in _INFIX_TOKEN_RE.finditer(cleaned)]
        self.pos = 0

    def peek(self, offset: int = 0) -> Optional[str]:
        idx = self.pos + offset
        return self.tokens[idx] if 0 <= idx < len(self.tokens) else None

    def consume(self, expected: Optional[str] = None) -> str:
        tok = self.peek()
        if tok is None:
            raise ValueError("Unexpected end of formula")
        if expected is not None and tok != expected:
            raise ValueError(f"Expected '{expected}', got '{tok}'")
        self.pos += 1
        return tok

    def parse(self) -> Formula:
        node = self.parse_iff()
        if self.pos < len(self.tokens):
            raise ValueError(f"Unexpected trailing token '{self.tokens[self.pos]}'")
        return node

    def parse_iff(self) -> Formula:
        left = self.parse_imp()
        while self.peek() in ("<->", "<=>", "≡", "↔", "IFF"):
            self.consume()
            right = self.parse_imp()
            left = Iff(left, right)
        return left

    def parse_imp(self) -> Formula:
        left = self.parse_or()
        if self.peek() in ("->", "=>", "⊃", "→", "IMP"):
            self.consume()
            right = self.parse_imp()  # right-associative
            return Imp(left, right)
        return left

    def parse_or(self) -> Formula:
        left = self.parse_and()
        while self.peek() in ("||", "|", "∨", "v", "OR"):
            self.consume()
            right = self.parse_and()
            left = Or(left, right)
        return left

    def parse_and(self) -> Formula:
        left = self.parse_unary()
        while self.peek() in ("&&", "&", "∧", "•", "∙", "*", "AND"):
            self.consume()
            right = self.parse_unary()
            left = And(left, right)
        return left

    def parse_unary(self) -> Formula:
        tok = self.peek()
        if tok is None:
            raise ValueError("Expected formula")

        # Negation
        if tok in ("~", "¬", "!", "NOT"):
            self.consume()
            return Not(self.parse_unary())

        # Copi existential quantifier: (∃x)
        if tok.startswith("(") and "∃" in tok:
            self.consume()
            var = re.sub(r"[()\s∃]", "", tok)
            return Exists(var, self.parse_unary())

        if tok.startswith("∃"):
            self.consume()
            return Exists(tok[1:], self.parse_unary())

        if tok.startswith("∀"):
            self.consume()
            return ForAll(tok[1:], self.parse_unary())

        if tok in ("FORALL", "EXISTS"):
            q = self.consume()
            var = self.consume()
            body = self.parse_unary()
            return ForAll(var, body) if q == "FORALL" else Exists(var, body)

        # Copi universal quantifier: (x) followed by unary/grouped body
        if (
            tok == "("
            and self.peek(1) is not None
            and re.match(r"^[a-z]$", self.peek(1) or "")
            and self.peek(2) == ")"
            and self.peek(3) is not None
            and self.peek(3) not in (")", "<->", "<=>", "≡", "↔", "IFF", "->", "=>", "⊃", "→", "IMP", "||", "|", "∨", "v", "OR", "&&", "&", "∧", "•", "∙", "*", "AND")
        ):
            self.consume("(")
            var = self.consume()
            self.consume(")")
            return ForAll(var, self.parse_unary())

        # Parenthesized expression
        if tok == "(":
            self.consume("(")
            node = self.parse_iff()
            self.consume(")")
            return node

        # Predicate or Proposition atom
        ident = self.consume()
        # Functional predicate syntax: H(x) or Loves(a, b)
        if self.peek() == "(":
            self.consume("(")
            p_args: List[str] = []
            while self.peek() is not None and self.peek() != ")":
                p_args.append(self.consume())
                if self.peek() == ",":
                    self.consume(",")
            self.consume(")")
            return Pred(ident, tuple(p_args))

        # Copi juxtaposed predicate syntax: Hx, Ms, Lab (Uppercase single letter + lowercase var/const)
        if re.match(r"^[A-Z][a-z]+$", ident):
            return Pred(ident[0], tuple(list(ident[1:])))

        return Prop(ident)


def parse_formula(expr: Union[str, Formula]) -> Formula:
    """Parses either an AST S-expression or a Copi / standard infix logic string into a Formula."""
    if isinstance(expr, Formula):
        return expr
    s = (expr or "").strip()
    if not s:
        raise ValueError("Empty logic formula")

    if _is_sexp_style(s):
        try:
            tokens = _tokenize_sexp(s)
            node, end_idx = _parse_sexp_tokens(tokens, 0)
            if end_idx == len(tokens):
                return node
        except Exception:
            pass

    return _InfixParser(s).parse()


# =============================================================================
# 3. Structural Helpers (Atoms, Constants, Substitution, Sub-formulas)
# =============================================================================

def collect_atoms(f: Formula) -> List[Formula]:
    """Collects unique atomic formulas (Prop or Pred) in deterministic left-to-right order."""
    seen: List[Formula] = []

    def _walk(node: Formula):
        if isinstance(node, (Prop, Pred)):
            if node not in seen:
                seen.append(node)
        elif isinstance(node, Not):
            _walk(node.operand)
        elif isinstance(node, BinOp):
            _walk(node.left)
            _walk(node.right)
        elif isinstance(node, (ForAll, Exists)):
            _walk(node.body)

    _walk(f)
    return seen


def collect_subformulas(f: Formula) -> Set[Formula]:
    subs: Set[Formula] = {f}
    if isinstance(f, Not):
        subs |= collect_subformulas(f.operand)
    elif isinstance(f, BinOp):
        subs |= collect_subformulas(f.left)
        subs |= collect_subformulas(f.right)
    elif isinstance(f, (ForAll, Exists)):
        subs |= collect_subformulas(f.body)
    return subs


def collect_free_constants(formulas: Sequence[Formula]) -> List[str]:
    """Collects individual constants occurring free in predicate applications."""
    constants: List[str] = []

    def _walk(node: Formula, bound: Set[str]):
        if isinstance(node, Pred):
            for a in node.args:
                if a not in bound and a not in constants:
                    constants.append(a)
        elif isinstance(node, Not):
            _walk(node.operand, bound)
        elif isinstance(node, BinOp):
            _walk(node.left, bound)
            _walk(node.right, bound)
        elif isinstance(node, (ForAll, Exists)):
            _walk(node.body, bound | {node.var})

    for f in formulas:
        _walk(f, set())
    return constants


def substitute_var(f: Formula, var: str, const: str) -> Formula:
    if isinstance(f, Prop):
        return f
    if isinstance(f, Pred):
        return Pred(f.predicate, tuple(const if a == var else a for a in f.args))
    if isinstance(f, Not):
        return Not(substitute_var(f.operand, var, const))
    if isinstance(f, BinOp):
        return BinOp(f.op, substitute_var(f.left, var, const), substitute_var(f.right, var, const))
    if isinstance(f, ForAll):
        if f.var == var:
            return f
        return ForAll(f.var, substitute_var(f.body, var, const))
    if isinstance(f, Exists):
        if f.var == var:
            return f
        return Exists(f.var, substitute_var(f.body, var, const))
    return f


def has_quantifiers(f: Formula) -> bool:
    if isinstance(f, (ForAll, Exists)):
        return True
    if isinstance(f, Not):
        return has_quantifiers(f.operand)
    if isinstance(f, BinOp):
        return has_quantifiers(f.left) or has_quantifiers(f.right)
    return False


# =============================================================================
# 4. Part B: Rules of Replacement (Bidirectional AST Sub-Tree Rewrites)
# =============================================================================

def _top_level_replacements(f: Formula, rule_filter: Optional[str] = None) -> List[Tuple[str, Formula]]:
    """Returns all direct (rule_code, rewritten_node) results applicable at the root of `f`."""
    results: List[Tuple[str, Formula]] = []

    def _allow(code: str) -> bool:
        return rule_filter is None or rule_filter.lower() == code.lower()

    # 10. De Morgan's Theorems (DeM)
    if _allow("DeM"):
        if isinstance(f, Not) and isinstance(f.operand, BinOp):
            if f.operand.op == "AND":
                results.append(("DeM", Or(Not(f.operand.left), Not(f.operand.right))))
            elif f.operand.op == "OR":
                results.append(("DeM", And(Not(f.operand.left), Not(f.operand.right))))
        if isinstance(f, BinOp) and isinstance(f.left, Not) and isinstance(f.right, Not):
            if f.op == "OR":
                results.append(("DeM", Not(And(f.left.operand, f.right.operand))))
            elif f.op == "AND":
                results.append(("DeM", Not(Or(f.left.operand, f.right.operand))))

    # 11. Commutation (Com)
    if _allow("Com"):
        if isinstance(f, BinOp) and f.op in ("OR", "AND") and f.left != f.right:
            results.append(("Com", BinOp(f.op, f.right, f.left)))

    # 12. Association (Assoc)
    if _allow("Assoc"):
        if isinstance(f, BinOp) and f.op in ("OR", "AND"):
            if isinstance(f.right, BinOp) and f.right.op == f.op:
                results.append(("Assoc", BinOp(f.op, BinOp(f.op, f.left, f.right.left), f.right.right)))
            if isinstance(f.left, BinOp) and f.left.op == f.op:
                results.append(("Assoc", BinOp(f.op, f.left.left, BinOp(f.op, f.left.right, f.right))))

    # 13. Distribution (Dist)
    if _allow("Dist"):
        if isinstance(f, BinOp) and f.op == "AND" and isinstance(f.right, BinOp) and f.right.op == "OR":
            p, q, r = f.left, f.right.left, f.right.right
            results.append(("Dist", Or(And(p, q), And(p, r))))
        if isinstance(f, BinOp) and f.op == "OR" and isinstance(f.right, BinOp) and f.right.op == "AND":
            p, q, r = f.left, f.right.left, f.right.right
            results.append(("Dist", And(Or(p, q), Or(p, r))))
        # Reverse Distribution
        if (
            isinstance(f, BinOp)
            and f.op == "OR"
            and isinstance(f.left, BinOp)
            and f.left.op == "AND"
            and isinstance(f.right, BinOp)
            and f.right.op == "AND"
            and f.left.left == f.right.left
        ):
            results.append(("Dist", And(f.left.left, Or(f.left.right, f.right.right))))
        if (
            isinstance(f, BinOp)
            and f.op == "AND"
            and isinstance(f.left, BinOp)
            and f.left.op == "OR"
            and isinstance(f.right, BinOp)
            and f.right.op == "OR"
            and f.left.left == f.right.left
        ):
            results.append(("Dist", Or(f.left.left, And(f.left.right, f.right.right))))

    # 14. Double Negation (DN)
    if _allow("DN"):
        if isinstance(f, Not) and isinstance(f.operand, Not):
            results.append(("DN", f.operand.operand))
        elif rule_filter is not None:
            # Expanding p -> ~~p is offered explicitly when DN is requested
            results.append(("DN", Not(Not(f))))

    # 15. Transposition (Trans)
    if _allow("Trans"):
        if isinstance(f, BinOp) and f.op == "IMP":
            # (IMP p q) <-> (IMP (NOT q) (NOT p))
            if isinstance(f.left, Not) and isinstance(f.right, Not):
                results.append(("Trans", Imp(f.right.operand, f.left.operand)))
            else:
                results.append(("Trans", Imp(Not(f.right), Not(f.left))))

    # 16. Material Implication (Impl)
    if _allow("Impl"):
        if isinstance(f, BinOp) and f.op == "IMP":
            results.append(("Impl", Or(Not(f.left), f.right)))
        if isinstance(f, BinOp) and f.op == "OR" and isinstance(f.left, Not):
            results.append(("Impl", Imp(f.left.operand, f.right)))

    # 17. Material Equivalence (Equiv)
    if _allow("Equiv"):
        if isinstance(f, BinOp) and f.op == "IFF":
            p, q = f.left, f.right
            results.append(("Equiv", And(Imp(p, q), Imp(q, p))))
            results.append(("Equiv", Or(And(p, q), And(Not(p), Not(q)))))
        if (
            isinstance(f, BinOp)
            and f.op == "AND"
            and isinstance(f.left, BinOp)
            and f.left.op == "IMP"
            and isinstance(f.right, BinOp)
            and f.right.op == "IMP"
            and f.left.left == f.right.right
            and f.left.right == f.right.left
        ):
            results.append(("Equiv", Iff(f.left.left, f.left.right)))
        if (
            isinstance(f, BinOp)
            and f.op == "OR"
            and isinstance(f.left, BinOp)
            and f.left.op == "AND"
            and isinstance(f.right, BinOp)
            and f.right.op == "AND"
            and isinstance(f.right.left, Not)
            and isinstance(f.right.right, Not)
            and f.left.left == f.right.left.operand
            and f.left.right == f.right.right.operand
        ):
            results.append(("Equiv", Iff(f.left.left, f.left.right)))

    # 18. Exportation (Exp)
    if _allow("Exp"):
        if isinstance(f, BinOp) and f.op == "IMP" and isinstance(f.left, BinOp) and f.left.op == "AND":
            results.append(("Exp", Imp(f.left.left, Imp(f.left.right, f.right))))
        if isinstance(f, BinOp) and f.op == "IMP" and isinstance(f.right, BinOp) and f.right.op == "IMP":
            results.append(("Exp", Imp(And(f.left, f.right.left), f.right.right)))

    # 19. Tautology (Taut)
    if _allow("Taut"):
        if isinstance(f, BinOp) and f.op in ("OR", "AND") and f.left == f.right:
            results.append(("Taut", f.left))
        elif rule_filter is not None:
            results.append(("Taut", Or(f, f)))
            results.append(("Taut", And(f, f)))

    return results


def apply_replacement_rules(
    formula_or_str: Union[str, Formula],
    rule_code: Optional[str] = None,
) -> List[Dict[str, str]]:
    """
    Applies Part B Rules of Replacement context-freely to `formula` AND any of its sub-trees.
    Returns deduplicated list of `{rule, ast, copi, ascii}`.
    """
    f = parse_formula(formula_or_str)
    seen: Set[Tuple[str, Formula]] = set()
    out: List[Dict[str, str]] = []

    def _add(code: str, node: Formula):
        if node != f and (code, node) not in seen:
            seen.add((code, node))
            out.append({
                "rule": code,
                "ast": node.to_ast(),
                "copi": node.to_copi(),
                "ascii": node.to_ascii(),
            })

    def _recurse(node: Formula) -> List[Tuple[str, Formula]]:
        rewrites = list(_top_level_replacements(node, rule_code))
        if isinstance(node, Not):
            for c, sub in _recurse(node.operand):
                rewrites.append((c, Not(sub)))
        elif isinstance(node, BinOp):
            for c, sub_l in _recurse(node.left):
                rewrites.append((c, BinOp(node.op, sub_l, node.right)))
            for c, sub_r in _recurse(node.right):
                rewrites.append((c, BinOp(node.op, node.left, sub_r)))
        elif isinstance(node, ForAll):
            for c, sub_b in _recurse(node.body):
                rewrites.append((c, ForAll(node.var, sub_b)))
        elif isinstance(node, Exists):
            for c, sub_b in _recurse(node.body):
                rewrites.append((c, Exists(node.var, sub_b)))
        return rewrites

    for code, rewritten in _recurse(f):
        _add(code, rewritten)

    return out


# =============================================================================
# 5. Part A: Rules of Inference (Top-Level Forward-Chaining State Transitions)
# =============================================================================

def apply_inference_rules(
    lines: Sequence[Union[str, Formula]],
    goal: Optional[Union[str, Formula]] = None,
    include_conj: bool = True,
    include_abs: bool = False,
) -> List[Dict[str, Any]]:
    """
    Applies Part A Rules of Inference strictly to top-level proof lines.
    Returns candidate emitted lines: `{rule, citations, ast, copi, ascii, formula}`.
    """
    parsed = [parse_formula(x) for x in lines]
    existing = set(parsed)
    goal_f = parse_formula(goal) if goal is not None else None
    goal_subs = collect_subformulas(goal_f) if goal_f is not None else set()
    # Also allow Add to synthesize disjunctions needed as antecedents of active implications
    add_targets: Set[Formula] = set(goal_subs)
    for pf in parsed:
        if isinstance(pf, BinOp) and pf.op == "IMP":
            add_targets |= collect_subformulas(pf.left)
    active_constants = collect_free_constants(parsed + ([goal_f] if goal_f else []))

    emitted: List[Dict[str, Any]] = []
    seen_formulas: Set[Formula] = set()

    def _emit(rule: str, citations: List[int], f: Formula):
        if f in existing or f in seen_formulas:
            return
        seen_formulas.add(f)
        emitted.append({
            "rule": rule,
            "citations": citations,
            "ast": f.to_ast(),
            "copi": f.to_copi(),
            "ascii": f.to_ascii(),
            "formula": f,
        })

    n = len(parsed)

    # Single-line rules: Simp (7), Abs (6b), Add (9), UI (Universal Instantiation)
    for i, fi in enumerate(parsed, start=1):
        # 7. Simplification (Simp): (AND p q) => p
        if isinstance(fi, BinOp) and fi.op == "AND":
            _emit("Simp", [i], fi.left)

        # 6b. Absorption (Abs): (IMP p q) => (IMP p (AND p q))
        if include_abs and isinstance(fi, BinOp) and fi.op == "IMP":
            _emit("Abs", [i], Imp(fi.left, And(fi.left, fi.right)))

        # 9. Addition (Add): p => (OR p q), constrained to target goal / implication antecedent sub-formulas
        if add_targets:
            for target in add_targets:
                if isinstance(target, BinOp) and target.op == "OR":
                    if target.left == fi:
                        _emit("Add", [i], target)
                    elif target.right == fi:
                        _emit("Add", [i], Or(fi, target.left))
            for q in goal_subs:
                cand = Or(fi, q)
                if cand in goal_subs or (goal_f and cand == goal_f):
                    _emit("Add", [i], cand)

        # Universal Instantiation (UI): (FORALL x body) => body[x := c]
        if isinstance(fi, ForAll):
            for c in active_constants:
                _emit("UI", [i], substitute_var(fi.body, fi.var, c))

    # Two-line rules: MP (1), MT (2), HS (3), DS (4), CD (5), DD (6a), Conj (8)
    for i, fi in enumerate(parsed, start=1):
        for j, fj in enumerate(parsed, start=1):
            if i == j:
                continue

            # 1. Modus Ponens (MP): (IMP p q), p => q
            if isinstance(fi, BinOp) and fi.op == "IMP" and fi.left == fj:
                _emit("MP", [i, j], fi.right)

            # 2. Modus Tollens (MT): (IMP p q), (NOT q) => (NOT p)
            if isinstance(fi, BinOp) and fi.op == "IMP":
                if isinstance(fj, Not) and fj.operand == fi.right:
                    _emit("MT", [i, j], Not(fi.left))
                elif isinstance(fi.right, Not) and fi.right.operand == fj:
                    _emit("MT", [i, j], Not(fi.left))

            # 3. Hypothetical Syllogism (HS): (IMP p q), (IMP q r) => (IMP p r)
            if (
                isinstance(fi, BinOp)
                and fi.op == "IMP"
                and isinstance(fj, BinOp)
                and fj.op == "IMP"
                and fi.right == fj.left
            ):
                _emit("HS", [i, j], Imp(fi.left, fj.right))

            # 4. Disjunctive Syllogism (DS): (OR p q), (NOT p) => q
            if isinstance(fi, BinOp) and fi.op == "OR":
                if isinstance(fj, Not) and fj.operand == fi.left:
                    _emit("DS", [i, j], fi.right)
                elif isinstance(fi.left, Not) and fi.left.operand == fj:
                    _emit("DS", [i, j], fi.right)

            # 5. Constructive Dilemma (CD): (AND (IMP p q) (IMP r s)), (OR p r) => (OR q s)
            if (
                isinstance(fi, BinOp)
                and fi.op == "AND"
                and isinstance(fi.left, BinOp)
                and fi.left.op == "IMP"
                and isinstance(fi.right, BinOp)
                and fi.right.op == "IMP"
                and isinstance(fj, BinOp)
                and fj.op == "OR"
                and fj.left == fi.left.left
                and fj.right == fi.right.left
            ):
                _emit("CD", [i, j], Or(fi.left.right, fi.right.right))

            # 6a. Destructive Dilemma (DD): (AND (IMP p q) (IMP r s)), (OR (NOT q) (NOT s)) => (OR (NOT p) (NOT r))
            if (
                isinstance(fi, BinOp)
                and fi.op == "AND"
                and isinstance(fi.left, BinOp)
                and fi.left.op == "IMP"
                and isinstance(fi.right, BinOp)
                and fi.right.op == "IMP"
                and isinstance(fj, BinOp)
                and fj.op == "OR"
                and isinstance(fj.left, Not)
                and isinstance(fj.right, Not)
                and fj.left.operand == fi.left.right
                and fj.right.operand == fi.right.right
            ):
                _emit("DD", [i, j], Or(Not(fi.left.left), Not(fi.right.left)))

            # 8. Conjunction (Conj): p, q => (AND p q) — constrained to useful targets/dilemmas
            if include_conj:
                cand = And(fi, fj)
                is_goal_relevant = cand in goal_subs
                is_dilemma_pair = (
                    isinstance(fi, BinOp) and fi.op == "IMP"
                    and isinstance(fj, BinOp) and fj.op == "IMP"
                    and any(isinstance(k, BinOp) and k.op == "OR" for k in parsed)
                )
                if is_goal_relevant or is_dilemma_pair:
                    _emit("Conj", [i, j], cand)

    return emitted


# =============================================================================
# 6. Automated Forward-Chaining Copi Proof Engine (19 Rules + UI + CP + IP)
# =============================================================================

def _find_contradiction_pair(
    lines: List[Dict[str, Any]],
    seen: Dict[Formula, int],
) -> Optional[Tuple[int, int, Formula]]:
    """Returns (pos_line, neg_line, pos_formula) if both X and (NOT X) appear in `lines`."""
    for entry in lines:
        f = entry["formula"]
        if isinstance(f, Not) and f.operand in seen:
            return seen[f.operand], entry["line"], f.operand
        neg = Not(f)
        if neg in seen:
            return entry["line"], seen[neg], f
    return None


def _forward_chain_search(
    lines: List[Dict[str, Any]],
    seen: Dict[Formula, int],
    goal_f: Optional[Formula],
    max_new_lines: int,
    indent: int = 0,
    stop_on_contradiction: bool = False,
) -> Tuple[Optional[int], Optional[Tuple[int, int, Formula]]]:
    """
    Runs bounded forward-chaining (Part A Rules of Inference + Part B Rules of Replacement + UI).
    Mutates `lines` and `seen` in place.
    Returns `(goal_line_num_or_None, contradiction_tuple_or_None)`.
    """
    start_len = len(lines)
    if goal_f is not None and goal_f in seen:
        return seen[goal_f], None
    if stop_on_contradiction:
        contra = _find_contradiction_pair(lines, seen)
        if contra is not None:
            return None, contra

    max_rounds = 10
    for _round in range(max_rounds):
        added_any = False

        # Step A: Saturate Part A Rules of Inference
        for _inf_pass in range(6):
            inf_added = False
            current_formulas = [e["formula"] for e in lines]
            inferences = apply_inference_rules(
                current_formulas,
                goal=goal_f,
                include_conj=True,
                include_abs=False,
            )
            for cand in inferences:
                f = cand["formula"]
                if f in seen:
                    continue
                line_num = len(lines) + 1
                lines.append({
                    "line": line_num,
                    "formula": f,
                    "rule": cand["rule"],
                    "citations": cand["citations"],
                    "indent": indent,
                })
                seen[f] = line_num
                added_any = True
                inf_added = True
                if goal_f is not None and f == goal_f:
                    return line_num, None
                if stop_on_contradiction:
                    contra = _find_contradiction_pair(lines, seen)
                    if contra is not None:
                        return None, contra
                if len(lines) >= start_len + max_new_lines:
                    break
            if not inf_added or len(lines) >= start_len + max_new_lines:
                break

        if len(lines) >= start_len + max_new_lines:
            break

        # Step B: Bounded Part B Rules of Replacement
        priority_rules = ["DN", "DeM", "Com", "Equiv", "Impl", "Trans", "Exp", "Dist", "Assoc", "Taut"]
        snapshot_len = len(lines)
        rep_added_this_round = 0
        max_ast_len = max(80, (len(goal_f.to_ast()) * 2 + 24) if goal_f is not None else 96)

        for line_idx in range(1, snapshot_len + 1):
            src_f = lines[line_idx - 1]["formula"]
            for rule_code in priority_rules:
                rewrites = apply_replacement_rules(src_f, rule_code=rule_code)
                for rw in rewrites:
                    rw_f = parse_formula(rw["ast"])
                    if len(rw["ast"]) > max_ast_len:
                        continue
                    if rw_f in seen:
                        continue
                    is_goal = (goal_f is not None and rw_f == goal_f)
                    is_useful = (
                        is_goal
                        or rule_code in ("DN", "DeM", "Equiv", "Taut")
                        or (rule_code == "Com" and isinstance(src_f, BinOp) and src_f.op in ("AND", "OR"))
                        or (rule_code in ("Impl", "Trans", "Exp") and rep_added_this_round < 6)
                    )
                    if not is_useful:
                        continue
                    line_num = len(lines) + 1
                    lines.append({
                        "line": line_num,
                        "formula": rw_f,
                        "rule": rule_code,
                        "citations": [line_idx],
                        "indent": indent,
                    })
                    seen[rw_f] = line_num
                    added_any = True
                    rep_added_this_round += 1
                    if is_goal:
                        return line_num, None
                    if stop_on_contradiction:
                        contra = _find_contradiction_pair(lines, seen)
                        if contra is not None:
                            return None, contra
                    if rep_added_this_round >= 10 or len(lines) >= start_len + max_new_lines:
                        break
                if rep_added_this_round >= 10 or len(lines) >= start_len + max_new_lines:
                    break
            if rep_added_this_round >= 10 or len(lines) >= start_len + max_new_lines:
                break

        if not added_any:
            break

    return None, None


def _quick_is_sat_valid(premises: Sequence[Formula], conclusion: Formula) -> bool:
    """Fast SymPy SAT validity check used to gate CP/IP attempts on invalid arguments."""
    try:
        g_prems, g_conc, _ = _ground_quantified_formulas(premises, conclusion)
        atoms: List[Formula] = []
        for f in g_prems + [g_conc]:
            for a in collect_atoms(f):
                if a not in atoms:
                    atoms.append(a)
        sym_map = {a: SympySymbol(f"Q_{idx}") for idx, a in enumerate(atoms)}
        sp_prems = [_to_sympy(p, sym_map) for p in g_prems]
        sp_conc = _to_sympy(g_conc, sym_map)
        kb = SympyAnd(*sp_prems) if sp_prems else True
        return satisfiable(SympyAnd(kb, SympyNot(sp_conc))) is False
    except Exception:
        return True


def derive_copi_proof(
    premises: Sequence[Union[str, Formula]],
    conclusion: Union[str, Formula],
    max_derived_lines: int = 45,
    lemma_labels: Optional[Dict[str, str]] = None,
    allow_cp_ip: bool = True,
) -> Dict[str, Any]:
    """
    Runs a bounded natural deduction search using Copi's 19 Rules + UI,
    extended with Conditional Proof (CP), Indirect Proof / Reductio (IP),
    and optional Lemma citations for compositional hierarchical proofs.
    Prunes unused intermediate steps so the returned proof is minimal and readable.
    """
    prem_formulas = [parse_formula(p) for p in premises]
    goal_f = parse_formula(conclusion)
    lemma_map = lemma_labels or {}

    def _init_lines() -> Tuple[List[Dict[str, Any]], Dict[Formula, int]]:
        base_lines: List[Dict[str, Any]] = []
        base_seen: Dict[Formula, int] = {}
        for idx, pf in enumerate(prem_formulas, start=1):
            ast_key = pf.to_ast()
            lemma_tag = lemma_map.get(ast_key) or lemma_map.get(str(idx))
            rule_name = f"Premise ({lemma_tag})" if lemma_tag else "Premise"
            base_lines.append({
                "line": idx,
                "formula": pf,
                "rule": rule_name,
                "citations": [],
                "indent": 0,
            })
            base_seen.setdefault(pf, idx)
        return base_lines, base_seen

    def _build_trimmed_proof(
        all_lines: List[Dict[str, Any]],
        target_line_num: int,
        keep_lines: Optional[Set[int]] = None,
    ) -> List[Dict[str, Any]]:
        needed: Set[int] = set(keep_lines or set())
        stack = [target_line_num]
        while stack:
            ln = stack.pop()
            if ln in needed or ln < 1 or ln > len(all_lines):
                continue
            needed.add(ln)
            entry = all_lines[ln - 1]
            for c in entry["citations"]:
                stack.append(c)

        for i in range(1, len(prem_formulas) + 1):
            needed.add(i)

        ordered = sorted(needed)
        remap = {old: new for new, old in enumerate(ordered, start=1)}
        trimmed = []
        for old in ordered:
            e = all_lines[old - 1]
            cits = [remap[c] for c in e["citations"] if c in remap]
            if e.get("span_rule") and len(cits) == 2:
                just = f"{cits[0]}-{cits[1]} {e['rule']}"
            elif not cits:
                just = e["rule"]
            else:
                just = f"{', '.join(map(str, cits))} {e['rule']}"
            trimmed.append({
                "line": remap[old],
                "copi": e["formula"].to_copi(),
                "ast": e["formula"].to_ast(),
                "ascii": e["formula"].to_ascii(),
                "rule": e["rule"],
                "citations": cits,
                "indent": int(e.get("indent", 0)),
                "justification": just,
            })
        return trimmed

    # 1. Direct Forward-Chaining Proof
    lines, seen = _init_lines()
    if goal_f in seen:
        steps = _build_trimmed_proof(lines, seen[goal_f])
        return {
            "proved": True,
            "method": "direct",
            "steps": steps,
            "message": "Conclusion is directly given among the premises.",
        }

    found_line, _ = _forward_chain_search(lines, seen, goal_f, max_derived_lines, indent=0)
    if found_line is not None:
        steps = _build_trimmed_proof(lines, found_line)
        return {
            "proved": True,
            "method": "direct",
            "steps": steps,
            "message": f"Formal Copi derivation found in {len(steps)} lines.",
        }

    # 2. Conditional Proof (CP) & Indirect Proof (IP) — gated by fast SAT validity
    if allow_cp_ip and _quick_is_sat_valid(prem_formulas, goal_f):
        # 2a. Conditional Proof (CP): if goal is (IMP A B), assume A and derive B
        if isinstance(goal_f, BinOp) and goal_f.op == "IMP":
            cp_lines, cp_seen = _init_lines()
            assume_num = len(cp_lines) + 1
            cp_lines.append({
                "line": assume_num,
                "formula": goal_f.left,
                "rule": "ACP (Assumption)",
                "citations": [],
                "indent": 1,
            })
            cp_seen.setdefault(goal_f.left, assume_num)
            sub_target, _ = _forward_chain_search(
                cp_lines, cp_seen, goal_f.right, max_derived_lines, indent=1
            )
            if sub_target is not None:
                discharge_num = len(cp_lines) + 1
                cp_lines.append({
                    "line": discharge_num,
                    "formula": goal_f,
                    "rule": "CP",
                    "citations": [assume_num, sub_target],
                    "span_rule": True,
                    "indent": 0,
                })
                steps = _build_trimmed_proof(cp_lines, discharge_num, keep_lines={assume_num, sub_target})
                return {
                    "proved": True,
                    "method": "CP",
                    "steps": steps,
                    "message": f"Formal Copi Conditional Proof (CP) found in {len(steps)} lines.",
                }

        # 2b. Indirect Proof (IP / Reductio ad Absurdum): assume ~goal and derive contradiction
        ip_lines, ip_seen = _init_lines()
        ip_assume = goal_f.operand if isinstance(goal_f, Not) else Not(goal_f)
        assume_num = len(ip_lines) + 1
        ip_lines.append({
            "line": assume_num,
            "formula": ip_assume,
            "rule": "AIP (Assumption)",
            "citations": [],
            "indent": 1,
        })
        ip_seen.setdefault(ip_assume, assume_num)
        _, contra = _forward_chain_search(
            ip_lines, ip_seen, None, max_derived_lines, indent=1, stop_on_contradiction=True
        )
        if contra is not None:
            pos_ln, neg_ln, pos_f = contra
            contra_num = len(ip_lines) + 1
            ip_lines.append({
                "line": contra_num,
                "formula": And(pos_f, Not(pos_f)),
                "rule": "Conj",
                "citations": [pos_ln, neg_ln],
                "indent": 1,
            })
            discharge_num = len(ip_lines) + 1
            ip_lines.append({
                "line": discharge_num,
                "formula": goal_f,
                "rule": "IP",
                "citations": [assume_num, contra_num],
                "span_rule": True,
                "indent": 0,
            })
            steps = _build_trimmed_proof(ip_lines, discharge_num, keep_lines={assume_num, contra_num})
            return {
                "proved": True,
                "method": "IP",
                "steps": steps,
                "message": f"Formal Copi Indirect Proof (IP / Reductio) found in {len(steps)} lines.",
            }

    # Return premises + sample derived lines even if goal not proved
    return {
        "proved": False,
        "method": "none",
        "steps": [
            {
                "line": e["line"],
                "copi": e["formula"].to_copi(),
                "ast": e["formula"].to_ast(),
                "ascii": e["formula"].to_ascii(),
                "rule": e["rule"],
                "citations": e["citations"],
                "indent": int(e.get("indent", 0)),
                "justification": e["rule"] if not e["citations"] else f"{', '.join(map(str, e['citations']))} {e['rule']}",
            }
            for e in lines[: len(prem_formulas) + 8]
        ],
        "message": "No Copi derivation reached the conclusion (argument may be invalid or require an unstated bridge premise).",
    }


# =============================================================================
# 7. Copi 2^n Truth Table Validity Tester (with SymPy SAT Cross-Check)
# =============================================================================

def _ground_quantified_formulas(
    premises: Sequence[Formula],
    conclusion: Formula,
) -> Tuple[List[Formula], Formula, List[str]]:
    """
    If any formula uses (FORALL x ...) or (EXISTS x ...), instantiates it over
    active domain constants (or a witness constant `a` if none appear) so a
    propositional Copi truth table over ground atomic sentences can be evaluated.
    """
    all_f = list(premises) + [conclusion]
    if not any(has_quantifiers(f) for f in all_f):
        return list(premises), conclusion, []

    constants = collect_free_constants(all_f)
    notes: List[str] = []
    if not constants:
        constants = ["a"]
        notes.append("Introduced witness individual constant 'a' for domain instantiation.")
    else:
        notes.append(f"Instantiated quantifiers over active domain constants: {', '.join(constants)}.")

    def _expand(node: Formula) -> Formula:
        if isinstance(node, ForAll):
            insts = [_expand(substitute_var(node.body, node.var, c)) for c in constants]
            acc = insts[0]
            for nxt in insts[1:]:
                acc = And(acc, nxt)
            return acc
        if isinstance(node, Exists):
            insts = [_expand(substitute_var(node.body, node.var, c)) for c in constants]
            acc = insts[0]
            for nxt in insts[1:]:
                acc = Or(acc, nxt)
            return acc
        if isinstance(node, Not):
            return Not(_expand(node.operand))
        if isinstance(node, BinOp):
            return BinOp(node.op, _expand(node.left), _expand(node.right))
        return node

    return [_expand(p) for p in premises], _expand(conclusion), notes


def _eval_formula(f: Formula, valuation: Dict[Formula, bool]) -> bool:
    if isinstance(f, (Prop, Pred)):
        return bool(valuation[f])
    if isinstance(f, Not):
        return not _eval_formula(f.operand, valuation)
    if isinstance(f, BinOp):
        lv = _eval_formula(f.left, valuation)
        rv = _eval_formula(f.right, valuation)
        if f.op == "AND":
            return lv and rv
        if f.op == "OR":
            return lv or rv
        if f.op == "IMP":
            return (not lv) or rv
        if f.op == "IFF":
            return lv == rv
    raise ValueError(f"Cannot truth-evaluate ungrounded node: {f.to_ast()}")


def _to_sympy(f: Formula, sym_map: Dict[Formula, SympySymbol]):
    if isinstance(f, (Prop, Pred)):
        return sym_map[f]
    if isinstance(f, Not):
        return SympyNot(_to_sympy(f.operand, sym_map))
    if isinstance(f, BinOp):
        l = _to_sympy(f.left, sym_map)
        r = _to_sympy(f.right, sym_map)
        if f.op == "AND":
            return SympyAnd(l, r)
        if f.op == "OR":
            return SympyOr(l, r)
        if f.op == "IMP":
            return SympyImplies(l, r)
        if f.op == "IFF":
            return SympyEquiv(l, r)
    raise ValueError(f"Unsupported node for SymPy conversion: {f.to_ast()}")


def build_truth_table(
    premises: Sequence[Union[str, Formula]],
    conclusion: Union[str, Formula],
    max_vars_full_table: int = 7,
) -> Dict[str, Any]:
    """
    Constructs an Copi-style truth table mapping every truth-value combination
    (2^n rows for n variables), evaluating each premise alongside the conclusion,
    highlighting critical (all-premises-true) rows, and identifying any counterexamples.
    """
    raw_premises = [parse_formula(p) for p in premises]
    raw_conclusion = parse_formula(conclusion)

    g_premises, g_conclusion, inst_notes = _ground_quantified_formulas(raw_premises, raw_conclusion)

    # Collect ordered unique atomic variables across grounded premises & conclusion
    atoms: List[Formula] = []
    for f in g_premises + [g_conclusion]:
        for a in collect_atoms(f):
            if a not in atoms:
                atoms.append(a)

    atom_labels = [a.to_copi() for a in atoms]
    n_vars = len(atoms)
    total_rows = 2 ** n_vars if n_vars <= 20 else -1

    # Always perform exact SymPy SAT check (works even for > max_vars_full_table)
    sym_map = {a: SympySymbol(f"V_{idx}") for idx, a in enumerate(atoms)}
    inv_sym_map = {f"V_{idx}": a.to_copi() for idx, a in enumerate(atoms)}
    sp_premises = [_to_sympy(p, sym_map) for p in g_premises]
    sp_conclusion = _to_sympy(g_conclusion, sym_map)
    kb = SympyAnd(*sp_premises) if sp_premises else True
    sat_counter = satisfiable(SympyAnd(kb, SympyNot(sp_conclusion)))
    sat_valid = (sat_counter is False)

    rows: List[Dict[str, Any]] = []
    critical_rows: List[int] = []
    counterexample_rows: List[Dict[str, Any]] = []
    truncated = False

    if n_vars <= max_vars_full_table:
        # Copi standard ordering: True before False (T, T, ... down to F, F, ...)
        for row_idx, combo in enumerate(itertools.product([True, False], repeat=n_vars), start=1):
            val_map = dict(zip(atoms, combo))
            prem_vals = [_eval_formula(p, val_map) for p in g_premises]
            conc_val = _eval_formula(g_conclusion, val_map)
            is_critical = all(prem_vals) if prem_vals else True
            is_counter = is_critical and (not conc_val)

            if is_critical:
                critical_rows.append(row_idx)
            if is_counter:
                counterexample_rows.append({
                    "row": row_idx,
                    "assignment": {a.to_copi(): val_map[a] for a in atoms},
                })

            rows.append({
                "row": row_idx,
                "vars": [bool(v) for v in combo],
                "premises": prem_vals,
                "conclusion": conc_val,
                "is_critical": is_critical,
                "is_counterexample": is_counter,
            })
        is_valid = (len(counterexample_rows) == 0)
    else:
        truncated = True
        is_valid = sat_valid
        if not sat_valid and isinstance(sat_counter, dict):
            assign = {inv_sym_map[str(k)]: bool(v) for k, v in sat_counter.items() if str(k) in inv_sym_map}
            for lbl in atom_labels:
                assign.setdefault(lbl, False)
            counterexample_rows.append({"row": 1, "assignment": assign})

    if is_valid:
        if len(critical_rows) == 0 and not truncated:
            explanation = (
                "VALID (Vacuously): No critical row exists where all premises are simultaneously True "
                "(the premises are mutually inconsistent)."
            )
        else:
            explanation = (
                f"VALID: Across all {total_rows} truth-value combinations, every critical row "
                f"({len(critical_rows)} row(s) with all premises True) also yields a True conclusion."
                if not truncated
                else f"VALID (SAT Verified): Across all 2^{n_vars} truth assignments, no counterexample exists."
            )
    else:
        first_ce = counterexample_rows[0]["assignment"] if counterexample_rows else {}
        ce_str = ", ".join(f"{k}={'T' if v else 'F'}" for k, v in first_ce.items())
        explanation = (
            f"INVALID: Found {len(counterexample_rows)} counterexample row(s) where all premises are True "
            f"but the conclusion is False (e.g., {ce_str})."
        )

    return {
        "valid": is_valid,
        "verdict": "VALID" if is_valid else "INVALID",
        "variables": atom_labels,
        "variable_count": n_vars,
        "total_rows": total_rows,
        "truncated": truncated,
        "premises_headers": [p.to_copi() for p in g_premises],
        "premises_ast": [p.to_ast() for p in g_premises],
        "conclusion_header": g_conclusion.to_copi(),
        "conclusion_ast": g_conclusion.to_ast(),
        "rows": rows,
        "critical_row_numbers": critical_rows,
        "critical_row_count": len(critical_rows),
        "counterexamples": counterexample_rows,
        "instantiation_notes": inst_notes,
        "explanation": explanation,
    }


def audit_global_consistency_and_core(
    labeled_premises: Sequence[Tuple[str, Union[str, Formula]]],
    conclusion: Optional[Union[str, Formula]] = None,
    max_core_items: int = 60,
) -> Dict[str, Any]:
    """
    Performs a document-wide SymPy SAT audit across an arbitrary number of
    labeled premises (node_id, formula) and an optional final conclusion:
    - Checks global consistency (detects contradictions across distant sections)
    - If inconsistent, extracts a Minimal Unsatisfiable Core (conflicting node IDs)
    - If consistent and a conclusion is given, checks global entailment and extracts
      a Minimal Supporting Core (which foundation premises actually drive the conclusion)
      plus unused/tangential premise IDs or a counterexample assignment.
    """
    parsed_items: List[Tuple[str, Formula]] = []
    for node_id, raw_f in labeled_premises:
        try:
            parsed_items.append((str(node_id), parse_formula(raw_f)))
        except Exception:
            continue

    if not parsed_items:
        return {
            "checked": False,
            "consistent": True,
            "entails_conclusion": None,
            "verdict": "NO_PREMISES",
            "conflict_core_ids": [],
            "supporting_core_ids": [],
            "unused_premise_ids": [],
            "counterexample": None,
            "explanation": "No formal premises available for global SAT audit.",
        }

    conc_f = parse_formula(conclusion) if conclusion is not None else None
    dummy_conc = conc_f if conc_f is not None else parsed_items[0][1]
    raw_prems = [f for _, f in parsed_items]
    g_prems, g_conc, inst_notes = _ground_quantified_formulas(raw_prems, dummy_conc)

    atoms: List[Formula] = []
    for f in g_prems + ([g_conc] if conc_f is not None else []):
        for a in collect_atoms(f):
            if a not in atoms:
                atoms.append(a)

    sym_map = {a: SympySymbol(f"G_{idx}") for idx, a in enumerate(atoms)}
    inv_sym_map = {f"G_{idx}": a.to_copi() for idx, a in enumerate(atoms)}
    sp_items: List[Tuple[str, Any]] = [
        (parsed_items[i][0], _to_sympy(g_prems[i], sym_map))
        for i in range(len(parsed_items))
    ]
    sp_conc = _to_sympy(g_conc, sym_map) if conc_f is not None else None

    all_kb = SympyAnd(*(expr for _, expr in sp_items))
    sat_kb = satisfiable(all_kb)
    is_consistent = sat_kb is not False

    if not is_consistent:
        # Extract Minimal Unsatisfiable Core (MUS) via greedy deletion
        core_indices = list(range(len(sp_items)))
        if len(core_indices) <= max_core_items:
            for idx in list(core_indices):
                trial = [i for i in core_indices if i != idx]
                if not trial:
                    continue
                if satisfiable(SympyAnd(*(sp_items[i][1] for i in trial))) is False:
                    core_indices = trial
        conflict_ids = [sp_items[i][0] for i in core_indices]
        return {
            "checked": True,
            "consistent": False,
            "entails_conclusion": True if conc_f is not None else None,
            "verdict": "INCONSISTENT",
            "variable_count": len(atoms),
            "premise_count": len(sp_items),
            "conflict_core_ids": conflict_ids,
            "supporting_core_ids": [],
            "unused_premise_ids": [],
            "counterexample": None,
            "instantiation_notes": inst_notes,
            "explanation": (
                f"CONTRADICTION DETECTED: Premises {', '.join(conflict_ids)} cannot all be true simultaneously."
            ),
        }

    if sp_conc is None:
        return {
            "checked": True,
            "consistent": True,
            "entails_conclusion": None,
            "verdict": "CONSISTENT",
            "variable_count": len(atoms),
            "premise_count": len(sp_items),
            "conflict_core_ids": [],
            "supporting_core_ids": [],
            "unused_premise_ids": [],
            "counterexample": None,
            "instantiation_notes": inst_notes,
            "explanation": f"CONSISTENT: All {len(sp_items)} base premises are jointly satisfiable across {len(atoms)} atomic symbol(s).",
        }

    # Check global entailment: KB ∧ ~Conclusion unsatisfiable?
    sat_counter = satisfiable(SympyAnd(all_kb, SympyNot(sp_conc)))
    entails = sat_counter is False

    if entails:
        core_indices = list(range(len(sp_items)))
        if len(core_indices) <= max_core_items:
            for idx in list(core_indices):
                trial = [i for i in core_indices if i != idx]
                trial_kb = SympyAnd(*(sp_items[i][1] for i in trial)) if trial else True
                if satisfiable(SympyAnd(trial_kb, SympyNot(sp_conc))) is False:
                    core_indices = trial
        core_set = set(core_indices)
        supporting_ids = [sp_items[i][0] for i in core_indices]
        unused_ids = [sp_items[i][0] for i in range(len(sp_items)) if i not in core_set]
        return {
            "checked": True,
            "consistent": True,
            "entails_conclusion": True,
            "verdict": "VALID",
            "variable_count": len(atoms),
            "premise_count": len(sp_items),
            "conflict_core_ids": [],
            "supporting_core_ids": supporting_ids,
            "unused_premise_ids": unused_ids,
            "counterexample": None,
            "instantiation_notes": inst_notes,
            "explanation": (
                f"GLOBALLY VALID & CONSISTENT: {len(supporting_ids)} minimal supporting premise(s) "
                f"({', '.join(supporting_ids)}) entail the final conclusion"
                + (f"; {len(unused_ids)} premise(s) are non-essential." if unused_ids else ".")
            ),
        }

    ce_assign: Dict[str, bool] = {}
    if isinstance(sat_counter, dict):
        for k, v in sat_counter.items():
            if str(k) in inv_sym_map:
                ce_assign[inv_sym_map[str(k)]] = bool(v)
    for a in atoms:
        ce_assign.setdefault(a.to_copi(), False)
    ce_preview = ", ".join(f"{k}={'T' if v else 'F'}" for k, v in list(ce_assign.items())[:8])
    return {
        "checked": True,
        "consistent": True,
        "entails_conclusion": False,
        "verdict": "GAP_OR_INVALID",
        "variable_count": len(atoms),
        "premise_count": len(sp_items),
        "conflict_core_ids": [],
        "supporting_core_ids": [],
        "unused_premise_ids": [],
        "counterexample": ce_assign,
        "instantiation_notes": inst_notes,
        "explanation": (
            f"PREMISES CONSISTENT, BUT FINAL CONCLUSION NOT STRICTLY ENTAILED: "
            f"Missing bridge premise(s) or invalid leap (counterexample: {ce_preview})."
        ),
    }


# =============================================================================
# 8. Reference Catalog (Copi Symbols + 19 Rules Part A & Part B)
# =============================================================================

def get_copi_reference_catalog() -> Dict[str, Any]:
    return {
        "symbols": [
            {"copi": "~", "meaning": "Negation", "ascii": "NOT", "ast": "(NOT p)"},
            {"copi": "•", "meaning": "Conjunction", "ascii": "AND", "ast": "(AND p q)"},
            {"copi": "∨", "meaning": "Disjunction", "ascii": "OR", "ast": "(OR p q)"},
            {"copi": "⊃", "meaning": "Material Conditional", "ascii": "IMP", "ast": "(IMP p q)"},
            {"copi": "≡", "meaning": "Material Biconditional", "ascii": "IFF", "ast": "(IFF p q)"},
            {"copi": "(x)", "meaning": "Universal Quantifier", "ascii": "FORALL", "ast": "(FORALL x (P x))"},
            {"copi": "(∃x)", "meaning": "Existential Quantifier", "ascii": "EXISTS", "ast": "(EXISTS x (P x))"},
        ],
        "rules_of_inference": [
            {"num": 1, "code": "MP", "name": "Modus Ponens", "copi": "p ⊃ q, p ∴ q", "match": "Line_i: (IMP p q), Line_j: p", "emit": "q"},
            {"num": 2, "code": "MT", "name": "Modus Tollens", "copi": "p ⊃ q, ~q ∴ ~p", "match": "Line_i: (IMP p q), Line_j: (NOT q)", "emit": "(NOT p)"},
            {"num": 3, "code": "HS", "name": "Hypothetical Syllogism", "copi": "p ⊃ q, q ⊃ r ∴ p ⊃ r", "match": "Line_i: (IMP p q), Line_j: (IMP q r)", "emit": "(IMP p r)"},
            {"num": 4, "code": "DS", "name": "Disjunctive Syllogism", "copi": "p ∨ q, ~p ∴ q", "match": "Line_i: (OR p q), Line_j: (NOT p)", "emit": "q"},
            {"num": 5, "code": "CD", "name": "Constructive Dilemma", "copi": "(p ⊃ q) • (r ⊃ s), p ∨ r ∴ q ∨ s", "match": "Line_i: (AND (IMP p q) (IMP r s)), Line_j: (OR p r)", "emit": "(OR q s)"},
            {"num": 6, "code": "DD", "name": "Destructive Dilemma", "copi": "(p ⊃ q) • (r ⊃ s), ~q ∨ ~s ∴ ~p ∨ ~r", "match": "Line_i: (AND (IMP p q) (IMP r s)), Line_j: (OR (NOT q) (NOT s))", "emit": "(OR (NOT p) (NOT r))"},
            {"num": "6b", "code": "Abs", "name": "Absorption", "copi": "p ⊃ q ∴ p ⊃ (p • q)", "match": "Line_i: (IMP p q)", "emit": "(IMP p (AND p q))"},
            {"num": 7, "code": "Simp", "name": "Simplification", "copi": "p • q ∴ p", "match": "Line_i: (AND p q)", "emit": "p"},
            {"num": 8, "code": "Conj", "name": "Conjunction", "copi": "p, q ∴ p • q", "match": "Line_i: p, Line_j: q", "emit": "(AND p q)"},
            {"num": 9, "code": "Add", "name": "Addition", "copi": "p ∴ p ∨ q", "match": "Line_i: p, Target_Subformula: q", "emit": "(OR p q)"},
        ],
        "rules_of_replacement": [
            {"num": 10, "code": "DeM", "name": "De Morgan's Theorems", "copi": "~(p • q) ≡ (~p ∨ ~q) ; ~(p ∨ q) ≡ (~p • ~q)", "ast": "(NOT (AND p q)) <-> (OR (NOT p) (NOT q)) ; (NOT (OR p q)) <-> (AND (NOT p) (NOT q))"},
            {"num": 11, "code": "Com", "name": "Commutation", "copi": "(p ∨ q) ≡ (q ∨ p) ; (p • q) ≡ (q • p)", "ast": "(OR p q) <-> (OR q p) ; (AND p q) <-> (AND q p)"},
            {"num": 12, "code": "Assoc", "name": "Association", "copi": "[p ∨ (q ∨ r)] ≡ [(p ∨ q) ∨ r] ; [p • (q • r)] ≡ [(p • q) • r]", "ast": "(OR p (OR q r)) <-> (OR (OR p q) r) ; (AND p (AND q r)) <-> (AND (AND p q) r)"},
            {"num": 13, "code": "Dist", "name": "Distribution", "copi": "[p • (q ∨ r)] ≡ [(p • q) ∨ (p • r)] ; [p ∨ (q • r)] ≡ [(p ∨ q) • (p ∨ r)]", "ast": "(AND p (OR q r)) <-> (OR (AND p q) (AND p r)) ; (OR p (AND q r)) <-> (AND (OR p q) (OR p r))"},
            {"num": 14, "code": "DN", "name": "Double Negation", "copi": "p ≡ ~~p", "ast": "p <-> (NOT (NOT p))"},
            {"num": 15, "code": "Trans", "name": "Transposition", "copi": "(p ⊃ q) ≡ (~q ⊃ ~p)", "ast": "(IMP p q) <-> (IMP (NOT q) (NOT p))"},
            {"num": 16, "code": "Impl", "name": "Material Implication", "copi": "(p ⊃ q) ≡ (~p ∨ q)", "ast": "(IMP p q) <-> (OR (NOT p) q)"},
            {"num": 17, "code": "Equiv", "name": "Material Equivalence", "copi": "(p ≡ q) ≡ [(p ⊃ q) • (q ⊃ p)] ; (p ≡ q) ≡ [(p • q) ∨ (~p • ~q)]", "ast": "(IFF p q) <-> (AND (IMP p q) (IMP q p)) ; (IFF p q) <-> (OR (AND p q) (AND (NOT p) (NOT q)))"},
            {"num": 18, "code": "Exp", "name": "Exportation", "copi": "[(p • q) ⊃ r] ≡ [p ⊃ (q ⊃ r)]", "ast": "(IMP (AND p q) r) <-> (IMP p (IMP q r))"},
            {"num": 19, "code": "Taut", "name": "Tautology", "copi": "p ≡ (p ∨ p) ; p ≡ (p • p)", "ast": "p <-> (OR p p) ; p <-> (AND p p)"},
        ],
    }
