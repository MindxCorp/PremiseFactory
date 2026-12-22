# premise_factory/pipeline.py
"""
Layer 2: Multi-Layer Premise Extraction, Simplification & Consistent Document-Wide
Entity/Symbol Resolution Pipeline.

Architecture:
- Layer 1 (Input Ingestion): Context-preserving blocks via `text_extractor`.
- Layer 2 (Statement & Entity Layer):
    2a. Sentence/clause segmentation preserving discourse & argument markers.
    2b. Hedging/rhetorical filler stripping & logical form simplification.
    2c. Document-wide EntityRegistry ensuring identical entities, predicates,
        and atomic propositions ALWAYS map to the exact same symbol across all
        arguments and chained conclusions in the document.
- Layer 3 (Symbolic Formalization & Verification):
    3a. Copi symbolic form (~, •, ∨, ⊃, ≡, (x), (∃x)), normalized ASCII tokens,
        and S-expression AST nodes via `copi_engine`.
    3b. Multi-argument & chained final conclusion detection.
    3c. Per-argument and chained 2^n Copi Truth Table validity check + 19-Rule Proof.
- Optional LLM Enhancement:
    Uses PremiseFactory's standalone LLM client (`premise_factory.llm_client`) in `auto`
    or `llm` mode with strict AST verification and automatic fallback to the deterministic engine.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from premise_factory.text_extractor import DocumentExtraction
from premise_factory.copi_engine import (
    Formula,
    Prop,
    Pred,
    Not,
    And,
    Or,
    Imp,
    Iff,
    ForAll,
    Exists,
    parse_formula,
    build_truth_table,
    derive_copi_proof,
)
from premise_factory.academic_profile import analyze_academic_structure
from premise_factory.hierarchy import (
    _emit_progress,
    build_deterministic_hierarchy,
    format_macro_premises_text,
    format_macro_symbolic_views,
    run_llm_hierarchical_extraction,
    verify_and_finalize_hierarchy,
)


# =============================================================================
# 1. Linguistic Normalization, Filler Stripping & Pluralization Helpers
# =============================================================================

_CONCLUSION_PREFIX_PATTERNS = [
    r"^(?:and\s+)?therefore\b[,:\s]*",
    r"^(?:and\s+)?thus\b[,:\s]*",
    r"^(?:and\s+)?hence\b[,:\s]*",
    r"^(?:and\s+)?consequently\b[,:\s]*",
    r"^(?:and\s+)?accordingly\b[,:\s]*",
    r"^(?:and\s+)?as\s+a\s+result\b[,:\s]*",
    r"^(?:and\s+)?so\b[,:\s]+",
    r"^(?:in\s+conclusion|ultimately|overall|finally|to\s+conclude)\b[,:\s]*(?:therefore|thus|hence|so)?[,:\s]*",
    r"^(?:it\s+follows(?:\s+logically|\s+necessarily)?\s+that)\b[,:\s]*",
    r"^(?:we\s+(?:can\s+|must\s+)?conclude\s+that)\b[,:\s]*",
    r"^(?:this\s+(?:shows|proves|implies|demonstrates)\s+that)\b[,:\s]*",
    r"^(?:conclusion)\s*[:\-]\s*",
    r"^(?:∴|\.:)\s*",
]

_PREMISE_PREFIX_PATTERNS = [
    r"^(?:premise\s*\d*\s*[:\-])\s*",
    r"^(?:given\s+(?:that)?)\b[,:\s]*",
    r"^(?:assuming\s+(?:that)?)\b[,:\s]*",
    r"^(?:suppose\s+(?:that)?)\b[,:\s]*",
    r"^(?:since|because|for|moreover|furthermore|additionally|also|in\s+addition|next|first|second|third)\b[,:\s]+",
]

_HEDGE_PREFIX_PATTERNS = [
    r"^as\s+far\s+as\s+we\s+know\b[,:\s]*",
    r"^we\s+(?:all\s+)?know\s+(?:that)?\b[,:\s]*",
    r"^it\s+is\s+(?:well\s+known|widely\s+accepted|commonly\s+known|clear|obvious|evident|true|certain|established)\s+that\b[,:\s]*",
    r"^(?:clearly|obviously|evidently|certainly|undoubtedly|in\s+fact|indeed|after\s+all|of\s+course|frankly|basically|essentially|arguably|presumably|apparently|generally\s+speaking)\b[,:\s]*",
    r"^everyone\s+knows\s+(?:that)?\b[,:\s]*",
    r"^scientists\s+(?:agree|know)\s+that\b[,:\s]*",
    r"^studies\s+show\s+that\b[,:\s]*",
]

_INLINE_HEDGES = re.compile(
    r"\b(?:definitely|certainly|clearly|obviously|undoubtedly|necessarily|surely|absolutely|truly|actually|really|basically|simply)\b\s*",
    re.IGNORECASE,
)

_IRREGULAR_PLURALS = {
    "human": "humans",
    "person": "people",
    "man": "men",
    "woman": "women",
    "child": "children",
    "mortal": "mortals",
    "mammal": "mammals",
    "animal": "animals",
    "bird": "birds",
    "fish": "fish",
    "mouse": "mice",
    "goose": "geese",
    "foot": "feet",
    "tooth": "teeth",
    "analysis": "analyses",
    "criterion": "criteria",
    "phenomenon": "phenomena",
    "datum": "data",
    "entity": "entities",
    "city": "cities",
    "policy": "policies",
    "theory": "theories",
    "premise": "premises",
    "citizen": "citizens",
    "student": "students",
    "scientist": "scientists",
    "philosopher": "philosophers",
    "politician": "politicians",
}


def _pluralize_noun(word: str) -> str:
    w = word.strip()
    if not w:
        return w
    low = w.lower()
    if low in _IRREGULAR_PLURALS:
        return _IRREGULAR_PLURALS[low]
    if low.endswith("s") and not low.endswith(("ss", "us", "is")):
        return w
    if low.endswith("y") and len(low) > 2 and low[-2] not in "aeiou":
        return w[:-1] + "ies"
    if low.endswith(("s", "x", "z", "ch", "sh")):
        return w + "es"
    return w + "s"


def _singularize_noun(word: str) -> str:
    w = word.strip().lower()
    for sg, pl in _IRREGULAR_PLURALS.items():
        if w == pl:
            return sg
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("es") and len(w) > 4 and w[-3] in ("s", "x", "z", "h"):
        return w[:-2]
    if w.endswith("s") and len(w) > 3 and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


def _strip_hedges_and_markers(sentence: str) -> Tuple[str, bool, bool, List[str]]:
    """
    Returns (cleaned_statement, is_conclusion, is_final_hint, stripped_tags).
    """
    s = sentence.strip()
    is_conclusion = False
    is_final_hint = False
    stripped: List[str] = []

    # Check if strong final-conclusion phrasing is present
    if re.match(r"^(?:in\s+conclusion|ultimately|overall|finally|to\s+conclude|therefore,\s*finally)\b", s, re.IGNORECASE):
        is_final_hint = True

    # Iteratively strip leading conclusion/premise/hedge prefixes
    changed = True
    while changed:
        changed = False
        for pat in _CONCLUSION_PREFIX_PATTERNS:
            m = re.match(pat, s, re.IGNORECASE)
            if m:
                stripped.append(m.group(0).strip())
                s = s[m.end():].strip()
                is_conclusion = True
                changed = True
                break
        if changed:
            continue
        for pat in _PREMISE_PREFIX_PATTERNS:
            m = re.match(pat, s, re.IGNORECASE)
            if m:
                stripped.append(m.group(0).strip())
                s = s[m.end():].strip()
                changed = True
                break
        if changed:
            continue
        for pat in _HEDGE_PREFIX_PATTERNS:
            m = re.match(pat, s, re.IGNORECASE)
            if m:
                stripped.append(m.group(0).strip())
                s = s[m.end():].strip()
                changed = True
                break

    # Remove inline filler adverbs (e.g., "Socrates is definitely mortal" -> "Socrates is mortal")
    s_no_hedge = _INLINE_HEDGES.sub("", s)
    s_no_hedge = re.sub(r"\s{2,}", " ", s_no_hedge).strip()
    s_no_hedge = re.sub(r"\s+([.,;!?])", r"\1", s_no_hedge)
    return s_no_hedge, is_conclusion, is_final_hint, stripped


def _ensure_period(s: str) -> str:
    s = s.strip()
    if not s:
        return s
    if s[-1] not in ".!?":
        s += "."
    return s[0].upper() + s[1:]


def _split_sentences_from_blocks(extraction: DocumentExtraction) -> List[Dict[str, Any]]:
    """Splits document text blocks into ordered raw statements preserving section context."""
    raw_items: List[Dict[str, Any]] = []
    stmt_idx = 0

    for block in extraction.blocks:
        if block.kind == "heading":
            continue
        # First split by explicit newlines (important for premise lists & syllogisms)
        lines = [ln.strip() for ln in block.text.split("\n") if ln.strip()]
        for ln in lines:
            # Strip leading numbering like "1. " or "(a) " or "- "
            ln_clean = re.sub(r"^(?:[-*•]|\(?\d+[.)]|\([a-z]\))\s+", "", ln).strip()
            if not ln_clean:
                continue
            # Split multi-sentence lines on . ! ? followed by space + uppercase/symbol
            # Protect common abbreviations (Dr., Mr., Mrs., Ms., Prof., e.g., i.e., vs., etc.)
            protected = re.sub(
                r"\b(Dr|Mr|Mrs|Ms|Prof|St|Jr|Sr|vs|etc|e\.g|i\.e)\.",
                r"\1<DOT>",
                ln_clean,
            )
            parts = re.split(r"(?<=[.!?])\s+(?=[A-Z~(∃\"'0-9])", protected)
            for part in parts:
                part = part.replace("<DOT>", ".").strip()
                if not part or len(part) < 3:
                    continue
                # Skip pure questions unless rhetorical; keep declarative/logical sentences
                if part.endswith("?") and not re.search(r"\b(does it follow|valid|invalid)\b", part, re.IGNORECASE):
                    continue
                stmt_idx += 1
                raw_items.append({
                    "id": stmt_idx,
                    "block_index": block.index,
                    "section": block.section,
                    "raw_text": part,
                })
    return raw_items


# =============================================================================
# 2. Document-Wide Consistent Entity & Symbol Registry
# =============================================================================

_STOPWORDS = {
    "the", "a", "an", "that", "this", "these", "those", "is", "are", "was", "were",
    "be", "been", "being", "to", "of", "in", "on", "at", "by", "for", "with", "it",
    "there", "does", "do", "did", "will", "would", "can", "could", "should", "has",
    "have", "had", "not", "no", "never", "neither", "nor",
}


def _normalize_stem(token: str) -> str:
    t = re.sub(r"[^a-z0-9]", "", token.lower())
    if len(t) > 5 and t.endswith("ing"):
        t = t[:-3]
    elif len(t) > 4 and t.endswith("ed"):
        t = t[:-2]
    elif len(t) > 4 and t.endswith("ies"):
        t = t[:-3] + "y"
    elif len(t) > 3 and t.endswith("s") and not t.endswith(("ss", "us", "is")):
        t = t[:-1]
    return t


def _content_signature(phrase: str) -> Tuple[str, Set[str]]:
    clean = re.sub(r"[^a-z0-9\s]", " ", phrase.lower())
    tokens = [t for t in clean.split() if t]
    stems = {_normalize_stem(t) for t in tokens if t not in _STOPWORDS and len(t) > 1}
    if not stems:
        stems = {_normalize_stem(t) for t in tokens if t}
    canonical = " ".join(sorted(stems))
    return canonical, stems


class EntityRegistry:
    """
    Maintains a single consistent mapping of:
    - Propositional variables (P, Q, R, S, ... or mnemonic uppercase letters)
    - First-order Predicates (H(x), M(x), ...)
    - Individual Constants (s = Socrates, ...)
    across ALL arguments and conclusions in a document.
    """

    def __init__(self):
        self.propositions: Dict[str, Dict[str, Any]] = {}  # symbol -> {symbol, description, canonical, stems}
        self.predicates: Dict[str, Dict[str, Any]] = {}    # symbol -> {symbol, stem, description, singular, plural}
        self.constants: Dict[str, Dict[str, Any]] = {}     # symbol -> {symbol, name, canonical}
        self._used_upper: Set[str] = set()
        self._used_lower: Set[str] = {"x", "y", "z"}  # reserve bound quantifier vars

    def _allocate_upper(self, hint: str, fallback_pool: str = "PQRSTUVWXYZABCDEFGHIJKLMNO") -> str:
        # Prefer first alphabetic letter of meaningful hint if unused
        words = [w for w in re.findall(r"[A-Za-z]+", hint) if w.lower() not in _STOPWORDS]
        candidates = []
        if words:
            candidates.append(words[0][0].upper())
            if len(words) > 1:
                candidates.append(words[-1][0].upper())
        for ch in candidates:
            if ch not in self._used_upper:
                self._used_upper.add(ch)
                return ch
        for ch in fallback_pool:
            if ch not in self._used_upper:
                self._used_upper.add(ch)
                return ch
        idx = 1
        while f"P{idx}" in self._used_upper:
            idx += 1
        sym = f"P{idx}"
        self._used_upper.add(sym)
        return sym

    def _allocate_lower(self, name: str) -> str:
        clean = re.sub(r"[^a-z]", "", name.lower())
        if clean and clean[0] not in self._used_lower:
            ch = clean[0]
            self._used_lower.add(ch)
            return ch
        for ch in "abcdefghijklmnopqrstuvw":
            if ch not in self._used_lower:
                self._used_lower.add(ch)
                return ch
        idx = 1
        while f"c{idx}" in self._used_lower:
            idx += 1
        sym = f"c{idx}"
        self._used_lower.add(sym)
        return sym

    def get_or_register_predicate(self, term: str) -> str:
        """Registers a unary predicate like 'human' -> H (consistent across 'human' / 'humans')."""
        clean = re.sub(r"^(?:a|an|the)\s+", "", term.strip(), flags=re.IGNORECASE).strip(" .,:;")
        sg = _singularize_noun(clean)
        stem = _normalize_stem(sg)
        for sym, info in self.predicates.items():
            if info["stem"] == stem or info["singular"] == sg:
                return sym
        sym = self._allocate_upper(sg)
        self.predicates[sym] = {
            "symbol": sym,
            "kind": "predicate",
            "notation": f"{sym}(x)",
            "stem": stem,
            "singular": sg,
            "plural": _pluralize_noun(sg),
            "description": f"x is {sg}",
        }
        return sym

    def get_or_register_constant(self, name: str) -> str:
        """Registers an individual constant like 'Socrates' -> s."""
        clean = name.strip(" .,:;")
        canon = clean.lower()
        for sym, info in self.constants.items():
            if info["canonical"] == canon:
                return sym
        sym = self._allocate_lower(clean)
        self.constants[sym] = {
            "symbol": sym,
            "kind": "constant",
            "notation": sym,
            "name": clean,
            "canonical": canon,
            "description": clean,
        }
        return sym

    def get_or_register_proposition(self, clause: str) -> str:
        """Registers a propositional statement with stem-similarity matching for document consistency."""
        clean = clause.strip(" .,:;").strip()
        canon, stems = _content_signature(clean)

        # Exact canonical or high Jaccard stem overlap (>= 0.72) reuses same symbol
        best_sym = None
        best_score = 0.0
        for sym, info in self.propositions.items():
            if info["canonical"] == canon:
                return sym
            other_stems = info["stems"]
            if stems and other_stems:
                inter = len(stems & other_stems)
                union = len(stems | other_stems)
                score = inter / union if union else 0.0
                if score >= 0.72 and score > best_score:
                    best_score = score
                    best_sym = sym
        if best_sym:
            return best_sym

        sym = self._allocate_upper(clean, fallback_pool="PQRSTUVWXYZABCDEFGHIJKLMNO")
        pretty = clean[0].upper() + clean[1:] if clean else sym
        self.propositions[sym] = {
            "symbol": sym,
            "kind": "proposition",
            "notation": sym,
            "description": pretty,
            "canonical": canon,
            "stems": stems,
        }
        return sym

    def to_list(self) -> List[Dict[str, str]]:
        entries: List[Dict[str, str]] = []
        for info in self.predicates.values():
            entries.append({
                "symbol": info["notation"],
                "kind": "predicate",
                "meaning": info["description"],
            })
        for info in self.constants.values():
            entries.append({
                "symbol": info["symbol"],
                "kind": "constant",
                "meaning": info["description"],
            })
        for info in self.propositions.values():
            entries.append({
                "symbol": info["symbol"],
                "kind": "proposition",
                "meaning": info["description"],
            })
        return entries


# =============================================================================
# 3. Deterministic Logical Form Parser (Natural Language -> Simplified + Copi AST)
# =============================================================================

def _strip_clause_negation(clause: str) -> Tuple[bool, str]:
    """Detects whether a simple atomic clause is negated and returns (is_negated, positive_clause)."""
    c = clause.strip(" .,:;")
    low = c.lower()

    # Prefix negations: "it is not the case that P", "not P", "it is false that P"
    for pat in (
        r"^it\s+is\s+not\s+(?:the\s+case|true)\s+that\s+(.+)$",
        r"^it\s+is\s+false\s+that\s+(.+)$",
        r"^not\s+(?:that\s+)?(.+)$",
    ):
        m = re.match(pat, c, re.IGNORECASE)
        if m:
            return True, m.group(1).strip()

    # Auxiliary verb negations inside clause:
    # "the failover did not complete" -> "the failover completes" (or base form matched by stem!)
    neg_patterns = [
        (r"\b(is|are|was|were|will|would|can|could|should|has|have|had)\s+not\b", r"\1"),
        (r"\b(isn't|aren't|wasn't|weren't)\b", "is"),
        (r"\b(won't)\b", "will"),
        (r"\b(can't|cannot)\b", "can"),
        (r"\b(couldn't)\b", "could"),
        (r"\b(shouldn't)\b", "should"),
        (r"\b(hasn't|haven't|hadn't)\b", "has"),
        (r"\b(?:does|do|did)\s+not\s+", ""),
        (r"\b(?:doesn't|don't|didn't)\s+", ""),
        (r"\bnever\s+", ""),
    ]
    for pat, repl in neg_patterns:
        if re.search(pat, c, re.IGNORECASE):
            pos = re.sub(pat, repl, c, count=1, flags=re.IGNORECASE)
            pos = re.sub(r"\s{2,}", " ", pos).strip()
            return True, pos

    if low.startswith("no ") and " is " not in low and " are " not in low:
        return True, c[3:].strip()

    return False, c


def _try_parse_categorical_or_pred(stmt: str, registry: EntityRegistry) -> Optional[Tuple[str, Formula]]:
    """
    Recognizes categorical & predicate-logic patterns:
    - Universal Affirmative: "every human is mortal" / "all humans are mortal" / "any human is mortal"
        -> "All humans are mortals." + (FORALL x (IMP (H x) (M x)))
    - Universal Negative: "no human is immortal" / "no humans are immortal"
        -> "No humans are immortals." + (FORALL x (IMP (H x) (NOT (I x))))
    - Existential: "some humans are philosophers" / "some human is mortal"
        -> "Some humans are philosophers." + (EXISTS x (AND (H x) (P x)))
    - Individual Instantiation: "Socrates is a human" / "Socrates is mortal" / "Socrates is not mortal"
        -> "Socrates is human." + (H s)  or  (NOT (M s))
    """
    s = stmt.strip(" .")

    # 1. Universal Affirmative: Every/All/Any/Each <Subj> is/are [a/an] <Pred>
    m = re.match(
        r"^(?:every|all|any|each)\s+([A-Za-z][A-Za-z\s\-]{1,35}?)\s+(?:is|are)\s+(?:a\s+|an\s+)?([A-Za-z][A-Za-z\s\-]{1,35})$",
        s,
        re.IGNORECASE,
    )
    if m and not re.search(r"\b(if|or|and|then|unless|because|not)\b", s, re.IGNORECASE):
        subj_raw = m.group(1).strip()
        pred_raw = m.group(2).strip()
        # Keep predicate phrase concise (1-3 words)
        if len(subj_raw.split()) <= 3 and len(pred_raw.split()) <= 3:
            p_subj = registry.get_or_register_predicate(subj_raw)
            p_pred = registry.get_or_register_predicate(pred_raw)
            subj_pl = registry.predicates[p_subj]["plural"]
            pred_pl = registry.predicates[p_pred]["plural"]
            simplified = f"All {subj_pl} are {pred_pl}."
            formula = ForAll("x", Imp(Pred(p_subj, ("x",)), Pred(p_pred, ("x",))))
            return simplified, formula

    # 2. Universal Negative: No <Subj> is/are [a/an] <Pred>
    m = re.match(
        r"^no\s+([A-Za-z][A-Za-z\s\-]{1,35}?)\s+(?:is|are)\s+(?:a\s+|an\s+)?([A-Za-z][A-Za-z\s\-]{1,35})$",
        s,
        re.IGNORECASE,
    )
    if m and not re.search(r"\b(if|or|and|then)\b", s, re.IGNORECASE):
        subj_raw = m.group(1).strip()
        pred_raw = m.group(2).strip()
        if len(subj_raw.split()) <= 3 and len(pred_raw.split()) <= 3:
            p_subj = registry.get_or_register_predicate(subj_raw)
            p_pred = registry.get_or_register_predicate(pred_raw)
            subj_pl = registry.predicates[p_subj]["plural"]
            pred_pl = registry.predicates[p_pred]["plural"]
            simplified = f"No {subj_pl} are {pred_pl}."
            formula = ForAll("x", Imp(Pred(p_subj, ("x",)), Not(Pred(p_pred, ("x",)))))
            return simplified, formula

    # 3. Existential: Some <Subj> is/are [not] [a/an] <Pred>
    m = re.match(
        r"^(?:some|at\s+least\s+one)\s+([A-Za-z][A-Za-z\s\-]{1,35}?)\s+(?:is|are)\s+(not\s+)?(?:a\s+|an\s+)?([A-Za-z][A-Za-z\s\-]{1,35})$",
        s,
        re.IGNORECASE,
    )
    if m and not re.search(r"\b(if|or|then)\b", s, re.IGNORECASE):
        subj_raw = m.group(1).strip()
        neg = bool(m.group(2))
        pred_raw = m.group(3).strip()
        if len(subj_raw.split()) <= 3 and len(pred_raw.split()) <= 3:
            p_subj = registry.get_or_register_predicate(subj_raw)
            p_pred = registry.get_or_register_predicate(pred_raw)
            subj_pl = registry.predicates[p_subj]["plural"]
            pred_pl = registry.predicates[p_pred]["plural"]
            pred_node: Formula = Pred(p_pred, ("x",))
            if neg:
                simplified = f"Some {subj_pl} are not {pred_pl}."
                pred_node = Not(pred_node)
            else:
                simplified = f"Some {subj_pl} are {pred_pl}."
            formula = Exists("x", And(Pred(p_subj, ("x",)), pred_node))
            return simplified, formula

    # 4. Individual Predicate Instantiation: "<ProperNoun> is [not] [a/an] <Pred>"
    # Triggers cleanly when a predicate already exists OR proper noun + simple predicate
    m = re.match(
        r"^([A-Z][a-zA-Z0-9_'\-]{1,25})\s+is\s+(not\s+)?(?:a\s+|an\s+)?([A-Za-z][A-Za-z\-]{1,30})$",
        s,
    )
    if m:
        indiv = m.group(1).strip()
        neg = bool(m.group(2))
        pred_raw = m.group(3).strip()
        if indiv.lower() not in {"it", "there", "this", "that", "he", "she", "everyone", "someone", "nothing", "everything"}:
            # Use predicate logic if any predicate is already registered or predicate matches an entity class
            pred_stem = _normalize_stem(_singularize_noun(pred_raw))
            matches_known_pred = any(info["stem"] == pred_stem for info in registry.predicates.values())
            if matches_known_pred or registry.predicates:
                c_sym = registry.get_or_register_constant(indiv)
                p_sym = registry.get_or_register_predicate(pred_raw)
                pred_sg = registry.predicates[p_sym]["singular"]
                if neg:
                    simplified = f"{indiv} is not {pred_sg}."
                    formula = Not(Pred(p_sym, (c_sym,)))
                else:
                    simplified = f"{indiv} is {pred_sg}."
                    formula = Pred(p_sym, (c_sym,))
                return simplified, formula

    return None


def _lowercase_clause_start(clause: str) -> str:
    """Lowercases the leading word of a subordinate clause unless it looks like a proper noun."""
    c = clause.strip()
    if not c:
        return c
    first_word = c.split()[0]
    common_non_proper = {
        "the", "a", "an", "it", "all", "no", "some", "both", "either", "neither",
        "if", "client", "system", "cluster", "server", "database", "primary",
        "failover", "backup", "network", "user", "users", "memory", "data",
        "heavy", "light", "energy", "water", "rain", "street", "people",
    }
    if first_word.lower() in common_non_proper:
        return c[0].lower() + c[1:]
    return c


def _parse_nl_to_formula(stmt: str, registry: EntityRegistry, depth: int = 0) -> Tuple[str, Formula]:
    """
    Recursively translates a cleaned natural language statement into:
    (simplified_logical_english, Copi Formula AST)
    while registering all entities/propositions consistently in `registry`.
    """
    s = stmt.strip().strip(".")
    if not s:
        p = registry.get_or_register_proposition("statement")
        return "Statement.", Prop(p)

    # Direct symbolic formula supplied inline? (e.g. "P -> Q" or "(IMP P Q)")
    if re.match(r"^(?:[A-Z~(\[]|FORALL|EXISTS|NOT|AND|OR|IMP|IFF)", s) and (
        re.search(r"(->|⊃|→|<->|≡|↔|∨|•|∧|\(IMP|\(AND|\(OR|\(NOT|\(IFF|\(FORALL|\(EXISTS)", s)
        or re.match(r"^~?[A-Z][0-9]?$", s)
    ):
        try:
            f = parse_formula(s)
            return f.to_copi(), f
        except Exception:
            pass

    if depth > 4:
        is_neg, pos = _strip_clause_negation(s)
        sym = registry.get_or_register_proposition(pos)
        return (_ensure_period(s), Not(Prop(sym)) if is_neg else Prop(sym))

    # 1. Categorical / First-Order Predicate statements
    cat = _try_parse_categorical_or_pred(s, registry)
    if cat is not None:
        return cat

    # 2. Biconditional: "A if and only if B" / "A iff B"
    m = re.match(r"^(.+?)\s+(?:if\s+and\s+only\s+if|iff)\s+(.+)$", s, re.IGNORECASE)
    if m:
        l_txt, l_f = _parse_nl_to_formula(m.group(1), registry, depth + 1)
        r_txt, r_f = _parse_nl_to_formula(m.group(2), registry, depth + 1)
        lt = l_txt.rstrip(".")
        rt = r_txt.rstrip(".")
        rt = rt[0].lower() + rt[1:] if rt else rt
        return f"{lt} if and only if {rt}.", Iff(l_f, r_f)

    # 3. Material Conditional: "If A, [then] B" / "Whenever A, B"
    m = re.match(r"^(?:if|whenever|when)\s+(.+?)(?:,\s*then\s+|\s+then\s+|,\s+)(.+)$", s, re.IGNORECASE)
    if m:
        l_txt, l_f = _parse_nl_to_formula(m.group(1), registry, depth + 1)
        r_txt, r_f = _parse_nl_to_formula(m.group(2), registry, depth + 1)
        lt_low = _lowercase_clause_start(l_txt.rstrip("."))
        rt_low = _lowercase_clause_start(r_txt.rstrip("."))
        return f"If {lt_low}, then {rt_low}.", Imp(l_f, r_f)

    # 4. Conditional variants: "A implies B" / "A only if B"
    m = re.match(r"^(.+?)\s+(?:implies\s+(?:that\s+)?|only\s+if|leads\s+to)\s+(.+)$", s, re.IGNORECASE)
    if m:
        l_txt, l_f = _parse_nl_to_formula(m.group(1), registry, depth + 1)
        r_txt, r_f = _parse_nl_to_formula(m.group(2), registry, depth + 1)
        lt = l_txt.rstrip(".")
        rt = r_txt.rstrip(".")
        return f"If {lt[0].lower() + lt[1:] if lt else lt}, then {rt[0].lower() + rt[1:] if rt else rt}.", Imp(l_f, r_f)

    # 5. Reversed conditional: "B if A" / "B provided that A"
    m = re.match(r"^(.+?)\s+(?:provided\s+that|if)\s+(.+)$", s, re.IGNORECASE)
    if m and not s.lower().startswith("if "):
        r_txt, r_f = _parse_nl_to_formula(m.group(1), registry, depth + 1)
        l_txt, l_f = _parse_nl_to_formula(m.group(2), registry, depth + 1)
        lt = l_txt.rstrip(".")
        rt = r_txt.rstrip(".")
        return f"If {lt[0].lower() + lt[1:] if lt else lt}, then {rt[0].lower() + rt[1:] if rt else rt}.", Imp(l_f, r_f)

    # 6. Neither A nor B  => ~(A ∨ B)
    m = re.match(r"^neither\s+(.+?)\s+nor\s+(.+)$", s, re.IGNORECASE)
    if m:
        l_txt, l_f = _parse_nl_to_formula(m.group(1), registry, depth + 1)
        r_txt, r_f = _parse_nl_to_formula(m.group(2), registry, depth + 1)
        lt = l_txt.rstrip(".")
        rt = r_txt.rstrip(".")
        return f"Neither {lt[0].lower() + lt[1:]} nor {rt[0].lower() + rt[1:]}.", Not(Or(l_f, r_f))

    # 7. Unless: "A unless B" => (~B ⊃ A) / (A ∨ B)
    m = re.match(r"^(.+?)\s+unless\s+(.+)$", s, re.IGNORECASE)
    if m:
        l_txt, l_f = _parse_nl_to_formula(m.group(1), registry, depth + 1)
        r_txt, r_f = _parse_nl_to_formula(m.group(2), registry, depth + 1)
        lt = l_txt.rstrip(".")
        rt = r_txt.rstrip(".")
        return f"Either {lt[0].lower() + lt[1:]} or {rt[0].lower() + rt[1:]}.", Or(l_f, r_f)

    # 8. Disjunction: "Either A or B" / "A or B"
    m = re.match(r"^(?:either\s+)?(.+?)\s+or\s+(.+)$", s, re.IGNORECASE)
    if m and len(m.group(1).split()) >= 2 and len(m.group(2).split()) >= 2:
        l_txt, l_f = _parse_nl_to_formula(m.group(1), registry, depth + 1)
        r_txt, r_f = _parse_nl_to_formula(m.group(2), registry, depth + 1)
        lt = l_txt.rstrip(".")
        rt = r_txt.rstrip(".")
        return f"Either {lt[0].lower() + lt[1:]} or {rt[0].lower() + rt[1:]}.", Or(l_f, r_f)

    # 9. Conjunction: "Both A and B" / "A and B" (clausal conjunction: both halves have >= 2 words)
    m = re.match(r"^(?:both\s+)?(.+?)\s+(?:and|but)\s+(.+)$", s, re.IGNORECASE)
    if m and len(m.group(1).split()) >= 2 and len(m.group(2).split()) >= 2:
        # Avoid splitting noun phrases like "Alice and Bob are friends"
        if re.search(r"\b(is|are|was|were|has|have|had|will|can|does|do|did|[a-z]+s|[a-z]+ed)\b", m.group(1), re.IGNORECASE) and re.search(
            r"\b(is|are|was|were|has|have|had|will|can|does|do|did|[a-z]+s|[a-z]+ed)\b", m.group(2), re.IGNORECASE
        ):
            l_txt, l_f = _parse_nl_to_formula(m.group(1), registry, depth + 1)
            r_txt, r_f = _parse_nl_to_formula(m.group(2), registry, depth + 1)
            lt = l_txt.rstrip(".")
            rt = r_txt.rstrip(".")
            return f"{lt}, and {rt[0].lower() + rt[1:]}.", And(l_f, r_f)

    # 10. Negated atomic or positive atomic proposition
    is_neg, pos = _strip_clause_negation(s)
    sym = registry.get_or_register_proposition(pos)
    if is_neg:
        return _ensure_period(s), Not(Prop(sym))
    return _ensure_period(pos), Prop(sym)


# =============================================================================
# 4. Deterministic Multi-Argument & Chained Conclusion Assembler
# =============================================================================

def _run_deterministic_pipeline(extraction: DocumentExtraction) -> Dict[str, Any]:
    raw_items = _split_sentences_from_blocks(extraction)
    registry = EntityRegistry()

    layer2_statements: List[Dict[str, Any]] = []
    for item in raw_items:
        cleaned, is_conc, is_final_hint, stripped_tags = _strip_hedges_and_markers(item["raw_text"])
        if not cleaned or len(cleaned) < 2:
            continue
        simplified, formula = _parse_nl_to_formula(cleaned, registry)
        layer2_statements.append({
            "id": len(layer2_statements) + 1,
            "block_index": item["block_index"],
            "section": item["section"],
            "raw_text": item["raw_text"],
            "stripped_markers": stripped_tags,
            "simplified_text": simplified,
            "role": "conclusion" if is_conc else "premise",
            "is_final_hint": is_final_hint,
            "formula": formula,
            "copi": formula.to_copi(),
            "ast": formula.to_ast(),
            "ascii": formula.to_ascii(),
        })

    # Group into one or more arguments; handle chained conclusions across arguments
    arguments: List[Dict[str, Any]] = []
    current_premises: List[Dict[str, Any]] = []
    prior_conclusions: Dict[str, int] = {}  # ast -> argument_id

    for idx, st in enumerate(layer2_statements):
        if st["role"] == "conclusion":
            # If no direct premises accumulated for this conclusion (e.g., a final conclusion
            # synthesized from preceding conclusions!), pull preceding conclusions as its premises
            chained_from: List[int] = []
            arg_premises = list(current_premises)

            if not arg_premises and arguments:
                # Synthesize premises for a bare final conclusion from preceding conclusions
                # plus any prior connecting premises that mention this conclusion's symbols.
                conc_syms = set(re.findall(r"\b[A-Z][A-Za-z0-9_]*\b", st["ast"]))
                added_asts = set()
                for prev_arg in arguments:
                    for pp in prev_arg.get("premises", []):
                        pp_syms = set(re.findall(r"\b[A-Z][A-Za-z0-9_]*\b", pp["ast"]))
                        if (pp_syms & conc_syms) and pp["ast"] not in added_asts:
                            arg_premises.append({
                                **pp,
                                "role": "premise",
                                "chained_from_argument": prev_arg["argument_id"],
                            })
                            added_asts.add(pp["ast"])
                            if prev_arg["argument_id"] not in chained_from:
                                chained_from.append(prev_arg["argument_id"])
                    if prev_arg.get("conclusion") and prev_arg["conclusion"]["ast"] not in added_asts:
                        arg_premises.append({
                            **prev_arg["conclusion"],
                            "role": "premise",
                            "chained_from_argument": prev_arg["argument_id"],
                        })
                        added_asts.add(prev_arg["conclusion"]["ast"])
                        if prev_arg["argument_id"] not in chained_from:
                            chained_from.append(prev_arg["argument_id"])
            else:
                # Check if any premise in this argument matches a previous argument's conclusion
                existing_asts = {p["ast"] for p in arg_premises}
                for p in arg_premises:
                    if p["ast"] in prior_conclusions:
                        prev_id = prior_conclusions[p["ast"]]
                        p["chained_from_argument"] = prev_id
                        if prev_id not in chained_from:
                            chained_from.append(prev_id)
                # Also carry forward any earlier argument conclusion or connecting premise
                # whose symbols bridge into this argument's premises or conclusion
                if arguments:
                    conc_syms = set(re.findall(r"\b[A-Z][A-Za-z0-9_]*\b", st["ast"]))
                    curr_syms = set(re.findall(r"\b[A-Z][A-Za-z0-9_]*\b", " ".join(p["ast"] for p in arg_premises)))
                    for prev_arg in arguments:
                        # Pull any earlier conditional/connecting premise that mentions this conclusion's symbols
                        for pp in prev_arg.get("premises", []):
                            if pp["ast"] in existing_asts:
                                continue
                            pp_syms = set(re.findall(r"\b[A-Z][A-Za-z0-9_]*\b", pp["ast"]))
                            if (pp_syms & conc_syms) and len(pp_syms) >= 2:
                                arg_premises.append({
                                    **pp,
                                    "role": "premise",
                                })
                                existing_asts.add(pp["ast"])
                                curr_syms |= pp_syms
                    for prev_arg in arguments:
                        prev_conc = prev_arg.get("conclusion")
                        if not prev_conc or prev_conc["ast"] in existing_asts:
                            continue
                        prev_syms = set(re.findall(r"\b[A-Z][A-Za-z0-9_]*\b", prev_conc["ast"]))
                        if prev_syms & curr_syms:
                            arg_premises.insert(0, {
                                **prev_conc,
                                "role": "premise",
                                "chained_from_argument": prev_arg["argument_id"],
                            })
                            existing_asts.add(prev_conc["ast"])
                            if prev_arg["argument_id"] not in chained_from:
                                chained_from.append(prev_arg["argument_id"])

            arg_id = len(arguments) + 1
            prior_conclusions[st["ast"]] = arg_id
            arguments.append({
                "argument_id": arg_id,
                "title": f"Argument {arg_id}" + (f" ({st['section']})" if st["section"] and st["section"] != "Main" else ""),
                "premises": arg_premises,
                "conclusion": st,
                "chained_from_arguments": chained_from,
                "is_final_conclusion": bool(st["is_final_hint"]),
            })
            current_premises = []
        else:
            current_premises.append(st)

    # If leftover statements remain without an explicit conclusion marker:
    if current_premises:
        if not arguments:
            # Treat last statement as candidate conclusion if >= 2 statements
            if len(current_premises) >= 2:
                conc = dict(current_premises[-1])
                conc["role"] = "conclusion"
                arguments.append({
                    "argument_id": 1,
                    "title": "Argument 1 (Inferred Conclusion)",
                    "premises": current_premises[:-1],
                    "conclusion": conc,
                    "chained_from_arguments": [],
                    "is_final_conclusion": True,
                })
            else:
                arguments.append({
                    "argument_id": 1,
                    "title": "Extracted Premise",
                    "premises": current_premises,
                    "conclusion": None,
                    "chained_from_arguments": [],
                    "is_final_conclusion": False,
                })
        else:
            # Remaining premises after final argument
            arguments.append({
                "argument_id": len(arguments) + 1,
                "title": f"Additional Statements (Group {len(arguments) + 1})",
                "premises": current_premises,
                "conclusion": None,
                "chained_from_arguments": [],
                "is_final_conclusion": False,
            })

    # Mark last argument with a conclusion as final conclusion if none explicitly tagged
    concluding_args = [a for a in arguments if a.get("conclusion")]
    if concluding_args and not any(a["is_final_conclusion"] for a in concluding_args):
        concluding_args[-1]["is_final_conclusion"] = True

    return {
        "engine": "deterministic_copi_extractor",
        "registry": registry.to_list(),
        "layer2_statements": [
            {k: v for k, v in s.items() if k != "formula"} for s in layer2_statements
        ],
        "arguments": arguments,
    }


# =============================================================================
# 5. Optional LLM Deep Semantic Extraction (with Strict Copi AST Validation)
# =============================================================================

_LLM_EXTRACTION_SYSTEM_PROMPT = """You are the Premise Factory Symbolic Logic Extractor, trained in Copi's Symbolic Logic.
Your task is to analyze raw text blocks and perform a 3-layer extraction:
1. Extract raw logical claims while discarding rhetorical hedges, filler words, and non-argumentative commentary.
2. Simplify each statement into crisp, canonical logical English (simple or compound form).
   Example:
     Input: "As far as we know, every human is mortal. We know that Socrates is a human. And so, Socrates is definitely mortal."
     Premises: ["All humans are mortals.", "Socrates is human."]
     Conclusion: "Socrates is mortal."
3. Maintain ONE consistent document-wide symbol table across ALL arguments and conclusions in the document.
   The same entity, predicate, or proposition MUST ALWAYS receive the exact same symbol everywhere.
4. Translate every premise and conclusion into strict Copi AST S-expression format:
   - Negation (~):              (NOT p)
   - Conjunction (•):           (AND p q)
   - Disjunction (∨):           (OR p q)
   - Material Conditional (⊃):  (IMP p q)
   - Material Biconditional (≡):(IFF p q)
   - Universal Quantifier (x):  (FORALL x (IMP (H x) (M x)))
   - Existential Quantifier:    (EXISTS x (AND (H x) (M x)))
   - Propositional atom:        P, Q, R, S, ... (uppercase single letters or short identifiers)
   - Predicate application:     (H s), (M x) (uppercase predicate, lowercase constant/var)

Return STRICTLY valid JSON (no markdown fences, no commentary) matching this exact schema:
{
  "entity_registry": [
    {"symbol": "H(x)", "kind": "predicate", "meaning": "x is human"},
    {"symbol": "s", "kind": "constant", "meaning": "Socrates"},
    {"symbol": "P", "kind": "proposition", "meaning": "It rains"}
  ],
  "arguments": [
    {
      "argument_id": 1,
      "title": "Argument 1",
      "chained_from_arguments": [],
      "is_final_conclusion": true,
      "premises": [
        {"raw_text": "...", "simplified_text": "All humans are mortals.", "ast": "(FORALL x (IMP (H x) (M x)))"}
      ],
      "conclusion": {"raw_text": "...", "simplified_text": "Socrates is mortal.", "ast": "(M s)"}
    }
  ]
}"""


def _try_llm_extraction(extraction: DocumentExtraction) -> Optional[Dict[str, Any]]:
    """
    Attempts semantic extraction using PremiseFactory's standalone `llm_client`.
    Returns None if LLM provider is disabled (`none`), offline, or output fails strict AST validation.
    """
    from premise_factory.llm_client import has_active_llm, request_chat_completion, strip_think_tags

    ready, _ = has_active_llm()
    if not ready:
        return None

    # Keep prompt bounded to context-preserving blocks
    blocks_text = "\n".join(
        f"[Block {b.index} | Section: {b.section} | {b.kind}] {b.text}"
        for b in extraction.blocks[:40]
    )[:8000]

    user_prompt = (
        f"Document Title: {extraction.title}\n"
        f"Analyze the following context-preserving text blocks, extract all arguments (including sub-arguments and chained final conclusions), "
        f"maintain consistent symbols across the entire document, and return STRICT JSON.\n\n"
        f"{blocks_text}"
    )

    raw_reply, meta = request_chat_completion(
        system_prompt=_LLM_EXTRACTION_SYSTEM_PROMPT,
        user_prompt=user_prompt,
    )
    if not raw_reply:
        return None

    provider = meta.get("provider", "llm")
    model = meta.get("model", "")

    cleaned = strip_think_tags(raw_reply)
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    m = re.search(r"\{[\s\S]*\}", cleaned)
    if not m:
        return None

    try:
        parsed = json.loads(m.group(0))
    except Exception:
        return None

    raw_args = parsed.get("arguments")
    if not isinstance(raw_args, list) or not raw_args:
        return None

    # Strictly validate & canonicalize every AST via copi_engine.parse_formula
    validated_args: List[Dict[str, Any]] = []
    layer2_statements: List[Dict[str, Any]] = []
    stmt_counter = 0

    for idx, arg in enumerate(raw_args, start=1):
        val_prems = []
        for p in arg.get("premises") or []:
            ast_str = str(p.get("ast") or "").strip()
            f = parse_formula(ast_str)  # raises if malformed -> triggers clean fallback
            stmt_counter += 1
            entry = {
                "id": stmt_counter,
                "raw_text": str(p.get("raw_text") or p.get("simplified_text") or "").strip(),
                "simplified_text": _ensure_period(str(p.get("simplified_text") or "")),
                "role": "premise",
                "copi": f.to_copi(),
                "ast": f.to_ast(),
                "ascii": f.to_ascii(),
            }
            val_prems.append(entry)
            layer2_statements.append(entry)

        val_conc = None
        c_raw = arg.get("conclusion")
        if isinstance(c_raw, dict) and c_raw.get("ast"):
            cf = parse_formula(str(c_raw["ast"]))
            stmt_counter += 1
            val_conc = {
                "id": stmt_counter,
                "raw_text": str(c_raw.get("raw_text") or c_raw.get("simplified_text") or "").strip(),
                "simplified_text": _ensure_period(str(c_raw.get("simplified_text") or "")),
                "role": "conclusion",
                "copi": cf.to_copi(),
                "ast": cf.to_ast(),
                "ascii": cf.to_ascii(),
            }
            layer2_statements.append(val_conc)

        validated_args.append({
            "argument_id": int(arg.get("argument_id") or idx),
            "title": str(arg.get("title") or f"Argument {idx}"),
            "premises": val_prems,
            "conclusion": val_conc,
            "chained_from_arguments": [int(x) for x in (arg.get("chained_from_arguments") or [])],
            "is_final_conclusion": bool(arg.get("is_final_conclusion", idx == len(raw_args))),
        })

    registry_list = []
    for item in parsed.get("entity_registry") or []:
        if isinstance(item, dict) and item.get("symbol"):
            registry_list.append({
                "symbol": str(item.get("symbol")),
                "kind": str(item.get("kind") or "proposition"),
                "meaning": str(item.get("meaning") or ""),
            })

    return {
        "engine": f"llm({provider}:{model})+copi_ast_verified",
        "registry": registry_list,
        "layer2_statements": layer2_statements,
        "arguments": validated_args,
    }


# =============================================================================
# 6. Output Formatters (Output Box 1: Premises Text | Output Box 2: Symbolic AST)
# =============================================================================

def _format_premises_text_output(arguments: List[Dict[str, Any]]) -> str:
    """
    Formats Output Box 1: Clean simplified logical premises & conclusions in text.
    Matches the exact clean syllogistic style:
        All humans are mortals.
        Socrates is human.
        Therefore, Socrates is mortal.
    """
    if not arguments:
        return ""

    blocks: List[str] = []
    multi = len(arguments) > 1

    for arg in arguments:
        lines: List[str] = []
        if multi:
            header = f"--- {arg['title']}"
            if arg.get("chained_from_arguments"):
                refs = ", ".join(f"Argument {i}" for i in arg["chained_from_arguments"])
                header += f" (builds on {refs})"
            if arg.get("is_final_conclusion"):
                header += " [FINAL CONCLUSION]"
            header += " ---"
            lines.append(header)

        for p in arg.get("premises", []):
            txt = p.get("simplified_text", "").strip()
            if txt:
                lines.append(txt)

        conc = arg.get("conclusion")
        if conc and conc.get("simplified_text"):
            c_txt = conc["simplified_text"].strip()
            # Avoid double "Therefore," if already present
            if re.match(r"^therefore\b", c_txt, re.IGNORECASE):
                lines.append(c_txt)
            else:
                lines.append(f"Therefore, {_lowercase_clause_start(c_txt)}")

        blocks.append("\n".join(lines))

    return "\n\n".join(blocks)


def _format_symbolic_output(registry: List[Dict[str, str]], arguments: List[Dict[str, Any]]) -> Dict[str, str]:
    """
    Formats Output Box 2 in three synchronized algebraic views:
    - combined: Symbol Legend + Copi Symbolic Form + AST Node Form
    - copi_only: Pure Copi symbolic form (~, •, ∨, ⊃, ≡, (x), (∃x), ∴)
    - ast_only: Pure S-Expression AST Node form ((NOT p), (AND p q), ...)
    - ascii_only: Normalized ASCII Token form (NOT, AND, OR, IMP, IFF, FORALL, EXISTS)
    """
    legend_lines = ["=== ENTITY & SYMBOL LEGEND (Document-Wide Consistent) ==="]
    if registry:
        for entry in registry:
            legend_lines.append(f"  {entry['symbol']:<8} [{entry['kind']:<11}] : {entry['meaning']}")
    else:
        legend_lines.append("  (No symbols extracted)")

    combined_lines = list(legend_lines)
    copi_lines = list(legend_lines)
    ast_lines = list(legend_lines)
    ascii_lines = list(legend_lines)

    for arg in arguments:
        tag = f"\n=== {arg['title']}"
        if arg.get("is_final_conclusion"):
            tag += " [FINAL]"
        tag += " ==="
        combined_lines.append(tag)
        copi_lines.append(tag)
        ast_lines.append(tag)
        ascii_lines.append(tag)

        for idx, p in enumerate(arg.get("premises", []), start=1):
            chain_note = f"  [from Arg {p['chained_from_argument']}]" if p.get("chained_from_argument") else ""
            combined_lines.append(f"  P{idx}: {p['copi']}    |  AST: {p['ast']}{chain_note}")
            copi_lines.append(f"  {idx}. {p['copi']}{chain_note}")
            ast_lines.append(f"  (PREMISE {idx} {p['ast']})")
            ascii_lines.append(f"  P{idx}: {p['ascii']}")

        conc = arg.get("conclusion")
        if conc:
            combined_lines.append(f"  ∴  {conc['copi']}    |  AST: {conc['ast']}")
            copi_lines.append(f"  ∴  {conc['copi']}")
            ast_lines.append(f"  (CONCLUSION {conc['ast']})")
            ascii_lines.append(f"  THEREFORE: {conc['ascii']}")

    return {
        "combined": "\n".join(combined_lines),
        "copi": "\n".join(copi_lines),
        "ast": "\n".join(ast_lines),
        "ascii": "\n".join(ascii_lines),
    }


# =============================================================================
# 7. Public Pipeline Entry Point
# =============================================================================

def analyze_document(
    extraction: DocumentExtraction,
    extraction_mode: str = "auto",  # "auto" | "deterministic" | "llm"
    include_truth_table: bool = True,
    include_proof: bool = True,
    max_chunk_chars: int = 5500,
    doc_id: str = "doc_1",
    progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
    """
    Executes the full hierarchical multi-layer PremiseFactory analysis pipeline
    on a DocumentExtraction (with chunked Map-Reduce LLM extraction & AST validation
    in `auto`/`llm` mode, and concept-block hierarchy in `deterministic` mode).
    """
    mode = (extraction_mode or "auto").strip().lower()
    warnings = list(extraction.warnings)

    _emit_progress(
        progress_cb,
        "ingest_done",
        f"Ingested '{extraction.title}' ({len(extraction.blocks)} blocks, {extraction.char_count:,} chars via {extraction.extractor_used}).",
        level="info",
        progress=10,
    )

    academic_profile = analyze_academic_structure(extraction)

    parsed_result: Optional[Dict[str, Any]] = None
    if mode in ("auto", "llm"):
        try:
            parsed_result = run_llm_hierarchical_extraction(
                extraction=extraction,
                registry_cls=EntityRegistry,
                nl_parser_fn=_parse_nl_to_formula,
                max_chunk_chars=max_chunk_chars,
                doc_id=doc_id,
                progress_cb=progress_cb,
                cancel_check=cancel_check,
                academic_profile=academic_profile,
            )
            if parsed_result and parsed_result.get("warnings"):
                warnings.extend(parsed_result["warnings"])
        except RuntimeError as cancel_err:
            if "cancelled" in str(cancel_err).lower():
                raise
            warnings.append(f"LLM hierarchical extraction fell back to deterministic Copi extractor: {cancel_err}")
            _emit_progress(progress_cb, "fallback", f"LLM extraction error: {cancel_err} — switching to deterministic Copi engine.", level="warn", progress=40)
        except Exception as e:
            warnings.append(f"LLM hierarchical extraction fell back to deterministic Copi extractor: {e}")
            _emit_progress(progress_cb, "fallback", f"LLM extraction error: {e} — switching to deterministic Copi engine.", level="warn", progress=40)

    if parsed_result is None:
        if mode == "llm":
            warnings.append("Configured LLM is disabled or unavailable; used deterministic Copi rule-based extractor.")
            _emit_progress(progress_cb, "fallback", "LLM unavailable or returned no nodes; running deterministic Copi rule-based engine.", level="warn", progress=35)
        else:
            _emit_progress(progress_cb, "deterministic", f"Running deterministic Copi extraction on {len(extraction.blocks)} document block(s)...", level="info", progress=40)
        parsed_result = _run_deterministic_pipeline(extraction)

    registry = parsed_result["registry"]
    arguments = parsed_result["arguments"]

    # Layer 3: Evaluate Truth Table & Automated 19-Rule (+ CP/IP) Copi Proof for each argument
    enriched_arguments: List[Dict[str, Any]] = []
    for arg in arguments:
        clean_prems = [{k: v for k, v in p.items() if k != "formula"} for p in arg.get("premises", [])]
        clean_conc = (
            {k: v for k, v in arg["conclusion"].items() if k != "formula"}
            if arg.get("conclusion")
            else None
        )

        truth_table = None
        proof = None
        if clean_prems and clean_conc:
            prem_asts = [p["ast"] for p in clean_prems]
            conc_ast = clean_conc["ast"]
            lemma_labels = {
                p["ast"]: f"Lemma {p.get('source_node_label') or p['source_node_id']}"
                for p in clean_prems
                if p.get("source_node_id")
            }
            if include_truth_table:
                try:
                    truth_table = build_truth_table(prem_asts, conc_ast)
                except Exception as e:
                    truth_table = {"valid": False, "verdict": "ERROR", "explanation": str(e)}
            if include_proof:
                try:
                    proof = derive_copi_proof(
                        prem_asts,
                        conc_ast,
                        lemma_labels=lemma_labels or None,
                        allow_cp_ip=True,
                    )
                except Exception as e:
                    proof = {"proved": False, "steps": [], "message": str(e)}

        enriched_arguments.append({
            "argument_id": arg["argument_id"],
            "node_id": arg.get("node_id"),
            "title": arg["title"],
            "concept_title": arg.get("concept_title") or arg["title"],
            "concept_label": arg.get("concept_label") or arg["title"],
            "section": arg.get("section") or (clean_conc.get("section") if clean_conc else "Main") or "Main",
            "fragment_preview": arg.get("fragment_preview") or "",
            "fragment_initials": arg.get("fragment_initials") or "",
            "premises": clean_prems,
            "conclusion": clean_conc,
            "chained_from_arguments": arg.get("chained_from_arguments", []),
            "is_final_conclusion": arg.get("is_final_conclusion", False),
            "truth_table": truth_table,
            "proof": proof,
        })

    # Build & verify the Hierarchical Concept-Block DAG (Pass 4)
    if "raw_nodes" in parsed_result:
        raw_nodes = parsed_result["raw_nodes"]
        raw_edges = parsed_result["raw_edges"]
        exec_chain = parsed_result.get("executive_chain", "")
        explicit_final = parsed_result.get("explicit_final_id")
        chunking_meta = parsed_result.get("chunking", {})
        academic_profile_dict = parsed_result.get("academic_profile") or academic_profile.to_dict()
    else:
        det_h = build_deterministic_hierarchy(
            extraction=extraction,
            arguments=enriched_arguments,
            max_chunk_chars=max_chunk_chars,
            doc_id=doc_id,
            academic_profile=academic_profile,
        )
        raw_nodes = det_h["raw_nodes"]
        raw_edges = det_h["raw_edges"]
        exec_chain = det_h["executive_chain"]
        explicit_final = det_h["explicit_final_id"]
        chunking_meta = det_h["chunking"]
        academic_profile_dict = det_h.get("academic_profile") or academic_profile.to_dict()

        # Backfill readable concept titles, labels & fragment previews onto deterministic arguments
        node_by_conc_ast = {n["ast"]: n for n in raw_nodes}
        for ea in enriched_arguments:
            c_ast = ea["conclusion"]["ast"] if ea.get("conclusion") else None
            matched = node_by_conc_ast.get(c_ast) if c_ast else None
            if matched:
                ea["node_id"] = matched["node_id"]
                ea["concept_title"] = matched["title"]
                ea["concept_label"] = matched["label"]
                ea["section"] = matched.get("section") or ea.get("section") or "Main"
                ea["paper_role"] = matched.get("paper_role") or "other"
                ea["paper_role_label"] = matched.get("paper_role_label") or ""
                ea["fragment_preview"] = matched.get("fragment_preview") or ""
                ea["fragment_initials"] = matched.get("fragment_initials") or ""
                ea["title"] = matched["label"]

    hierarchy = verify_and_finalize_hierarchy(
        nodes=raw_nodes,
        edges=raw_edges,
        chunking_meta=chunking_meta,
        executive_chain=exec_chain,
        explicit_final_id=explicit_final,
        include_truth_table=include_truth_table,
        include_proof=include_proof,
        progress_cb=progress_cb,
        academic_profile_dict=academic_profile_dict,
    )

    # If multiple arguments chain together, also build an end-to-end Chained Document Validity audit
    chained_summary = None
    concluding_args = [a for a in enriched_arguments if a.get("conclusion")]
    if len(concluding_args) > 1:
        final_arg = next((a for a in reversed(concluding_args) if a.get("is_final_conclusion")), concluding_args[-1])
        derived_asts = {a["conclusion"]["ast"] for a in concluding_args[:-1] if a.get("conclusion")}
        base_premises = []
        seen_bp = set()
        for a in enriched_arguments:
            for p in a["premises"]:
                if p["ast"] not in derived_asts and p["ast"] not in seen_bp:
                    seen_bp.add(p["ast"])
                    base_premises.append(p)
        if base_premises and final_arg.get("conclusion"):
            try:
                chain_tt = build_truth_table(
                    [p["ast"] for p in base_premises],
                    final_arg["conclusion"]["ast"],
                )
                chain_proof = derive_copi_proof(
                    [p["ast"] for p in base_premises],
                    final_arg["conclusion"]["ast"],
                    allow_cp_ip=True,
                ) if include_proof else None
                chained_summary = {
                    "base_premise_count": len(base_premises),
                    "intermediate_conclusions": [
                        {
                            "argument_id": a["argument_id"],
                            "simplified_text": a["conclusion"]["simplified_text"],
                            "copi": a["conclusion"]["copi"],
                            "ast": a["conclusion"]["ast"],
                        }
                        for a in concluding_args
                        if a["argument_id"] != final_arg["argument_id"]
                    ],
                    "final_conclusion": final_arg["conclusion"],
                    "truth_table": chain_tt,
                    "proof": chain_proof,
                }
            except Exception:
                chained_summary = None

    premises_text = _format_premises_text_output(enriched_arguments)
    macro_premises_text = format_macro_premises_text(hierarchy)
    symbolic_views = _format_symbolic_output(registry, enriched_arguments)
    macro_sym_views = format_macro_symbolic_views(registry, hierarchy)
    symbolic_views.update(macro_sym_views)

    return {
        "status": "success",
        "engine": parsed_result["engine"],
        "warnings": warnings,
        "document": extraction.to_dict(),
        "entity_registry": registry,
        "premises_text": premises_text,
        "premises_views": {
            "full": premises_text,
            "macro": macro_premises_text,
        },
        "symbolic_output": symbolic_views,
        "arguments": enriched_arguments,
        "chained_summary": chained_summary,
        "hierarchy": hierarchy,
        "layers": {
            "layer1_block_count": len(extraction.blocks),
            "layer2_statement_count": len(parsed_result["layer2_statements"]),
            "layer2_statements": parsed_result["layer2_statements"],
            "layer3_argument_count": len(enriched_arguments),
            "layer3_symbol_count": len(registry),
            "hierarchy_node_count": len(hierarchy["nodes"]),
            "hierarchy_edge_count": len(hierarchy["edges"]),
            "chunk_count": hierarchy["chunking"].get("chunk_count", 1),
        },
    }
