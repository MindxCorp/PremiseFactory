# premise_factory/projection_engine.py
"""
Possible Conclusions & Alternate Views Projection Engine.

Given a mutable set of propositions (symbol registry) and premises (which the user
can add, remove, toggle, or negate in the Sandbox), this module projects:
1. Primary / Terminal Conclusions (multi-step derived consequences, formally proved)
2. Intermediate Sub-Conclusions (Depth-1 building-block inferences)
3. Alternate Logical Views (equivalent reframings: Contrapositives, De Morgan, Impl)
4. Hypothetical / Unlockable Conclusions (what new conclusions unlock if 1 premise or
   bridge assumption is added — with one-click 'Add Assumption' support)
5. Counterfactual / Sensitivity Projections (what alternate conclusions follow if an
   active premise is flipped/negated — Modus Tollens, Disjunctive Syllogism, etc.)
6. Optional LLM Alternate-Perspective Synthesis (strictly SAT-classified as ENTAILED,
   HYPOTHETICAL/REQUIRES_ASSUMPTION, or CONTRADICTS_PREMISES).
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from premise_factory.copi_engine import (
    BinOp,
    Exists,
    ForAll,
    Formula,
    Not,
    Pred,
    Prop,
    apply_inference_rules,
    apply_replacement_rules,
    audit_global_consistency_and_core,
    collect_atoms,
    derive_copi_proof,
    parse_formula,
)


# =============================================================================
# 1. Formula -> Natural Language Renderer (using the Sandbox Symbol Map)
# =============================================================================

def _lower_first(s: str) -> str:
    s = (s or "").strip()
    if not s:
        return s
    # Preserve proper nouns or acronyms (e.g. "SWElsp", "LSP", "Socrates")
    first_w = s.split()[0]
    if first_w.isupper() and len(first_w) >= 2:
        return s
    common_lower = {
        "the", "a", "an", "it", "if", "all", "no", "some", "this", "that", "there",
        "system", "cluster", "primary", "backup", "client", "coding", "symbol",
        "peak", "regional", "summer", "utility", "regulator", "interconnection",
        "exploration", "token", "encryption", "session", "audit",
    }
    if first_w.lower() in common_lower or len(first_w) > 1 and first_w[1:].islower():
        # Keep well-known proper-looking single-token capitalized subjects only if short & not in common list
        if first_w.lower() in common_lower:
            return s[0].lower() + s[1:]
    return s


def _strip_period(s: str) -> str:
    return (s or "").strip().rstrip(".!?").strip()


def render_formula_to_english(
    f: Formula,
    symbol_map: Dict[str, str],
    top_level: bool = True,
) -> str:
    """Translates a Copi Formula AST back into readable English using `symbol_map`."""
    if isinstance(f, Prop):
        raw = _strip_period(symbol_map.get(f.name) or f.name)
        return (raw[0].upper() + raw[1:] + ".") if top_level and raw else raw

    if isinstance(f, Pred):
        pred_desc = symbol_map.get(f"{f.predicate}(x)") or symbol_map.get(f.predicate) or f"is {f.predicate}"
        pred_clean = re.sub(r"^x\s+", "", _strip_period(pred_desc), flags=re.IGNORECASE)
        if f.args:
            arg_names = [symbol_map.get(a, a) for a in f.args]
            txt = f"{', '.join(arg_names)} {pred_clean}"
        else:
            txt = pred_clean
        return (txt[0].upper() + txt[1:] + ".") if top_level and txt else txt

    if isinstance(f, Not):
        inner = render_formula_to_english(f.operand, symbol_map, top_level=False)
        txt = f"it is not the case that {_lower_first(inner)}"
        return (txt[0].upper() + txt[1:] + ".") if top_level else txt

    if isinstance(f, BinOp):
        l_txt = render_formula_to_english(f.left, symbol_map, top_level=False)
        r_txt = render_formula_to_english(f.right, symbol_map, top_level=False)
        if f.op == "IMP":
            txt = f"if {_lower_first(l_txt)}, then {_lower_first(r_txt)}"
        elif f.op == "IFF":
            txt = f"{l_txt} if and only if {_lower_first(r_txt)}"
        elif f.op == "AND":
            txt = f"{l_txt}, and {_lower_first(r_txt)}"
        elif f.op == "OR":
            txt = f"either {_lower_first(l_txt)} or {_lower_first(r_txt)}"
        else:
            txt = f"{l_txt} {f.op} {r_txt}"
        return (txt[0].upper() + txt[1:] + ".") if top_level else txt

    if isinstance(f, ForAll):
        body = render_formula_to_english(f.body, symbol_map, top_level=False)
        txt = f"for all {f.var}, {body}"
        return (txt[0].upper() + txt[1:] + ".") if top_level else txt

    if isinstance(f, Exists):
        body = render_formula_to_english(f.body, symbol_map, top_level=False)
        txt = f"there exists {f.var} such that {body}"
        return (txt[0].upper() + txt[1:] + ".") if top_level else txt

    return f.to_copi()


# =============================================================================
# 2. Parse a User-Entered Sandbox Premise (English OR Copi/AST)
# =============================================================================

def parse_sandbox_premise(
    text: str,
    existing_propositions: Sequence[Dict[str, str]] = (),
) -> Dict[str, Any]:
    """
    Parses a user-typed premise (either natural English OR direct Copi/AST notation)
    while reusing symbols from `existing_propositions`.
    Returns `{simplified_text, copi, ast, ascii, propositions}`.
    """
    from premise_factory.pipeline import EntityRegistry, _parse_nl_to_formula, _strip_hedges_and_markers

    raw = (text or "").strip()
    if not raw:
        raise ValueError("Premise text cannot be empty.")

    # Seed an EntityRegistry with existing sandbox propositions so symbol binding stays consistent
    registry = EntityRegistry()
    symbol_map: Dict[str, str] = {}
    for entry in existing_propositions or []:
        if not isinstance(entry, dict):
            continue
        sym = str(entry.get("symbol") or "").strip()
        kind = str(entry.get("kind") or "proposition").strip().lower()
        meaning = str(entry.get("meaning") or sym).strip()
        if not sym:
            continue
        symbol_map[sym] = meaning
        if kind == "predicate":
            base = sym.split("(")[0].strip()
            registry._used_upper.add(base)
            sg = re.sub(r"^x\s+is\s+", "", meaning, flags=re.IGNORECASE).strip() or base.lower()
            registry.predicates[base] = {
                "symbol": base,
                "kind": "predicate",
                "notation": f"{base}(x)",
                "stem": sg.lower(),
                "singular": sg,
                "plural": sg + "s",
                "description": meaning,
            }
        elif kind == "constant":
            registry._used_lower.add(sym)
            registry.constants[sym] = {
                "symbol": sym,
                "kind": "constant",
                "notation": sym,
                "name": meaning,
                "canonical": meaning.lower(),
                "description": meaning,
            }
        else:
            registry._used_upper.add(sym)
            from premise_factory.pipeline import _content_signature
            canon, stems = _content_signature(meaning)
            registry.propositions[sym] = {
                "symbol": sym,
                "kind": "proposition",
                "notation": sym,
                "description": meaning,
                "canonical": canon,
                "stems": stems,
            }

    # Check if user entered direct symbolic Copi / AST formula
    formula: Optional[Formula] = None
    simplified = ""
    looks_symbolic = bool(
        re.match(r"^(?:~|¬|!|\(|[A-Z][0-9]?\b)", raw)
        and (
            re.search(r"(->|⊃|→|<->|≡|↔|∨|•|∧|\(IMP|\(AND|\(OR|\(NOT|\(IFF|\(FORALL|\(EXISTS)", raw)
            or re.match(r"^[~¬!]?[A-Z][0-9]?$", raw)
        )
    )
    if looks_symbolic:
        try:
            formula = parse_formula(raw)
            for atom in collect_atoms(formula):
                if isinstance(atom, Prop) and atom.name not in symbol_map:
                    symbol_map[atom.name] = f"Proposition {atom.name}"
                    registry._used_upper.add(atom.name)
                    registry.propositions[atom.name] = {
                        "symbol": atom.name,
                        "kind": "proposition",
                        "notation": atom.name,
                        "description": f"Proposition {atom.name}",
                        "canonical": atom.name.lower(),
                        "stems": {atom.name.lower()},
                    }
            simplified = render_formula_to_english(formula, symbol_map, top_level=True)
        except Exception:
            formula = None

    if formula is None:
        cleaned, _, _, _ = _strip_hedges_and_markers(raw)
        simplified, formula = _parse_nl_to_formula(cleaned or raw, registry)

    return {
        "simplified_text": simplified,
        "copi": formula.to_copi(),
        "ast": formula.to_ast(),
        "ascii": formula.to_ascii(),
        "propositions": registry.to_list(),
    }


# =============================================================================
# 3. Formal Multi-Conclusion, Sub-Conclusion, Alternate View & What-If Projector
# =============================================================================

def _formula_complexity(f: Formula) -> int:
    if isinstance(f, (Prop, Pred)):
        return 1
    if isinstance(f, Not):
        return 1 + _formula_complexity(f.operand)
    if isinstance(f, BinOp):
        return 1 + _formula_complexity(f.left) + _formula_complexity(f.right)
    if isinstance(f, (ForAll, Exists)):
        return 2 + _formula_complexity(f.body)
    return 1


def _has_double_negation(f: Formula) -> bool:
    if isinstance(f, Not):
        if isinstance(f.operand, Not):
            return True
        return _has_double_negation(f.operand)
    if isinstance(f, BinOp):
        return _has_double_negation(f.left) or _has_double_negation(f.right)
    if isinstance(f, (ForAll, Exists)):
        return _has_double_negation(f.body)
    return False


def _bounded_deductive_closure(
    prem_formulas: List[Formula],
    max_derived: int = 55,
) -> List[Dict[str, Any]]:
    """
    Runs bounded forward-chaining (saturating Part A Rules of Inference + UI first,
    then applying simplifying Part B rewrites like ~~p -> p, DeM, Equiv, Com) to
    enumerate meaningful derived consequences alongside derivation depth.
    """
    lines: List[Dict[str, Any]] = []
    seen: Dict[Formula, int] = {}

    for idx, pf in enumerate(prem_formulas, start=1):
        lines.append({
            "line": idx,
            "formula": pf,
            "rule": "Premise",
            "citations": [],
            "depth": 0,
        })
        seen.setdefault(pf, idx)

    for _round in range(5):
        added = False
        # Step A: Saturate Part A Inference Rules (MP, MT, HS, DS, CD, DD, Simp, UI)
        for _inf_pass in range(6):
            inf_added = False
            current_f = [e["formula"] for e in lines]
            inferences = apply_inference_rules(current_f, goal=None, include_conj=False, include_abs=False)
            for cand in inferences:
                f = cand["formula"]
                if f in seen or _formula_complexity(f) > 6 or _has_double_negation(f):
                    continue
                parent_depths = [lines[c - 1]["depth"] for c in cand["citations"] if 1 <= c <= len(lines)]
                d = (max(parent_depths) + 1) if parent_depths else 1
                ln = len(lines) + 1
                lines.append({
                    "line": ln,
                    "formula": f,
                    "rule": cand["rule"],
                    "citations": cand["citations"],
                    "depth": d,
                })
                seen[f] = ln
                added = True
                inf_added = True
                if len(lines) >= len(prem_formulas) + max_derived:
                    break
            if not inf_added or len(lines) >= len(prem_formulas) + max_derived:
                break

        if len(lines) >= len(prem_formulas) + max_derived:
            break

        # Step B: Simplifying Part B rewrites to unlock further inferences (NEVER expand p -> ~~p)
        snapshot = len(lines)
        for i in range(1, snapshot + 1):
            src_f = lines[i - 1]["formula"]
            if _formula_complexity(src_f) > 5:
                continue
            src_ast_len = len(src_f.to_ast())
            for code in ("DN", "DeM", "Equiv", "Com"):
                for rw in apply_replacement_rules(src_f, rule_code=code):
                    rw_f = parse_formula(rw["ast"])
                    if code == "DN" and len(rw["ast"]) >= src_ast_len:
                        continue
                    if rw_f in seen or _formula_complexity(rw_f) > 6 or _has_double_negation(rw_f):
                        continue
                    if code == "Com" and not (isinstance(src_f, BinOp) and src_f.op in ("OR", "AND")):
                        continue
                    ln = len(lines) + 1
                    lines.append({
                        "line": ln,
                        "formula": rw_f,
                        "rule": code,
                        "citations": [i],
                        "depth": lines[i - 1]["depth"] + 1,
                    })
                    seen[rw_f] = ln
                    added = True
                    if len(lines) >= len(prem_formulas) + max_derived:
                        break
                if len(lines) >= len(prem_formulas) + max_derived:
                    break
            if len(lines) >= len(prem_formulas) + max_derived:
                break

        if not added:
            break

    return lines[len(prem_formulas) :]


def _compute_alternate_views(
    key_formulas: List[Tuple[str, Formula]],
    symbol_map: Dict[str, str],
    existing_asts: Set[str],
    limit: int = 8,
) -> List[Dict[str, Any]]:
    """
    Generates logically equivalent alternate views (Contrapositives via Trans,
    De Morgan negations via DeM, Disjunctive reframings via Impl, Biconditional
    expansions via Equiv) for key rules & derived conclusions.
    """
    views: List[Dict[str, Any]] = []
    seen_ast: Set[str] = set()

    rule_descriptions = {
        "Trans": "Contrapositive View (Transposition)",
        "DeM": "De Morgan Equivalent View",
        "Impl": "Disjunctive / Either-Or Reframing (Material Implication)",
        "Equiv": "Bidirectional Decomposition (Material Equivalence)",
        "Exp": "Nested Conditional View (Exportation)",
    }

    for src_label, f in key_formulas:
        for code in ("Trans", "DeM", "Impl", "Equiv", "Exp"):
            try:
                rewrites = apply_replacement_rules(f, rule_code=code)
            except Exception:
                continue
            for rw in rewrites[:1]:
                rw_ast = rw["ast"]
                if rw_ast in seen_ast or rw_ast in existing_asts:
                    continue
                rw_f = parse_formula(rw_ast)
                if _formula_complexity(rw_f) > 7:
                    continue
                seen_ast.add(rw_ast)
                views.append({
                    "id": f"ALT{len(views) + 1}",
                    "kind": "alternate_view",
                    "rule": code,
                    "view_label": rule_descriptions.get(code, f"Equivalent ({code})"),
                    "source_label": src_label,
                    "source_copi": f.to_copi(),
                    "english": render_formula_to_english(rw_f, symbol_map, top_level=True),
                    "copi": rw_f.to_copi(),
                    "ast": rw_ast,
                    "ascii": rw_f.to_ascii(),
                    "status": "EQUIVALENT",
                })
                if len(views) >= limit:
                    return views
    return views


def _compute_hypothetical_projections(
    prem_formulas: List[Formula],
    derived_asts: Set[str],
    symbol_map: Dict[str, str],
    limit: int = 6,
) -> List[Dict[str, Any]]:
    """
    Discovers 'Unlockable / Hypothetical Conclusions':
    - Conditional antecedents `A` in `(IMP A B)` not yet asserted -> what downstream
      chain unlocks if you add `A`?
    - Conditional consequents `B` in `(IMP A B)` -> what happens if `~B` holds (MT)?
    - Disjuncts in `(OR A B)` -> what unlocks if `~A` holds (DS)?
    """
    prem_set = set(prem_formulas)
    existing_all = {f.to_ast() for f in prem_formulas} | derived_asts
    candidate_assumptions: List[Tuple[Formula, str]] = []
    seen_cand: Set[Formula] = set()

    def _add_cand(f: Formula, reason: str):
        if f in prem_set or f in seen_cand or f.to_ast() in existing_all:
            return
        if _formula_complexity(f) > 3:
            return
        seen_cand.add(f)
        candidate_assumptions.append((f, reason))

    for pf in prem_formulas:
        if isinstance(pf, BinOp) and pf.op == "IMP":
            _add_cand(pf.left, f"Satisfies antecedent of {pf.to_copi()}")
            neg_r = pf.right.operand if isinstance(pf.right, Not) else Not(pf.right)
            _add_cand(neg_r, f"Triggers Modus Tollens on {pf.to_copi()}")
        elif isinstance(pf, BinOp) and pf.op == "OR":
            neg_l = pf.left.operand if isinstance(pf.left, Not) else Not(pf.left)
            _add_cand(neg_l, f"Eliminates left branch of {pf.to_copi()}")
            neg_r = pf.right.operand if isinstance(pf.right, Not) else Not(pf.right)
            _add_cand(neg_r, f"Eliminates right branch of {pf.to_copi()}")

    hypotheticals: List[Dict[str, Any]] = []
    for assume_f, reason in candidate_assumptions:
        # Ensure adding `assume_f` stays globally consistent with active premises!
        labeled = [(f"P{i+1}", f.to_ast()) for i, f in enumerate(prem_formulas)] + [("H", assume_f.to_ast())]
        audit = audit_global_consistency_and_core(labeled)
        if not audit.get("consistent"):
            continue

        new_closure = _bounded_deductive_closure(prem_formulas + [assume_f], max_derived=20)
        unlocked = [
            e for e in new_closure
            if e["formula"].to_ast() not in existing_all
            and e["formula"] != assume_f
            and e["rule"] not in ("Com", "DN")
        ]
        if not unlocked:
            continue

        # Sort unlocked by deepest & most concrete (atomic/negated atomic first)
        unlocked.sort(key=lambda e: (-e["depth"], _formula_complexity(e["formula"])))
        top_unlocked = unlocked[:3]
        hypotheticals.append({
            "id": f"HYP{len(hypotheticals) + 1}",
            "assumption_copi": assume_f.to_copi(),
            "assumption_ast": assume_f.to_ast(),
            "assumption_english": render_formula_to_english(assume_f, symbol_map, top_level=True),
            "trigger_reason": reason,
            "unlocked_conclusions": [
                {
                    "copi": u["formula"].to_copi(),
                    "ast": u["formula"].to_ast(),
                    "english": render_formula_to_english(u["formula"], symbol_map, top_level=True),
                    "rule": u["rule"],
                    "depth": u["depth"],
                }
                for u in top_unlocked
            ],
        })
        if len(hypotheticals) >= limit:
            break

    return hypotheticals


def _compute_counterfactuals(
    active_premises: List[Dict[str, Any]],
    prem_formulas: List[Formula],
    base_derived_asts: Set[str],
    symbol_map: Dict[str, str],
    limit: int = 5,
) -> List[Dict[str, Any]]:
    """
    Tests counterfactual what-if scenarios: flips (negates) each simple base premise
    one at a time to show which conclusions vanish and what alternate conclusions emerge.
    """
    results: List[Dict[str, Any]] = []
    for idx, p_obj in enumerate(active_premises):
        pf = prem_formulas[idx]
        if _formula_complexity(pf) > 2:
            continue
        flipped = pf.operand if isinstance(pf, Not) else Not(pf)
        alt_prems = [flipped if i == idx else f for i, f in enumerate(prem_formulas)]
        labeled = [(f"P{i+1}", f.to_ast()) for i, f in enumerate(alt_prems)]
        alt_audit = audit_global_consistency_and_core(labeled)
        if not alt_audit.get("consistent"):
            continue

        alt_closure = _bounded_deductive_closure(alt_prems, max_derived=20)
        alt_asts = {e["formula"].to_ast() for e in alt_closure}
        new_emergent = [
            e for e in alt_closure
            if e["formula"].to_ast() not in base_derived_asts
            and e["formula"] != flipped
            and e["rule"] not in ("Com", "DN")
        ]
        lost_asts = [a for a in base_derived_asts if a not in alt_asts and a != pf.to_ast()]
        if not new_emergent and not lost_asts:
            continue

        new_emergent.sort(key=lambda e: (-e["depth"], _formula_complexity(e["formula"])))
        results.append({
            "id": f"CF{len(results) + 1}",
            "premise_id": p_obj.get("id") or f"P{idx + 1}",
            "original_copi": pf.to_copi(),
            "original_english": p_obj.get("simplified_text") or render_formula_to_english(pf, symbol_map, top_level=True),
            "flipped_copi": flipped.to_copi(),
            "flipped_ast": flipped.to_ast(),
            "flipped_english": render_formula_to_english(flipped, symbol_map, top_level=True),
            "lost_count": len(lost_asts),
            "emergent_conclusions": [
                {
                    "copi": u["formula"].to_copi(),
                    "ast": u["formula"].to_ast(),
                    "english": render_formula_to_english(u["formula"], symbol_map, top_level=True),
                    "rule": u["rule"],
                }
                for u in new_emergent[:3]
            ],
        })
        if len(results) >= limit:
            break
    return results


# =============================================================================
# 4. Optional LLM Alternate-Perspective Synthesis (SAT-Classified!)
# =============================================================================

_LLM_PROJECTION_SYSTEM_PROMPT = """You are the PremiseFactory Alternate-Perspective Conclusion Projector (Copi's Symbolic Logic).
Given a set of propositions (symbol legend), active logical premises, and already-derived formal conclusions,
project 3 to 5 insightful, distinct POSSIBLE CONCLUSIONS or ALTERNATE INTERPRETATIONS from the requested perspective.

For each projected conclusion:
- Provide a crisp `title` (3-7 words),
- Provide `english` (clear logical conclusion sentence),
- Provide `ast` in STRICT Copi S-expression format using ONLY existing symbols (or clearly defined new symbols if a hypothetical bridge is needed),
- Provide `rationale` explaining how this perspective views the premises,
- If the conclusion requires an unstated assumption/bridge premise to become deductively valid, provide `required_bridge_ast` and `required_bridge_english` (else null).

Return STRICTLY valid JSON:
{
  "projections": [
    {
      "title": "Short conclusion title",
      "english": "Clear logical conclusion sentence.",
      "ast": "Q",
      "perspective_tag": "strategic|skeptical|contrarian|synthesis",
      "rationale": "1-2 sentence explanation.",
      "required_bridge_ast": null,
      "required_bridge_english": null
    }
  ]
}"""


def _try_llm_perspective_projections(
    symbol_map: Dict[str, str],
    active_premises: List[Dict[str, Any]],
    prem_formulas: List[Formula],
    derived_summary: List[str],
    perspective: str,
    custom_angle: str = "",
) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    from premise_factory.hierarchy import _extract_json_object, _normalize_llm_ast_string
    from premise_factory.llm_client import has_active_llm, request_chat_completion

    ready, reason = has_active_llm()
    if not ready:
        return [], reason

    sym_lines = [f"  {k}: {v}" for k, v in symbol_map.items()]
    prem_lines = [
        f"  P{i+1}: {p['simplified_text']}  | AST: {p['ast']}"
        for i, p in enumerate(active_premises)
    ]
    angle_desc = {
        "deductive": "Strict deductive synthesis — highlight overlooked multi-step consequences and combined implications.",
        "skeptical": "Skeptical / Adversarial auditor — highlight failure modes, Modus Tollens inversions, hidden risks, and fragile assumptions.",
        "strategic": "Strategic / Decision-maker — project practical downstream consequences, conditional action policies, and high-leverage assumptions.",
        "contrarian": "Contrarian / Alternate framing — challenge implicit assumptions and propose plausible alternative conclusions under different interpretations.",
    }.get(perspective, perspective)
    if custom_angle:
        angle_desc += f" Custom focus: {custom_angle}"

    user_prompt = (
        f"Requested Perspective: {angle_desc}\n\n"
        f"=== SYMBOL LEGEND ===\n" + "\n".join(sym_lines) + "\n\n"
        f"=== ACTIVE PREMISES ===\n" + "\n".join(prem_lines) + "\n\n"
        f"=== FORMALLY DERIVED SO FAR ===\n" + ("\n".join(f"  - {d}" for d in derived_summary[:12]) or "  (none yet)")
        + "\n\nReturn STRICT JSON with 3-5 projected conclusions from this perspective."
    )

    reply, meta = request_chat_completion(
        system_prompt=_LLM_PROJECTION_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        json_mode=True,
    )
    parsed = _extract_json_object(reply or "")
    if not parsed or not isinstance(parsed.get("projections"), list):
        return [], meta.get("error") or "LLM returned no structured projections"

    labeled_prems = [(f"P{i+1}", f.to_ast()) for i, f in enumerate(prem_formulas)]
    out: List[Dict[str, Any]] = []

    for idx, item in enumerate(parsed["projections"][:6], start=1):
        if not isinstance(item, dict):
            continue
        english = str(item.get("english") or item.get("conclusion") or "").strip()
        if not english:
            continue
        raw_ast = _normalize_llm_ast_string(str(item.get("ast") or ""))
        parsed_f = None
        if raw_ast:
            try:
                parsed_f = parse_formula(raw_ast)
            except Exception:
                parsed_f = None

        # Strictly SAT-classify the LLM projection against active premises!
        sat_status = "UNFORMALIZED"
        proof = None
        bridge_ast = _normalize_llm_ast_string(str(item.get("required_bridge_ast") or ""))
        bridge_eng = str(item.get("required_bridge_english") or "").strip() or None
        bridge_copi = None

        if bridge_ast:
            try:
                bf = parse_formula(bridge_ast)
                bridge_ast = bf.to_ast()
                bridge_copi = bf.to_copi()
            except Exception:
                bridge_ast = ""

        if parsed_f is not None:
            audit_c = audit_global_consistency_and_core(labeled_prems, parsed_f)
            if audit_c.get("verdict") == "VALID":
                sat_status = "STRICTLY_ENTAILED"
                try:
                    proof = derive_copi_proof(prem_formulas, parsed_f, allow_cp_ip=True)
                except Exception:
                    proof = None
            else:
                # Check if it contradicts active premises (KB |= ~C)
                audit_neg = audit_global_consistency_and_core(labeled_prems, Not(parsed_f))
                if audit_neg.get("verdict") == "VALID":
                    sat_status = "CONFLICTS_WITH_PREMISES"
                elif bridge_ast:
                    # Check if KB + bridge |= C
                    audit_b = audit_global_consistency_and_core(
                        labeled_prems + [("BRIDGE", bridge_ast)], parsed_f
                    )
                    sat_status = "ENTAILED_WITH_BRIDGE" if audit_b.get("verdict") == "VALID" else "PLAUSIBLE_HYPOTHESIS"
                else:
                    sat_status = "PLAUSIBLE_HYPOTHESIS"

        out.append({
            "id": f"LLM{idx}",
            "title": str(item.get("title") or english[:52]).strip(),
            "english": english,
            "perspective_tag": str(item.get("perspective_tag") or perspective).strip().lower(),
            "rationale": str(item.get("rationale") or "").strip(),
            "copi": parsed_f.to_copi() if parsed_f else "",
            "ast": parsed_f.to_ast() if parsed_f else "",
            "sat_status": sat_status,
            "proof": proof,
            "required_bridge_ast": bridge_ast or None,
            "required_bridge_copi": bridge_copi,
            "required_bridge_english": bridge_eng,
        })

    return out, None


# =============================================================================
# 5. Public Entry Point: `project_conclusions`
# =============================================================================

def project_conclusions(
    propositions: Sequence[Dict[str, str]],
    premises: Sequence[Dict[str, Any]],
    perspective: str = "deductive",  # deductive | skeptical | strategic | contrarian
    custom_angle: str = "",
    use_llm: bool = False,
) -> Dict[str, Any]:
    """
    Projects multiple conclusions, sub-conclusions, alternate logical views,
    hypothetical unlockable conclusions, and counterfactuals from active premises.
    """
    symbol_map: Dict[str, str] = {}
    for entry in propositions or []:
        if isinstance(entry, dict) and entry.get("symbol"):
            symbol_map[str(entry["symbol"]).strip()] = str(entry.get("meaning") or entry["symbol"]).strip()

    active_premises: List[Dict[str, Any]] = []
    prem_formulas: List[Formula] = []
    parse_errors: List[str] = []

    for idx, p in enumerate(premises or [], start=1):
        if not isinstance(p, dict):
            continue
        if p.get("included", True) is False:
            continue
        raw_ast = str(p.get("ast") or p.get("copi") or "").strip()
        if not raw_ast and p.get("simplified_text"):
            try:
                parsed_p = parse_sandbox_premise(str(p["simplified_text"]), propositions)
                raw_ast = parsed_p["ast"]
            except Exception as exc:
                parse_errors.append(f"Premise #{idx}: {exc}")
                continue
        if not raw_ast:
            continue
        try:
            f = parse_formula(raw_ast)
        except Exception as exc:
            parse_errors.append(f"Premise #{idx} ('{raw_ast}'): {exc}")
            continue
        prem_formulas.append(f)
        active_premises.append({
            "id": str(p.get("id") or f"P{idx}"),
            "simplified_text": str(p.get("simplified_text") or render_formula_to_english(f, symbol_map, top_level=True)),
            "copi": f.to_copi(),
            "ast": f.to_ast(),
            "ascii": f.to_ascii(),
            "source_node_id": p.get("source_node_id"),
        })

    if not prem_formulas:
        return {
            "status": "success",
            "perspective": perspective,
            "active_premise_count": 0,
            "parse_errors": parse_errors,
            "audit": {
                "checked": False,
                "consistent": True,
                "verdict": "NO_PREMISES",
                "explanation": "Add or check at least one premise to project possible conclusions.",
            },
            "primary_conclusions": [],
            "sub_conclusions": [],
            "alternate_views": [],
            "hypothetical_conclusions": [],
            "counterfactuals": [],
            "llm_perspectives": [],
            "llm_note": None,
        }

    # 1. Global Consistency Audit across active sandbox premises
    labeled_prems = [(p["id"], p["ast"]) for p in active_premises]
    audit = audit_global_consistency_and_core(labeled_prems)

    # 2. Bounded Formal Deductive Closure -> Sub-Conclusions & Primary Projected Conclusions
    derived_entries = _bounded_deductive_closure(prem_formulas, max_derived=45)

    # Filter out trivial/redundant Com/DN-only rewrites from the main conclusions list
    meaningful = [
        e for e in derived_entries
        if e["rule"] not in ("Com", "DN")
    ]
    # Deduplicate by AST
    seen_out: Set[str] = set()
    sub_conclusions: List[Dict[str, Any]] = []
    primary_conclusions: List[Dict[str, Any]] = []

    max_depth = max((e["depth"] for e in meaningful), default=0)

    # Sort by most informative: concrete atomic/negated conclusions first, then deepest derivations
    def _is_concrete(f: Formula) -> bool:
        return isinstance(f, (Prop, Pred)) or (isinstance(f, Not) and isinstance(f.operand, (Prop, Pred)))

    meaningful_sorted = sorted(
        meaningful,
        key=lambda e: (0 if _is_concrete(e["formula"]) else 1, -e["depth"], _formula_complexity(e["formula"]), e["line"]),
    )

    for e in meaningful_sorted:
        f = e["formula"]
        ast_s = f.to_ast()
        if ast_s in seen_out:
            continue
        seen_out.add(ast_s)

        proof = None
        try:
            proof = derive_copi_proof(prem_formulas, f, allow_cp_ip=True)
        except Exception:
            proof = None

        is_concrete = isinstance(f, (Prop, Pred)) or (isinstance(f, Not) and isinstance(f.operand, (Prop, Pred)))
        is_primary = (e["depth"] >= 2) or (max_depth <= 1 and is_concrete) or (e["rule"] in ("HS", "CD", "DD"))

        item = {
            "id": f"C{len(primary_conclusions) + len(sub_conclusions) + 1}",
            "kind": "primary_conclusion" if is_primary else "sub_conclusion",
            "depth": e["depth"],
            "rule": e["rule"],
            "english": render_formula_to_english(f, symbol_map, top_level=True),
            "copi": f.to_copi(),
            "ast": ast_s,
            "ascii": f.to_ascii(),
            "status": "STRICTLY_ENTAILED",
            "proof": proof,
        }
        if is_primary and len(primary_conclusions) < 12:
            primary_conclusions.append(item)
        elif len(sub_conclusions) < 12:
            item["kind"] = "sub_conclusion"
            sub_conclusions.append(item)

    # 3. Alternate Logical Views (Contrapositives, De Morgan, Disjunctive Reframings)
    key_for_alt: List[Tuple[str, Formula]] = []
    for c in primary_conclusions[:4]:
        key_for_alt.append((c["id"], parse_formula(c["ast"])))
    for p, f in zip(active_premises, prem_formulas):
        if isinstance(f, (BinOp, Not)):
            key_for_alt.append((p["id"], f))
    existing_asts = {f.to_ast() for f in prem_formulas} | seen_out
    alternate_views = _compute_alternate_views(key_for_alt, symbol_map, existing_asts, limit=8)

    # 4. Hypothetical / Unlockable Conclusions (1-step bridge / assumption exploration)
    hypotheticals = (
        _compute_hypothetical_projections(prem_formulas, seen_out, symbol_map, limit=6)
        if audit.get("consistent", True)
        else []
    )

    # 5. Counterfactual Sensitivity Projections (flipping base premises)
    counterfactuals = _compute_counterfactuals(
        active_premises, prem_formulas, seen_out, symbol_map, limit=5
    )

    # 6. Optional LLM Alternate-Perspective Synthesis (strictly SAT-classified)
    llm_perspectives: List[Dict[str, Any]] = []
    llm_note: Optional[str] = None
    if use_llm:
        derived_summary = [f"{c['english']} ({c['copi']})" for c in (primary_conclusions + sub_conclusions)]
        llm_perspectives, llm_note = _try_llm_perspective_projections(
            symbol_map=symbol_map,
            active_premises=active_premises,
            prem_formulas=prem_formulas,
            derived_summary=derived_summary,
            perspective=perspective,
            custom_angle=custom_angle,
        )

    return {
        "status": "success",
        "perspective": perspective,
        "custom_angle": custom_angle,
        "active_premise_count": len(active_premises),
        "parse_errors": parse_errors,
        "audit": audit,
        "primary_conclusions": primary_conclusions,
        "sub_conclusions": sub_conclusions,
        "alternate_views": alternate_views,
        "hypothetical_conclusions": hypotheticals,
        "counterfactuals": counterfactuals,
        "llm_perspectives": llm_perspectives,
        "llm_note": llm_note,
        "counts": {
            "primary": len(primary_conclusions),
            "sub": len(sub_conclusions),
            "alternate": len(alternate_views),
            "hypothetical": len(hypotheticals),
            "counterfactual": len(counterfactuals),
            "llm": len(llm_perspectives),
        },
    }
