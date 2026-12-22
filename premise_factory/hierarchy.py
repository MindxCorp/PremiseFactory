# premise_factory/hierarchy.py
"""
Hierarchical Argument Graph, Concept-Block Logic Nodes, and Chunked Map-Reduce
LLM Extraction Engine for Large Documents.

Architecture:
- Pass 1 (Structural & Semantic Chunking):
    Segments arbitrarily large DocumentExtractions into heading-aware, overlap-preserving
    chunks without truncating long PDFs, papers, or briefs.
- Pass 2 (Map Phase — Local Concept-Block Extraction + Rolling Symbol Ledger):
    Extracts meaningful paragraph / concept-block LogicNodes per chunk while passing
    a compact rolling EntityRegistry + prior sub-conclusion digest across chunks.
    Every emitted AST is strictly parsed and validated (with resilient single-claim
    repair/fallback so one malformed formula never discards an entire document).
- Pass 3 (Reduce Phase — Global Consolidation & Inter-Section Chain Assembly):
    Unifies synonymous symbols across chunks, links distant sub-conclusions into a
    hierarchical DAG (serial / linked / convergent / rebuts / contradicts / implicit_bridge),
    identifies enthymemes, and traces the critical reasoning spine to the Final Conclusion.
- Pass 4 (Compositional Verification & Global SAT Audit):
    Runs local Copi truth tables + Lemma-citing proofs (19 Rules + UI + CP + IP) at each
    LogicNode, builds a Macro Chain proof, and runs a document-wide SymPy SAT audit to
    detect cross-section contradictions and minimal supporting premise cores.
"""

from __future__ import annotations

import json
import re
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from premise_factory.copi_engine import (
    BinOp,
    Exists,
    ForAll,
    Formula,
    Not,
    Pred,
    Prop,
    audit_global_consistency_and_core,
    build_truth_table,
    collect_atoms,
    derive_copi_proof,
    parse_formula,
)
from premise_factory.academic_profile import (
    PAPER_ROLE_LABELS,
    PAPER_ROLE_ORDER,
    AcademicProfile,
    analyze_academic_structure,
    filter_extraction_for_academic_chunks,
    get_chapter_extraction_guidance,
)
from premise_factory.text_extractor import DocumentExtraction, TextBlock

VALID_NODE_ROLES = {
    "foundation_premise",
    "evidence",
    "concept_block",
    "sub_conclusion",
    "implicit_bridge",
    "counter_premise",
    "rebuttal",
    "final_conclusion",
}

VALID_EDGE_RELATIONS = {
    "linked",
    "convergent",
    "serial",
    "rebuts",
    "contradicts",
    "implicit_bridge",
}


# =============================================================================
# 1. Pass 1: Structural & Heading-Aware Document Chunking
# =============================================================================

@dataclass
class DocumentChunk:
    chunk_index: int
    section_path: List[str]
    blocks: List[TextBlock] = field(default_factory=list)
    overlap_block_indices: Set[int] = field(default_factory=set)
    char_count: int = 0
    paper_role: str = "other"


def chunk_document_blocks(
    extraction: DocumentExtraction,
    max_chunk_chars: int = 5500,
    overlap_blocks: int = 1,
    academic_profile: Optional[AcademicProfile] = None,
) -> List[DocumentChunk]:
    """
    Splits a DocumentExtraction into structurally coherent chunks that respect
    heading boundaries, academic paper chapter transitions (IMRaD), and paragraph
    integrity while carrying `overlap_blocks` of trailing context within a chapter.
    """
    max_chunk_chars = max(1200, int(max_chunk_chars or 5500))
    overlap_blocks = max(0, min(3, int(overlap_blocks)))

    effective_ext = (
        filter_extraction_for_academic_chunks(extraction, academic_profile)
        if academic_profile and academic_profile.is_academic
        else extraction
    )
    blocks = effective_ext.blocks or []
    if not blocks:
        return []

    block_roles = academic_profile.block_roles if (academic_profile and academic_profile.is_academic) else {}

    chunks: List[DocumentChunk] = []
    current_blocks: List[TextBlock] = []
    current_chars = 0
    current_path: List[str] = [extraction.title or "Document"]
    chunk_path: List[str] = list(current_path)
    overlap_ids: Set[int] = set()
    current_role = block_roles.get(blocks[0].index, "other") if blocks else "other"

    def _flush(carry_overlap: bool = True, next_role: Optional[str] = None):
        nonlocal current_blocks, current_chars, overlap_ids, chunk_path, current_role
        if not current_blocks:
            if next_role is not None:
                current_role = next_role
            return
        chunks.append(
            DocumentChunk(
                chunk_index=len(chunks) + 1,
                section_path=list(chunk_path),
                blocks=list(current_blocks),
                overlap_block_indices=set(overlap_ids),
                char_count=current_chars,
                paper_role=current_role,
            )
        )
        if carry_overlap and overlap_blocks > 0:
            non_heading = [b for b in current_blocks if b.kind != "heading"]
            tail = non_heading[-overlap_blocks:] if non_heading else []
            current_blocks = list(tail)
            overlap_ids = {b.index for b in tail}
            current_chars = sum(len(b.text) for b in current_blocks)
        else:
            current_blocks = []
            overlap_ids = set()
            current_chars = 0
        chunk_path = list(current_path)
        if next_role is not None:
            current_role = next_role

    for block in blocks:
        b_len = len(block.text) + 40
        b_role = block_roles.get(block.index, "other")

        # On multi-chapter academic papers (substantial length or >= 10 blocks), split cleanly
        # across major chapter-role transitions (Abstract -> Intro -> Related Work -> Method -> Experiments -> Conclusion)
        split_by_chapter = (
            academic_profile
            and academic_profile.is_academic
            and (effective_ext.char_count > max_chunk_chars or len(blocks) >= 10)
        )
        if (
            split_by_chapter
            and current_blocks
            and b_role != current_role
            and b_role != "other"
            and current_role != "other"
        ):
            has_non_ov = any(b.index not in overlap_ids for b in current_blocks)
            if has_non_ov:
                _flush(carry_overlap=False, next_role=b_role)
            else:
                current_role = b_role

        if block.kind == "heading":
            sec = block.text.strip()
            if sec:
                current_path = [current_path[0], sec]
            if current_blocks and current_chars >= int(max_chunk_chars * 0.55):
                _flush(carry_overlap=True, next_role=b_role if b_role != "other" else current_role)
            chunk_path = list(current_path)
            if b_role != "other":
                current_role = b_role
            current_blocks.append(block)
            current_chars += b_len
            continue

        non_overlap_count = sum(
            1 for b in current_blocks if b.index not in overlap_ids and b.kind != "heading"
        )
        if non_overlap_count > 0 and (current_chars + b_len) > max_chunk_chars:
            _flush(carry_overlap=True, next_role=b_role if b_role != "other" else current_role)

        if current_role == "other" and b_role != "other":
            current_role = b_role
        current_blocks.append(block)
        current_chars += b_len

    has_fresh = any(b.index not in overlap_ids for b in current_blocks)
    if current_blocks and (has_fresh or not chunks):
        _flush(carry_overlap=False)

    return chunks


# =============================================================================
# 2. Resilient AST Normalization, Repair & Symbol Substitution Helpers
# =============================================================================

_OP_ALIAS_PATTERNS = [
    (r"\(\s*IMPLIES\b", "(IMP"),
    (r"\(\s*IMPLICATION\b", "(IMP"),
    (r"\(\s*COND\b", "(IMP"),
    (r"\(\s*BICOND(?:ITIONAL)?\b", "(IFF"),
    (r"\(\s*EQUIV\b", "(IFF"),
    (r"\(\s*NEG(?:ATION)?\b", "(NOT"),
    (r"\(\s*CONJ(?:UNCTION)?\b", "(AND"),
    (r"\(\s*DISJ(?:UNCTION)?\b", "(OR"),
    (r"\(\s*FOR_ALL\b", "(FORALL"),
    (r"\(\s*ALL\b", "(FORALL"),
    (r"\(\s*THERE_EXISTS\b", "(EXISTS"),
    (r"\(\s*SOME\b", "(EXISTS"),
]


def _normalize_llm_ast_string(raw_ast: str) -> str:
    s = (raw_ast or "").strip()
    if not s:
        return ""
    # Strip accidental backticks or quotes
    s = s.strip("`\"' ")
    for pat, repl in _OP_ALIAS_PATTERNS:
        s = re.sub(pat, repl, s, flags=re.IGNORECASE)
    # Balance slight trailing parenthesis mismatch
    opens = s.count("(")
    closes = s.count(")")
    if opens > closes and (opens - closes) <= 2:
        s = s + (")" * (opens - closes))
    elif closes > opens and (closes - opens) <= 2 and s.endswith(")" * (closes - opens)):
        s = s[: -(closes - opens)]
    return s


def validate_or_repair_ast(
    raw_ast: str,
    fallback_text: str,
    registry: Any,
    nl_parser_fn: Callable[[str, Any], Tuple[str, Formula]],
) -> Tuple[Formula, bool]:
    """
    Parses an LLM-emitted AST string with operator-alias normalization.
    If parsing fails, repairs cleanly using the deterministic NL->Copi parser
    for that single statement (returning `repaired=True`).
    """
    normalized = _normalize_llm_ast_string(raw_ast)
    if normalized:
        try:
            f = parse_formula(normalized)
            return f, False
        except Exception:
            pass
    _, f = nl_parser_fn(fallback_text or "Claim.", registry)
    return f, True


def rename_formula_symbols(f: Formula, mapping: Dict[str, str]) -> Formula:
    """Rewrites propositional/predicate symbols in a Formula AST according to `mapping`."""
    if not mapping:
        return f
    if isinstance(f, Prop):
        return Prop(mapping.get(f.name, f.name))
    if isinstance(f, Pred):
        return Pred(mapping.get(f.predicate, f.predicate), tuple(mapping.get(a, a) for a in f.args))
    if isinstance(f, Not):
        return Not(rename_formula_symbols(f.operand, mapping))
    if isinstance(f, BinOp):
        return BinOp(f.op, rename_formula_symbols(f.left, mapping), rename_formula_symbols(f.right, mapping))
    if isinstance(f, ForAll):
        return ForAll(f.var, rename_formula_symbols(f.body, mapping))
    if isinstance(f, Exists):
        return Exists(f.var, rename_formula_symbols(f.body, mapping))
    return f


def _repair_json_text(candidate: str) -> str:
    """Repairs common LLM JSON formatting glitches (trailing commas, raw LaTeX backslashes, control chars)."""
    s = candidate.strip()
    # Escape invalid JSON backslash escapes (e.g. LaTeX \sigma, \alpha, \textbf, \_)
    # Keep valid escapes: \" \\ \/ \b \f \n \r \t \uXXXX
    s = re.sub(r'\\(?!["\\/bfnrtu])', r"\\\\", s)
    # Remove trailing commas before closing } or ]
    s = re.sub(r",\s*([}\]])", r"\1", s)
    return s


def _try_parse_json_candidate(candidate: str) -> Optional[Any]:
    if not candidate:
        return None
    for text in (candidate, _repair_json_text(candidate)):
        try:
            return json.loads(text, strict=False)
        except Exception:
            pass
    return None


def _iter_balanced_json_blocks(text: str) -> List[str]:
    """Extracts top-level balanced `{...}` or `[...]` substrings while respecting quoted strings."""
    blocks: List[str] = []
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if ch in "{[":
            open_ch = ch
            close_ch = "}" if ch == "{" else "]"
            depth = 0
            in_str = False
            esc = False
            j = i
            while j < n:
                c = text[j]
                if in_str:
                    if esc:
                        esc = False
                    elif c == "\\":
                        esc = True
                    elif c == '"':
                        in_str = False
                else:
                    if c == '"':
                        in_str = True
                    elif c == open_ch:
                        depth += 1
                    elif c == close_ch:
                        depth -= 1
                        if depth == 0:
                            blocks.append(text[i : j + 1])
                            i = j
                            break
                j += 1
        i += 1
    # Prefer larger blocks first (e.g. full payload over tiny math braces like {x})
    blocks.sort(key=len, reverse=True)
    return blocks


def _recover_truncated_nodes_json(text: str) -> Optional[Dict[str, Any]]:
    """
    If an LLM truncated mid-JSON near the end of `"nodes": [ {...}, {...}, {incomplete`,
    salvages every complete node object inside the `"nodes"` array.
    """
    m = re.search(r'"(?:nodes|logic_nodes|concept_blocks|arguments|claims)"\s*:\s*\[', text, re.IGNORECASE)
    if not m:
        return None
    tail = text[m.end() :]
    recovered_nodes: List[Dict[str, Any]] = []
    for blk in _iter_balanced_json_blocks(tail):
        if not blk.startswith("{"):
            continue
        obj = _try_parse_json_candidate(blk)
        if isinstance(obj, dict) and any(
            k in obj for k in ("summary_claim", "claim", "title", "ast", "statement", "text", "local_id")
        ):
            recovered_nodes.append(obj)
    if recovered_nodes:
        # Preserve original order in text
        recovered_nodes.sort(key=lambda o: tail.find(str(o.get("local_id") or o.get("title") or "")))
        return {"nodes": recovered_nodes, "_recovered_truncated": True}
    return None


def _extract_json_object(raw_reply: str) -> Optional[Dict[str, Any]]:
    from premise_factory.llm_client import strip_think_tags

    if not raw_reply:
        return None

    # Try cleaned text first, then raw_reply (in case a model wrote JSON inside an unclosed <think>)
    variants = [strip_think_tags(raw_reply), raw_reply.strip()]
    for text in variants:
        if not text:
            continue

        # 1. Explicit fenced ```json ... ``` blocks first
        fenced = re.findall(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE)
        for fb in fenced:
            obj = _try_parse_json_candidate(fb.strip())
            if isinstance(obj, dict):
                return obj
            if isinstance(obj, list) and obj and isinstance(obj[0], dict):
                return {"nodes": obj}

        # 2. Direct full-string parse (handles clean format="json" outputs immediately)
        direct = _try_parse_json_candidate(text)
        if isinstance(direct, dict):
            return direct
        if isinstance(direct, list) and direct and isinstance(direct[0], dict):
            return {"nodes": direct}

        # 3. Quote-aware balanced `{...}` / `[...]` scanner (prefer full envelope dicts over inner child objects)
        fallback_obj: Optional[Dict[str, Any]] = None
        for blk in _iter_balanced_json_blocks(text):
            obj = _try_parse_json_candidate(blk)
            if isinstance(obj, dict):
                if any(
                    k in obj
                    for k in (
                        "nodes",
                        "logic_nodes",
                        "concept_blocks",
                        "arguments",
                        "claims",
                        "premises",
                        "symbol_merges",
                        "synthesis_nodes",
                        "cross_chunk_edges",
                        "final_conclusion_node_id",
                    )
                ):
                    return obj
                if fallback_obj is None:
                    fallback_obj = obj
            elif isinstance(obj, list) and obj and isinstance(obj[0], dict):
                return {"nodes": obj}

        # 4. Salvage completed nodes if response was truncated mid-JSON (before falling back to a lone child dict)
        salvaged = _recover_truncated_nodes_json(text)
        if salvaged:
            return salvaged

        if fallback_obj is not None:
            return fallback_obj

    return None


def _normalize_map_payload(parsed: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Normalizes common top-level list key variations (`logic_nodes`, `arguments`, `claims`, etc.) into `nodes`."""
    if not isinstance(parsed, dict):
        return None
    if isinstance(parsed.get("nodes"), list) and parsed["nodes"]:
        return parsed
    for alt_key in ("logic_nodes", "concept_blocks", "concepts", "arguments", "claims", "premises", "items", "blocks"):
        val = parsed.get(alt_key)
        if isinstance(val, list) and val and any(isinstance(x, dict) for x in val):
            normalized = dict(parsed)
            normalized["nodes"] = [x for x in val if isinstance(x, dict)]
            return normalized
    # Single node object returned at top level?
    if any(k in parsed for k in ("summary_claim", "claim", "ast", "statement", "title")):
        return {"nodes": [parsed]}
    return None


def _ensure_period(s: str) -> str:
    s = (s or "").strip()
    if not s:
        return ""
    if s[-1] not in ".!?":
        s += "."
    return s[0].upper() + s[1:]


def _primary_symbol_for_formula(f: Formula) -> str:
    if isinstance(f, Prop):
        return f.name
    if isinstance(f, Pred):
        return f.to_copi()
    atoms = collect_atoms(f)
    if atoms:
        return f.to_copi()
    return f.to_copi()


def _sync_formula_symbols_to_registry(
    f: Formula,
    meaning_hint: str,
    registry_map: Dict[str, Dict[str, str]],
) -> None:
    """Ensures every atomic symbol appearing in `f` exists in the document symbol table."""
    atoms = collect_atoms(f)
    for atom in atoms:
        if isinstance(atom, Prop):
            if atom.name not in registry_map:
                registry_map[atom.name] = {
                    "symbol": atom.name,
                    "kind": "proposition",
                    "meaning": meaning_hint if len(atoms) == 1 else f"Proposition {atom.name}",
                }
        elif isinstance(atom, Pred):
            pred_key = f"{atom.predicate}(x)"
            if pred_key not in registry_map and atom.predicate not in registry_map:
                registry_map[pred_key] = {
                    "symbol": pred_key,
                    "kind": "predicate",
                    "meaning": f"x satisfies {atom.predicate}",
                }
            for arg in atom.args:
                if arg not in ("x", "y", "z") and arg not in registry_map:
                    registry_map[arg] = {
                        "symbol": arg,
                        "kind": "constant",
                        "meaning": f"Individual constant {arg}",
                    }


# =============================================================================
# 3. Pass 2 & Pass 3: Chunked Map-Reduce LLM Hierarchical Extraction
# =============================================================================

_MAP_SYSTEM_PROMPT = """You are the PremiseFactory Hierarchical Symbolic Logic Extractor (Copi's Symbolic Logic).
You are processing ONE chunk of a larger document as part of a Map-Reduce logical extraction pipeline.

Your goals for this chunk:
1. FILTER NOISE: Ignore greetings, rhetorical fluff, anecdotes, transitional filler, and non-argumentative commentary. Count roughly how many sentences were filtered as non-argumentative in `filtered_noise_count`.
2. CONCEPT-BLOCK LOGIC NODES: Group cohesive paragraphs or logical steps into meaningful Concept-Block Logic Nodes instead of emitting noisy flat sentence lists.
   - Each node MUST correspond to a specific paragraph/concept block in the chunk and cite its EXACT integer block number(s) in `source_blocks` (e.g. `[5]`, NOT the same blocks repeated for every node!).
   - Each node MUST have a UNIQUE, specific `title` (3-7 words reflecting that concept block) and a UNIQUE, complete `summary_claim` sentence.
   - If a paragraph argues toward a local claim using 2+ supporting claims, make the paragraph's main claim the node's `summary_claim` + `ast`, and list the supporting claims inside `internal_premises` so the node's derivation is locally valid in Copi logic!
   - If an argument skips an obvious unstated conditional bridge (e.g., states P and concludes Q without explicitly stating P -> Q), include the missing bridge as an internal premise with `"is_implicit": true` (or as a separate node with `"role": "implicit_bridge"`).
3. GLOBAL SYMBOL CONSISTENCY: You are given a Rolling Symbol Ledger of symbols already defined in earlier chunks.
   - ALWAYS REUSE existing symbols from the ledger when the same concept, entity, or predicate appears!
   - Only mint new short uppercase symbols (e.g., P, Q, R, S1, K2, ...) for genuinely new concepts.
   - Also reuse `prior_nodes` IDs (e.g., "N2") in `supports_from` whenever a node in this chunk builds upon an earlier chunk's sub-conclusion or premise!
4. STRICT COPI AST S-EXPRESSION SYNTAX for every `ast` field:
   - Negation (~):              (NOT P)
   - Conjunction (•):           (AND P Q)
   - Disjunction (∨):           (OR P Q)
   - Material Conditional (⊃):  (IMP P Q)
   - Material Biconditional (≡):(IFF P Q)
   - Universal Quantifier (x):  (FORALL x (IMP (H x) (M x)))
   - Existential Quantifier:    (EXISTS x (AND (H x) (M x)))
   - Propositional atom:        P, Q, R, P1, C2 (uppercase alphanumeric, NO spaces)
   - Predicate application:     (H s), (M x) (uppercase predicate, lowercase arg)

Return STRICTLY valid JSON (no markdown fences, no commentary) matching this schema:
{
  "filtered_noise_count": 0,
  "new_symbols": [
    {"symbol": "P", "kind": "proposition", "meaning": "Clean canonical description"}
  ],
  "nodes": [
    {
      "local_id": "L1",
      "role": "foundation_premise|evidence|concept_block|sub_conclusion|implicit_bridge|counter_premise|rebuttal|final_conclusion",
      "title": "Short 3-7 word concept title",
      "section": "Section name",
      "source_blocks": [1, 2],
      "summary_claim": "One crisp canonical logical sentence summarizing this node.",
      "ast": "(IMP P Q)",
      "internal_premises": [
        {"raw_text": "original phrase", "simplified_text": "Clean premise.", "ast": "P", "is_implicit": false}
      ],
      "supports_from": [
        {"source_id": "N1", "relation": "serial|linked|convergent|rebuts|contradicts|implicit_bridge", "label": "optional short reason"}
      ]
    }
  ]
}"""


_REDUCE_SYSTEM_PROMPT = """You are the PremiseFactory Global Synthesis & Chain-of-Thought Assembler (Copi's Symbolic Logic).
You are given the extracted Concept-Block Logic Nodes and Symbol Registry across ALL chunks of a document.

Your task is to synthesize the document-wide hierarchical reasoning chain:
1. SYMBOL UNIFICATION (`symbol_merges`): Identify any duplicate symbols minted in different chunks that actually mean the exact same proposition/predicate, and map `"from"` -> `"to"`.
2. GLOBAL CHAIN CONNECTIONS (`cross_chunk_edges`): Connect earlier section sub-conclusions (`N1`, `N2`, ...) to later nodes or synthesis nodes so the full chain of thought from foundation premises -> sub-conclusions -> final conclusion is explicitly connected.
   - Allowed relations: `"serial"`, `"linked"`, `"convergent"`, `"rebuts"`, `"contradicts"`, `"implicit_bridge"`.
3. HIGHER-LEVEL SYNTHESIS NODES (`synthesis_nodes`): Only if needed (e.g., to tie multiple section sub-conclusions into an overarching document thesis, or to add an explicit `implicit_bridge` enthymeme where a logical leap exists), emit Tier-3 synthesis nodes using STRICT Copi S-expression AST syntax and existing symbols.
4. FINAL CONCLUSION (`final_conclusion_node_id`): Identify the single primary Final Conclusion node ID (either an existing `N#` or a newly created `S#` synthesis node).
5. EXECUTIVE CHAIN (`executive_chain`): Write 2-4 crisp sentences tracing how the sub-conclusions logically build toward the final conclusion.

Return STRICTLY valid JSON (no markdown fences):
{
  "symbol_merges": [
    {"from": "P9", "to": "P2", "reason": "Same claim phrased differently"}
  ],
  "synthesis_nodes": [
    {
      "local_id": "S1",
      "role": "sub_conclusion|implicit_bridge|final_conclusion",
      "title": "Short title",
      "section": "Synthesis",
      "summary_claim": "Clean logical claim.",
      "ast": "R",
      "supports_from": [
        {"source_id": "N3", "relation": "linked", "label": "supports"}
      ]
    }
  ],
  "cross_chunk_edges": [
    {"source": "N2", "target": "N5", "relation": "serial", "label": "sub-conclusion feeds next section"}
  ],
  "final_conclusion_node_id": "N5",
  "executive_chain": "Concise narrative of how premises and sub-conclusions build to the final conclusion."
}"""


def _format_chunk_for_prompt(chunk: DocumentChunk) -> str:
    lines = [
        f"Chunk {chunk.chunk_index} | Section Path: {' > '.join(chunk.section_path)}"
    ]
    for b in chunk.blocks:
        overlap_tag = " [CONTEXT OVERLAP — do not duplicate existing nodes from this block]" if b.index in chunk.overlap_block_indices else ""
        page_tag = f" | Page {b.page}" if b.page else ""
        lines.append(f"[Block {b.index} | Section: {b.section}{page_tag} | {b.kind}{overlap_tag}]\n{b.text}")
    return "\n\n".join(lines)


def _build_rolling_ledger_text(
    registry_map: Dict[str, Dict[str, str]],
    prior_nodes: List[Dict[str, Any]],
    max_symbols: int = 60,
    max_nodes: int = 25,
) -> str:
    sym_entries = list(registry_map.values())[-max_symbols:]
    sym_lines = [
        f"  {s['symbol']} [{s['kind']}]: {s['meaning']}" for s in sym_entries
    ] or ["  (none yet)"]

    # Prioritize sub_conclusions, final_conclusions, and recent concept blocks in ledger
    priority_nodes = [
        n for n in prior_nodes if n["role"] in ("sub_conclusion", "final_conclusion", "concept_block")
    ]
    recent_nodes = (priority_nodes or prior_nodes)[-max_nodes:]
    node_lines = [
        f"  {n['node_id']} [{n['role']} | {n['section']}]: {n['summary_claim']}  | AST: {n['ast']}"
        for n in recent_nodes
    ] or ["  (none yet)"]

    return (
        "=== ROLLING SYMBOL LEDGER (REUSE THESE SYMBOLS!) ===\n"
        + "\n".join(sym_lines)
        + "\n\n=== PRIOR EXTRACTED LOGIC NODES (REFERENCE BY ID IN supports_from) ===\n"
        + "\n".join(node_lines)
    )


def _node_excerpt_from_blocks(
    source_block_ids: List[int],
    block_lookup: Dict[int, TextBlock],
    fallback: str = "",
    max_chars: int = 2400,
) -> Tuple[str, List[int]]:
    texts: List[str] = []
    pages: List[int] = []
    for bid in source_block_ids:
        b = block_lookup.get(bid)
        if b:
            texts.append(b.text)
            if b.page is not None and b.page not in pages:
                pages.append(b.page)
    joined = "\n\n".join(texts).strip()
    if len(joined) > max_chars:
        joined = joined[: max_chars - 1].rsplit(" ", 1)[0].rstrip() + "…"
    return (joined or fallback), pages


_GENERIC_TITLE_RE = re.compile(
    r"^(?:extracted\s+claim|untitled|argument|node|concept(?:\s+block)?|premise|claim|statement|block|section|sub[- ]?conclusion|summary)\s*#?\d*\.?$",
    re.IGNORECASE,
)
_TITLE_STOPWORDS = {
    "the", "a", "an", "of", "to", "in", "on", "at", "for", "with", "by", "from",
    "that", "this", "these", "those", "it", "is", "are", "was", "were", "be",
    "as", "if", "then", "and", "or", "but", "so", "thus", "therefore", "hence",
}


def _truncate_words(text: str, max_chars: int) -> str:
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if len(clean) <= max_chars:
        return clean
    cut = clean[: max_chars - 1].rsplit(" ", 1)[0].rstrip(" ,;:-")
    return (cut or clean[: max_chars - 1]) + "…"


def _first_sentence(text: str, max_chars: int = 220) -> str:
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if not clean:
        return ""
    m = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", clean, maxsplit=1)
    sent = m[0].strip() if m else clean
    return _truncate_words(sent, max_chars)


def _content_tokens(text: str) -> Set[str]:
    return {
        w.lower()
        for w in re.findall(r"[A-Za-z0-9]{3,}", text or "")
        if w.lower() not in _TITLE_STOPWORDS
    }


def _parse_raw_block_ids(
    rn: Dict[str, Any],
    valid_chunk_ids: Set[int],
    all_valid_ids: Set[int],
) -> List[int]:
    """Flexibly parses block indices from common LLM field names & string formats ('Block 5', '4-6')."""
    raw_val = None
    for key in ("source_blocks", "blocks", "block_ids", "block_indices", "source_block", "block_id", "block", "block_ref"):
        val = rn.get(key)
        if val is not None and val != [] and val != "":
            raw_val = val
            break
    if raw_val is None:
        return []

    items = raw_val if isinstance(raw_val, list) else [raw_val]
    found: List[int] = []
    for item in items:
        if isinstance(item, int):
            found.append(item)
        elif isinstance(item, str):
            # Support ranges like "4-6" as well as "Block 5" or "4, 5"
            for m in re.finditer(r"(\d+)\s*[-–]\s*(\d+)|(\d+)", item):
                if m.group(1) and m.group(2):
                    a, b = int(m.group(1)), int(m.group(2))
                    if 0 <= (b - a) <= 6:
                        found.extend(range(a, b + 1))
                    else:
                        found.extend([a, b])
                elif m.group(3):
                    found.append(int(m.group(3)))

    # Keep deduplicated valid IDs (preferring IDs inside this chunk)
    in_chunk = []
    in_doc = []
    for bid in found:
        if bid in valid_chunk_ids and bid not in in_chunk:
            in_chunk.append(bid)
        if bid in all_valid_ids and bid not in in_doc:
            in_doc.append(bid)
    return in_chunk or in_doc


def _match_best_source_blocks(
    search_text: str,
    chunk: DocumentChunk,
    claimed_blocks: Set[int],
    idx_in_chunk: int,
) -> List[int]:
    """
    Matches a node to the single most relevant paragraph/concept block in `chunk`
    using lexical overlap, preferring unclaimed blocks so distinct nodes never
    collapse onto the same fallback block.
    """
    candidates = [
        b for b in chunk.blocks
        if b.index not in chunk.overlap_block_indices and b.kind != "heading"
    ]
    if not candidates:
        candidates = [b for b in chunk.blocks if b.kind != "heading"] or list(chunk.blocks)
    if not candidates:
        return []

    q_tokens = _content_tokens(search_text)
    if q_tokens:
        best_block = None
        best_score = 0.0
        for b in candidates:
            b_tokens = _content_tokens(b.text)
            if not b_tokens:
                continue
            inter = len(q_tokens & b_tokens)
            if inter == 0:
                continue
            score = inter / (len(q_tokens) ** 0.5)
            # Mildly prefer blocks not already claimed by an earlier node in this chunk
            if b.index in claimed_blocks:
                score *= 0.55
            if score > best_score:
                best_score = score
                best_block = b
        if best_block is not None and best_score > 0:
            return [best_block.index]

    # No lexical overlap: assign the next unclaimed block sequentially so nodes stay distinct
    unclaimed = [b for b in candidates if b.index not in claimed_blocks]
    pick = unclaimed[0] if unclaimed else candidates[idx_in_chunk % len(candidates)]
    return [pick.index]


def _extract_raw_text_field(d: Dict[str, Any], keys: Sequence[str]) -> str:
    for k in keys:
        val = d.get(k)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def _reconstruct_claim_from_ast(raw_ast: str, registry_map: Dict[str, Dict[str, str]]) -> str:
    """Attempts to synthesize a readable claim from an AST's symbols & registry meanings."""
    norm = _normalize_llm_ast_string(raw_ast)
    if not norm:
        return ""
    try:
        f = parse_formula(norm)
    except Exception:
        return ""
    if isinstance(f, Prop) and f.name in registry_map:
        m = registry_map[f.name].get("meaning", "").strip()
        if m and not m.startswith("Proposition "):
            return m
    if isinstance(f, Not) and isinstance(f.operand, Prop) and f.operand.name in registry_map:
        m = registry_map[f.operand.name].get("meaning", "").strip()
        if m and not m.startswith("Proposition "):
            return f"It is not the case that {m[0].lower() + m[1:]}"
    if isinstance(f, BinOp) and f.op == "IMP" and isinstance(f.left, Prop) and isinstance(f.right, Prop):
        ml = registry_map.get(f.left.name, {}).get("meaning", "").strip()
        mr = registry_map.get(f.right.name, {}).get("meaning", "").strip()
        if ml and mr and not ml.startswith("Proposition ") and not mr.startswith("Proposition "):
            return f"If {ml[0].lower() + ml[1:]}, then {mr[0].lower() + mr[1:]}"
    return ""


def _build_node_labeling(
    node_id: str,
    raw_title: str,
    summary_claim: str,
    source_excerpt: str,
    section: str = "Main",
) -> Dict[str, str]:
    """
    Produces consistent, human-readable relative labels for a LogicNode:
    - `title`: concise concept title (derived from LLM title or first meaningful words of claim/concept block)
    - `label`: full readable identifier e.g. `N1 · Blackout Risk Escalates`
    - `short_label`: compact identifier for chips/lemmas e.g. `N1: Blackout Risk…`
    - `fragment_preview`: leading words of the source paragraph/fragment (`"Coding agents spend..."`)
    - `fragment_initials`: 2-4 uppercase lead letters of the source paragraph/concept (e.g. `CASB`)
    """
    src_clean = re.sub(r"\s+", " ", (source_excerpt or summary_claim or "").strip())
    fragment_preview = _truncate_words(src_clean, 92)

    # Synthesize a meaningful title when raw_title is blank or generic
    cand_title = re.sub(r"\s+", " ", (raw_title or "").strip()).strip(". ")
    if not cand_title or _GENERIC_TITLE_RE.match(cand_title):
        claim_clean = (summary_claim or "").strip()
        # Prefer first few words of the concept block / claim (never a generic placeholder)
        source_for_title = (
            claim_clean
            if claim_clean and not _GENERIC_TITLE_RE.match(claim_clean)
            else src_clean
        )
        base = re.sub(
            r"^(?:if\s+|therefore,?\s*|thus,?\s*|hence,?\s*|that\s+|the\s+)",
            "",
            (source_for_title or node_id).strip(),
            flags=re.IGNORECASE,
        ).strip(". ")
        words = base.split()
        cand_title = " ".join(words[:7]) if words else node_id
        if cand_title:
            cand_title = cand_title[0].upper() + cand_title[1:]
    title = _truncate_words(cand_title, 56)

    # First-letters mnemonic tag from the paragraph/concept lead
    sig_words = [
        w for w in re.findall(r"[A-Za-z0-9]+", src_clean or title)
        if w.lower() not in _TITLE_STOPWORDS and len(w) > 1
    ]
    if not sig_words:
        sig_words = re.findall(r"[A-Za-z0-9]+", title or node_id)
    initials = "".join(w[0].upper() for w in sig_words[:4])[:4] or node_id

    label = f"{node_id} · {title}"
    short_label = f"{node_id}: {_truncate_words(title, 28)}"
    return {
        "title": title,
        "label": label,
        "short_label": short_label,
        "fragment_preview": fragment_preview,
        "fragment_initials": initials,
    }


def _emit_progress(
    progress_cb: Optional[Callable[[Dict[str, Any]], None]],
    stage: str,
    message: str,
    level: str = "info",
    progress: Optional[int] = None,
    **extra: Any,
) -> None:
    if not progress_cb:
        return
    event: Dict[str, Any] = {
        "type": "log",
        "ts": time.strftime("%H:%M:%S"),
        "stage": stage,
        "level": level,
        "message": message,
    }
    if progress is not None:
        event["progress"] = max(0, min(100, int(progress)))
    if extra:
        event.update(extra)
    try:
        progress_cb(event)
    except Exception:
        pass


def run_llm_hierarchical_extraction(
    extraction: DocumentExtraction,
    registry_cls: Any,
    nl_parser_fn: Callable[[str, Any], Tuple[str, Formula]],
    max_chunk_chars: int = 5500,
    overlap_blocks: int = 1,
    doc_id: str = "doc_1",
    progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    academic_profile: Optional[AcademicProfile] = None,
) -> Optional[Dict[str, Any]]:
    """
    Executes the full Chunked Map-Reduce LLM Hierarchical Extraction pipeline:
    - Pass 1: Structural & IMRaD chapter-aware chunking (skips auxiliary sections on arXiv papers)
    - Pass 2: Chunked Map with Abstract Thesis Anchor, chapter guidance, Rolling Symbol Ledger
              & per-claim AST validation/repair
    - Pass 3: Global Reduce synthesis (symbol unification, IMRaD research arc links, final thesis)
    Returns None only if no LLM is active or zero valid nodes could be produced.
    """
    from premise_factory.llm_client import get_llm_config, has_active_llm, request_chat_completion

    ready, _ = has_active_llm()
    if not ready:
        return None

    llm_cfg = get_llm_config()
    provider_label = f"{llm_cfg.get('provider', 'llm')}:{llm_cfg.get('model', '')}"
    profile = academic_profile or analyze_academic_structure(extraction)

    if profile.is_academic:
        roles_found = []
        for ch_entry in profile.chapter_outline:
            r_lbl = ch_entry["role_label"]
            if not ch_entry["skipped"] and r_lbl not in roles_found:
                roles_found.append(r_lbl)
        skip_note = (
            f"; skipped {len(profile.skipped_sections)} auxiliary section(s): {', '.join(profile.skipped_sections[:3])}"
            if profile.skipped_sections
            else ""
        )
        tag = f"ArXiv ({profile.arxiv_id})" if profile.arxiv_id else "Academic Research Paper"
        _emit_progress(
            progress_cb,
            "paper_profile",
            f"Detected {tag} structure ({', '.join(roles_found[:7])}){skip_note}. Anchoring extraction to Abstract thesis.",
            level="info",
            progress=11,
        )

    chunks = chunk_document_blocks(
        extraction,
        max_chunk_chars=max_chunk_chars,
        overlap_blocks=overlap_blocks,
        academic_profile=profile,
    )
    if not chunks:
        return None

    _emit_progress(
        progress_cb,
        "chunking",
        f"Prepared {len(chunks)} {'IMRaD chapter-aware' if profile.is_academic else 'heading-aware'} chunk(s) from {len(extraction.blocks) - len(profile.skipped_block_indices)} active blocks (max {max_chunk_chars:,}/chunk) for {provider_label}.",
        level="info",
        progress=12,
        chunk_count=len(chunks),
    )

    block_lookup = {b.index: b for b in extraction.blocks}
    registry_obj = registry_cls()
    registry_map: Dict[str, Dict[str, str]] = {}
    all_nodes: List[Dict[str, Any]] = []
    all_edges: List[Dict[str, Any]] = []
    warnings: List[str] = []

    map_llm_calls = 0
    reduce_llm_calls = 0
    repaired_asts = 0
    filtered_noise_total = 0
    provider_meta = {"provider": llm_cfg.get("provider", "llm"), "model": llm_cfg.get("model", "")}

    # -------------------------------------------------------------------------
    # Pass 2: Map Phase (Sequential Rolling-Ledger Extraction per Chunk)
    # -------------------------------------------------------------------------
    for chunk in chunks:
        if cancel_check and cancel_check():
            _emit_progress(progress_cb, "cancelled", "Extraction cancelled by user.", level="warn")
            raise RuntimeError("Extraction cancelled by user.")

        sec_label = " > ".join(chunk.section_path[-2:]) if chunk.section_path else "Main"
        chapter_badge = (
            f"{PAPER_ROLE_LABELS.get(chunk.paper_role, 'Body').upper()} • "
            if profile.is_academic and chunk.paper_role != "other"
            else ""
        )
        first_non_ov = next(
            (b.text for b in chunk.blocks if b.index not in chunk.overlap_block_indices and b.kind != "heading"),
            chunk.blocks[0].text if chunk.blocks else "",
        )
        chunk_lead = _truncate_words(first_non_ov, 64)
        base_pct = 14 + int(((chunk.chunk_index - 1) / max(1, len(chunks))) * 64)

        _emit_progress(
            progress_cb,
            "map_start",
            f"Chunk {chunk.chunk_index}/{len(chunks)} [{chapter_badge}{sec_label}] — {chunk.char_count:,} chars, {len(registry_map)} ledger symbols • ¶ \"{chunk_lead}\"",
            level="info",
            progress=base_pct,
            chunk=chunk.chunk_index,
            total_chunks=len(chunks),
            paper_role=chunk.paper_role,
        )

        ledger_text = _build_rolling_ledger_text(registry_map, all_nodes)
        chunk_text = _format_chunk_for_prompt(chunk)
        academic_context_block = ""
        if profile.is_academic:
            ctx_parts = []
            if profile.abstract_text:
                ctx_parts.append(
                    "=== RESEARCH PAPER THESIS ANCHOR (ABSTRACT) ===\n"
                    f"{profile.abstract_text}"
                )
            ctx_parts.append(
                "=== CURRENT CHAPTER EPISTEMOLOGICAL GUIDANCE ===\n"
                f"{get_chapter_extraction_guidance(chunk.paper_role)}"
            )
            academic_context_block = "\n\n".join(ctx_parts) + "\n\n"

        user_prompt = (
            f"Document Title: {extraction.title}\n"
            f"Progress: Chunk {chunk.chunk_index} of {len(chunks)}\n\n"
            f"{academic_context_block}"
            f"{ledger_text}\n\n"
            f"=== CURRENT CHUNK CONTENT ===\n"
            f"{chunk_text}\n\n"
            f"Extract meaningful Concept-Block Logic Nodes, reuse existing symbols/node IDs where applicable, "
            f"and return STRICT JSON."
        )

        t0 = time.monotonic()
        map_llm_calls += 1
        raw_reply, meta = request_chat_completion(
            system_prompt=_MAP_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            json_mode=True,
        )
        elapsed_s = time.monotonic() - t0
        if meta.get("provider"):
            provider_meta = meta

        parsed = _normalize_map_payload(_extract_json_object(raw_reply or ""))

        # If first attempt returned non-JSON or empty nodes (and wasn't a hard connection error), do 1 compact JSON retry
        if not parsed and not meta.get("error") and not (cancel_check and cancel_check()):
            compact_prompt = (
                f"Chunk {chunk.chunk_index}/{len(chunks)} of '{extraction.title}'.\n"
                f"Output ONLY a valid JSON object with key \"nodes\" (array of 2-5 objects, each with "
                f"\"local_id\", \"title\", \"summary_claim\", \"source_blocks\", \"ast\", \"role\"). No prose or markdown.\n\n"
                f"{chunk_text[:4800]}"
            )
            map_llm_calls += 1
            retry_reply, retry_meta = request_chat_completion(
                system_prompt="Return ONLY strict valid JSON matching {\"new_symbols\": [...], \"nodes\": [...]}.",
                user_prompt=compact_prompt,
                json_mode=True,
            )
            elapsed_s = time.monotonic() - t0
            if retry_reply:
                raw_reply = retry_reply
                meta = retry_meta
                parsed = _normalize_map_payload(_extract_json_object(raw_reply))

        if not parsed or not isinstance(parsed.get("nodes"), list) or not parsed["nodes"]:
            diag_parts = []
            if meta.get("error"):
                diag_parts.append(str(meta["error"]))
            else:
                rlen = len(raw_reply or "")
                done_r = meta.get("done_reason")
                eval_c = meta.get("eval_count")
                ctx_c = meta.get("num_ctx")
                if done_r or eval_c:
                    diag_parts.append(f"done={done_r}, tokens={eval_c}, ctx={ctx_c}")
                if rlen == 0:
                    diag_parts.append("empty LLM reply")
                else:
                    preview = re.sub(r"\s+", " ", (raw_reply or "").strip())[:110]
                    diag_parts.append(f"non-JSON reply ({rlen} chars): \"{preview}\"")
            err_detail = " | ".join(diag_parts) or "unparseable LLM reply"
            warn_msg = f"Chunk {chunk.chunk_index}/{len(chunks)} skipped after {elapsed_s:.1f}s: {err_detail}"
            warnings.append(warn_msg)
            _emit_progress(
                progress_cb,
                "map_warn",
                warn_msg,
                level="warn",
                progress=14 + int((chunk.chunk_index / max(1, len(chunks))) * 64),
                chunk=chunk.chunk_index,
                total_chunks=len(chunks),
            )
            continue

        if parsed.get("_recovered_truncated"):
            warnings.append(f"Chunk {chunk.chunk_index}/{len(chunks)} output was truncated mid-JSON; salvaged {len(parsed['nodes'])} completed node(s).")

        chunk_noise = 0
        try:
            chunk_noise = max(0, int(parsed.get("filtered_noise_count") or 0))
            filtered_noise_total += chunk_noise
        except Exception:
            pass

        syms_before = len(registry_map)
        # Register newly declared symbols
        for sym_entry in parsed.get("new_symbols") or []:
            if not isinstance(sym_entry, dict) or not sym_entry.get("symbol"):
                continue
            sym = str(sym_entry["symbol"]).strip()
            if sym and sym not in registry_map:
                registry_map[sym] = {
                    "symbol": sym,
                    "kind": str(sym_entry.get("kind") or "proposition").strip().lower(),
                    "meaning": str(sym_entry.get("meaning") or sym).strip(),
                }

        # Map local_ids in this chunk -> global sequential N1, N2, ...
        local_to_global: Dict[str, str] = {}
        raw_chunk_nodes = [n for n in parsed["nodes"] if isinstance(n, dict)]
        for rn in raw_chunk_nodes:
            gid = f"N{len(all_nodes) + len(local_to_global) + 1}"
            lid = str(rn.get("local_id") or rn.get("id") or "").strip()
            if lid:
                local_to_global[lid] = gid

        existing_ids = {n["node_id"] for n in all_nodes}
        chunk_added_labels: List[str] = []

        valid_chunk_ids = {b.index for b in chunk.blocks}
        all_valid_ids = set(block_lookup.keys())

        # Detect if the LLM blindly stamped the exact same block list onto multiple nodes in this chunk
        raw_block_lists = [
            tuple(_parse_raw_block_ids(rn, valid_chunk_ids, all_valid_ids))
            for rn in raw_chunk_nodes
        ]
        block_list_counts: Dict[Tuple[int, ...], int] = {}
        for bl in raw_block_lists:
            if bl:
                block_list_counts[bl] = block_list_counts.get(bl, 0) + 1
        claimed_blocks: Set[int] = set()

        for idx_in_chunk, rn in enumerate(raw_chunk_nodes):
            lid = str(rn.get("local_id") or rn.get("id") or "").strip()
            gid = local_to_global.get(lid) or f"N{len(all_nodes) + 1}"
            existing_ids.add(gid)

            role = str(rn.get("role") or rn.get("type") or "concept_block").strip().lower()
            if role not in VALID_NODE_ROLES:
                role = "concept_block"

            raw_title = _extract_raw_text_field(rn, ("title", "name", "heading", "topic", "label"))
            raw_claim = _extract_raw_text_field(
                rn,
                (
                    "summary_claim",
                    "claim",
                    "summary",
                    "statement",
                    "proposition",
                    "conclusion",
                    "premise",
                    "text",
                    "content",
                    "description",
                    "body",
                    "meaning",
                ),
            )
            raw_ast_str = _extract_raw_text_field(rn, ("ast", "formula", "copi", "logic", "symbolic"))
            ast_claim_hint = _reconstruct_claim_from_ast(raw_ast_str, registry_map)

            raw_ips = (
                rn.get("internal_premises")
                or rn.get("premises")
                or rn.get("supporting_premises")
                or rn.get("evidence")
                or []
            )
            if not isinstance(raw_ips, list):
                raw_ips = []
            ip_texts_preview = [
                _extract_raw_text_field(ip, ("simplified_text", "raw_text", "text", "claim", "premise", "statement"))
                for ip in raw_ips
                if isinstance(ip, dict)
            ]

            search_text = " ".join(
                t for t in [raw_title, raw_claim, ast_claim_hint, *ip_texts_preview] if t
            )

            parsed_bl = list(raw_block_lists[idx_in_chunk])
            is_duplicate_span = (
                len(raw_chunk_nodes) > 1
                and bool(parsed_bl)
                and block_list_counts.get(tuple(parsed_bl), 0) > 1
            )
            if not parsed_bl or is_duplicate_span:
                source_blocks = _match_best_source_blocks(
                    search_text=search_text,
                    chunk=chunk,
                    claimed_blocks=claimed_blocks,
                    idx_in_chunk=idx_in_chunk,
                )
            else:
                source_blocks = parsed_bl

            for bid in source_blocks:
                claimed_blocks.add(bid)

            excerpt, pages = _node_excerpt_from_blocks(
                source_blocks,
                block_lookup,
                fallback=raw_claim or raw_title,
                max_chars=2400,
            )

            # Ground section to the actual matched source block whenever available
            matched_block_sec = (
                block_lookup[source_blocks[0]].section
                if source_blocks and source_blocks[0] in block_lookup and block_lookup[source_blocks[0]].section
                else ""
            )
            llm_section = _extract_raw_text_field(rn, ("section", "section_title"))
            section = (
                matched_block_sec
                or llm_section
                or (chunk.section_path[-1] if chunk.section_path else "Main")
            )

            # Build real summary_claim — NEVER fall back to literal "Extracted claim."
            chosen_claim = raw_claim
            if not chosen_claim or _GENERIC_TITLE_RE.match(chosen_claim):
                chosen_claim = (
                    ast_claim_hint
                    or (ip_texts_preview[-1] if ip_texts_preview else "")
                    or (raw_title if raw_title and not _GENERIC_TITLE_RE.match(raw_title) else "")
                    or _first_sentence(excerpt)
                    or f"Concept block {gid}"
                )
            summary_claim = _ensure_period(chosen_claim)

            # Strictly validate or repair node AST
            node_f, was_repaired = validate_or_repair_ast(
                raw_ast_str,
                summary_claim,
                registry_obj,
                nl_parser_fn,
            )
            if was_repaired:
                repaired_asts += 1
            _sync_formula_symbols_to_registry(node_f, summary_claim, registry_map)

            # Validate internal premises of this concept block
            internal_premises: List[Dict[str, Any]] = []
            for p_idx, ip in enumerate(raw_ips, start=1):
                if isinstance(ip, str) and ip.strip():
                    ip = {"simplified_text": ip.strip(), "raw_text": ip.strip()}
                if not isinstance(ip, dict):
                    continue
                ip_simp_raw = _extract_raw_text_field(
                    ip, ("simplified_text", "claim", "premise", "statement", "text", "raw_text")
                )
                ip_simp = _ensure_period(ip_simp_raw)
                if not ip_simp:
                    continue
                ip_raw = _extract_raw_text_field(ip, ("raw_text", "quote", "source_text")) or ip_simp
                ip_ast_raw = _extract_raw_text_field(ip, ("ast", "formula", "copi", "logic"))
                ip_f, ip_rep = validate_or_repair_ast(
                    ip_ast_raw,
                    ip_simp,
                    registry_obj,
                    nl_parser_fn,
                )
                if ip_rep:
                    repaired_asts += 1
                _sync_formula_symbols_to_registry(ip_f, ip_simp, registry_map)
                internal_premises.append({
                    "id": f"{gid}.P{p_idx}",
                    "raw_text": ip_raw,
                    "simplified_text": ip_simp,
                    "copi": ip_f.to_copi(),
                    "ast": ip_f.to_ast(),
                    "ascii": ip_f.to_ascii(),
                    "is_implicit": bool(ip.get("is_implicit", False)),
                })

            # Resolve supports_from edges (either prior global N# or same-chunk local_id)
            support_ids: List[str] = []
            edge_types: Dict[str, str] = {}
            for sup in rn.get("supports_from") or rn.get("depends_on") or []:
                if isinstance(sup, str):
                    src_raw, rel, lbl = sup.strip(), "serial", ""
                elif isinstance(sup, dict):
                    src_raw = str(sup.get("source_id") or sup.get("source") or sup.get("from") or "").strip()
                    rel = str(sup.get("relation") or sup.get("type") or "serial").strip().lower()
                    lbl = str(sup.get("label") or "").strip()
                else:
                    continue
                resolved = local_to_global.get(src_raw) or (src_raw if src_raw in existing_ids else None)
                if not resolved or resolved == gid:
                    continue
                if rel not in VALID_EDGE_RELATIONS:
                    rel = "serial"
                if resolved not in support_ids:
                    support_ids.append(resolved)
                edge_types[resolved] = rel
                all_edges.append({
                    "id": f"E{len(all_edges) + 1}",
                    "source": resolved,
                    "target": gid,
                    "relation": rel,
                    "label": lbl or rel.replace("_", " "),
                    "on_critical_path": False,
                })

            lbl_info = _build_node_labeling(
                node_id=gid,
                raw_title=raw_title,
                summary_claim=summary_claim,
                source_excerpt=excerpt,
                section=section,
            )
            tier = 1 if role in ("foundation_premise", "evidence", "counter_premise") and not internal_premises else (
                3 if role == "final_conclusion" else 2
            )

            node_paper_role = (
                profile.block_roles.get(source_blocks[0], chunk.paper_role)
                if profile.is_academic and source_blocks
                else (chunk.paper_role if profile.is_academic else "other")
            )

            all_nodes.append({
                "node_id": gid,
                "doc_id": doc_id,
                "tier": tier,
                "role": role,
                "paper_role": node_paper_role,
                "paper_role_label": PAPER_ROLE_LABELS.get(node_paper_role, "Body") if profile.is_academic else "",
                "title": lbl_info["title"],
                "label": lbl_info["label"],
                "short_label": lbl_info["short_label"],
                "fragment_preview": lbl_info["fragment_preview"],
                "fragment_initials": lbl_info["fragment_initials"],
                "section": section,
                "section_path": list(chunk.section_path),
                "chunk_index": chunk.chunk_index,
                "source_blocks": source_blocks,
                "source_pages": pages,
                "source_excerpt": excerpt,
                "summary_claim": summary_claim,
                "symbol": _primary_symbol_for_formula(node_f),
                "copi": node_f.to_copi(),
                "ast": node_f.to_ast(),
                "ascii": node_f.to_ascii(),
                "internal_premises": internal_premises,
                "support_ids": support_ids,
                "edge_types": edge_types,
                "is_implicit_bridge": (role == "implicit_bridge"),
                "on_critical_path": False,
                "has_contradiction": False,
                "local_verification": None,
            })
            chunk_added_labels.append(lbl_info["short_label"])

        new_sym_cnt = max(0, len(registry_map) - syms_before)
        preview_nodes = ", ".join(chunk_added_labels[:3]) + (
            f" (+{len(chunk_added_labels) - 3} more)" if len(chunk_added_labels) > 3 else ""
        )
        _emit_progress(
            progress_cb,
            "map_done",
            f"Chunk {chunk.chunk_index}/{len(chunks)} done in {elapsed_s:.1f}s → +{len(chunk_added_labels)} node(s) [{preview_nodes}], +{new_sym_cnt} symbol(s), {chunk_noise} filler filtered.",
            level="success",
            progress=14 + int((chunk.chunk_index / max(1, len(chunks))) * 64),
            chunk=chunk.chunk_index,
            total_chunks=len(chunks),
            elapsed_s=round(elapsed_s, 2),
        )

    if not all_nodes:
        return None

    # -------------------------------------------------------------------------
    # Pass 3: Reduce / Global Synthesis Pass (Multi-Chunk or Rich Node Graphs)
    # -------------------------------------------------------------------------
    executive_chain = ""
    explicit_final_id: Optional[str] = None

    should_reduce = len(chunks) > 1 or len(all_nodes) >= 4
    if should_reduce:
        if cancel_check and cancel_check():
            _emit_progress(progress_cb, "cancelled", "Extraction cancelled before global synthesis.", level="warn")
            raise RuntimeError("Extraction cancelled by user.")

        _emit_progress(
            progress_cb,
            "reduce_start",
            f"Global Reduce synthesis across {len(all_nodes)} Logic Nodes & {len(registry_map)} symbols via {provider_label}...",
            level="info",
            progress=82,
        )

        digest_lines = ["=== SYMBOL TABLE ==="]
        for s in registry_map.values():
            digest_lines.append(f"  {s['symbol']} [{s['kind']}]: {s['meaning']}")

        if profile.is_academic:
            if profile.abstract_text:
                digest_lines.append("\n=== RESEARCH PAPER THESIS ANCHOR (ABSTRACT) ===")
                digest_lines.append(profile.abstract_text)
            digest_lines.append("\n=== EXTRACTED LOGIC NODES BY RESEARCH PAPER CHAPTER ARC ===")
            ordered_nodes = sorted(
                all_nodes,
                key=lambda x: (PAPER_ROLE_ORDER.get(x.get("paper_role", "other"), 5), x["chunk_index"]),
            )
            cur_pr = None
            for n in ordered_nodes:
                pr = n.get("paper_role") or "other"
                if pr != cur_pr:
                    cur_pr = pr
                    digest_lines.append(f"\n[{PAPER_ROLE_LABELS.get(pr, 'Body').upper()}]")
                sup_str = f" | supports_from: {n['support_ids']}" if n["support_ids"] else ""
                digest_lines.append(
                    f"  {n['node_id']} [{n['title']}] (Section: {n['section']}, Role: {n['role']}): "
                    f"{n['summary_claim']} | AST: {n['ast']}{sup_str}"
                )
            reduce_goal = (
                "Trace the research paper's logical arc from Problem/Gap (Introduction & Related Work) "
                "+ Proposed Mechanism (Methodology/Theory) + Empirical Confirmation (Experiments) "
                "- Caveats (Limitations) -> Final Conclusion. Synthesize symbol merges, cross-chapter logical links, "
                "any missing bridge/thesis synthesis nodes, the primary final_conclusion_node_id, and an executive_chain narrative. Return STRICT JSON."
            )
        else:
            digest_lines.append("\n=== EXTRACTED LOGIC NODES ACROSS ALL CHUNKS ===")
            for n in all_nodes:
                sup_str = f" | supports_from: {n['support_ids']}" if n["support_ids"] else ""
                digest_lines.append(
                    f"  {n['node_id']} [{n['title']}] (Chunk {n['chunk_index']}, Section: {n['section']}, Role: {n['role']}): "
                    f"{n['summary_claim']} | AST: {n['ast']}{sup_str}"
                )
            reduce_goal = (
                "Synthesize symbol merges, cross-chunk logical connections, any higher-level synthesis/bridge nodes, "
                "the primary final_conclusion_node_id, and a concise executive_chain narrative. Return STRICT JSON."
            )

        reduce_prompt = (
            f"Document Title: {extraction.title}\n"
            f"Total Chunks: {len(chunks)} | Total Extracted Logic Nodes: {len(all_nodes)}\n\n"
            + "\n".join(digest_lines)
            + f"\n\n{reduce_goal}"
        )

        t_red = time.monotonic()
        reduce_llm_calls += 1
        red_reply, red_meta = request_chat_completion(
            system_prompt=_REDUCE_SYSTEM_PROMPT,
            user_prompt=reduce_prompt,
            json_mode=True,
        )
        red_elapsed = time.monotonic() - t_red
        red_parsed = _extract_json_object(red_reply or "")

        if not red_parsed:
            _emit_progress(
                progress_cb,
                "reduce_warn",
                f"Global synthesis skipped after {red_elapsed:.1f}s ({red_meta.get('error') or 'non-JSON reply'}); continuing with local chunk graph.",
                level="warn",
                progress=88,
            )

        if red_parsed:
            merges_applied = 0
            synth_added = 0
            cross_edges_added = 0
            # 3a. Apply validated symbol merges across all nodes and internal premises
            sym_renames: Dict[str, str] = {}
            for merge in red_parsed.get("symbol_merges") or []:
                if not isinstance(merge, dict):
                    continue
                src_s = str(merge.get("from") or "").strip()
                dst_s = str(merge.get("to") or "").strip()
                if src_s and dst_s and src_s != dst_s and re.match(r"^[A-Za-z][A-Za-z0-9_]*$", src_s) and re.match(r"^[A-Za-z][A-Za-z0-9_]*$", dst_s):
                    sym_renames[src_s] = dst_s

            if sym_renames:
                merges_applied = len(sym_renames)
                for node in all_nodes:
                    nf = rename_formula_symbols(parse_formula(node["ast"]), sym_renames)
                    node["ast"] = nf.to_ast()
                    node["copi"] = nf.to_copi()
                    node["ascii"] = nf.to_ascii()
                    node["symbol"] = _primary_symbol_for_formula(nf)
                    for ip in node.get("internal_premises") or []:
                        ipf = rename_formula_symbols(parse_formula(ip["ast"]), sym_renames)
                        ip["ast"] = ipf.to_ast()
                        ip["copi"] = ipf.to_copi()
                        ip["ascii"] = ipf.to_ascii()
                for old_s in list(sym_renames.keys()):
                    registry_map.pop(old_s, None)

            # 3b. Add Tier-3 synthesis nodes (e.g., overarching thesis or implicit bridge)
            synth_local_map: Dict[str, str] = {}
            node_id_set = {n["node_id"] for n in all_nodes}
            for sn in red_parsed.get("synthesis_nodes") or []:
                if not isinstance(sn, dict):
                    continue
                gid = f"N{len(all_nodes) + 1}"
                slid = str(sn.get("local_id") or "").strip()
                if slid:
                    synth_local_map[slid] = gid
                role = str(sn.get("role") or "sub_conclusion").strip().lower()
                if role not in VALID_NODE_ROLES:
                    role = "sub_conclusion"
                s_raw_title = _extract_raw_text_field(sn, ("title", "name", "heading", "topic", "label"))
                s_raw_claim = _extract_raw_text_field(
                    sn,
                    ("summary_claim", "claim", "summary", "statement", "conclusion", "proposition", "text", "description"),
                )
                s_ast_raw = _extract_raw_text_field(sn, ("ast", "formula", "copi", "logic"))
                s_claim = _ensure_period(
                    s_raw_claim or _reconstruct_claim_from_ast(s_ast_raw, registry_map) or s_raw_title
                )
                if not s_claim:
                    continue
                sf, s_rep = validate_or_repair_ast(
                    s_ast_raw,
                    s_claim,
                    registry_obj,
                    nl_parser_fn,
                )
                if s_rep:
                    repaired_asts += 1
                _sync_formula_symbols_to_registry(sf, s_claim, registry_map)

                sup_ids: List[str] = []
                e_types: Dict[str, str] = {}
                for sup in sn.get("supports_from") or []:
                    if isinstance(sup, str):
                        src_r, rel, lbl = sup.strip(), "linked", ""
                    elif isinstance(sup, dict):
                        src_r = str(sup.get("source_id") or sup.get("source") or "").strip()
                        rel = str(sup.get("relation") or "linked").strip().lower()
                        lbl = str(sup.get("label") or "").strip()
                    else:
                        continue
                    res_id = synth_local_map.get(src_r) or (src_r if src_r in node_id_set else None)
                    if not res_id or res_id == gid:
                        continue
                    if rel not in VALID_EDGE_RELATIONS:
                        rel = "linked"
                    if res_id not in sup_ids:
                        sup_ids.append(res_id)
                    e_types[res_id] = rel
                    all_edges.append({
                        "id": f"E{len(all_edges) + 1}",
                        "source": res_id,
                        "target": gid,
                        "relation": rel,
                        "label": lbl or rel.replace("_", " "),
                        "on_critical_path": False,
                    })

                s_section = str(sn.get("section") or "Global Synthesis").strip()
                s_lbl = _build_node_labeling(
                    node_id=gid,
                    raw_title=str(sn.get("title") or ""),
                    summary_claim=s_claim,
                    source_excerpt=s_claim,
                    section=s_section,
                )
                node_id_set.add(gid)
                synth_added += 1
                all_nodes.append({
                    "node_id": gid,
                    "doc_id": doc_id,
                    "tier": 3,
                    "role": role,
                    "paper_role": "conclusion" if role == "final_conclusion" else ("discussion" if profile.is_academic else "other"),
                    "paper_role_label": (
                        "Conclusion" if role == "final_conclusion" else "Synthesis"
                    ) if profile.is_academic else "",
                    "title": s_lbl["title"],
                    "label": s_lbl["label"],
                    "short_label": s_lbl["short_label"],
                    "fragment_preview": s_lbl["fragment_preview"],
                    "fragment_initials": s_lbl["fragment_initials"],
                    "section": s_section,
                    "section_path": [extraction.title or "Document", s_section],
                    "chunk_index": len(chunks),
                    "source_blocks": [],
                    "source_pages": [],
                    "source_excerpt": "Synthesized across document sections.",
                    "summary_claim": s_claim,
                    "symbol": _primary_symbol_for_formula(sf),
                    "copi": sf.to_copi(),
                    "ast": sf.to_ast(),
                    "ascii": sf.to_ascii(),
                    "internal_premises": [],
                    "support_ids": sup_ids,
                    "edge_types": e_types,
                    "is_implicit_bridge": (role == "implicit_bridge"),
                    "on_critical_path": False,
                    "has_contradiction": False,
                    "local_verification": None,
                })

            # 3c. Add cross-chunk edges
            existing_edge_pairs = {(e["source"], e["target"]) for e in all_edges}
            node_by_id = {n["node_id"]: n for n in all_nodes}
            for ce in red_parsed.get("cross_chunk_edges") or []:
                if not isinstance(ce, dict):
                    continue
                src_raw = str(ce.get("source") or "").strip()
                tgt_raw = str(ce.get("target") or "").strip()
                src_id = synth_local_map.get(src_raw) or (src_raw if src_raw in node_by_id else None)
                tgt_id = synth_local_map.get(tgt_raw) or (tgt_raw if tgt_raw in node_by_id else None)
                if not src_id or not tgt_id or src_id == tgt_id:
                    continue
                if (src_id, tgt_id) in existing_edge_pairs:
                    continue
                rel = str(ce.get("relation") or "serial").strip().lower()
                if rel not in VALID_EDGE_RELATIONS:
                    rel = "serial"
                lbl = str(ce.get("label") or rel.replace("_", " ")).strip()
                existing_edge_pairs.add((src_id, tgt_id))
                cross_edges_added += 1
                all_edges.append({
                    "id": f"E{len(all_edges) + 1}",
                    "source": src_id,
                    "target": tgt_id,
                    "relation": rel,
                    "label": lbl,
                    "on_critical_path": False,
                })
                tgt_node = node_by_id[tgt_id]
                if src_id not in tgt_node["support_ids"]:
                    tgt_node["support_ids"].append(src_id)
                tgt_node["edge_types"][src_id] = rel

            # 3d. Final conclusion designation & narrative
            raw_final = str(red_parsed.get("final_conclusion_node_id") or "").strip()
            explicit_final_id = synth_local_map.get(raw_final) or (raw_final if raw_final in node_by_id else None)
            if explicit_final_id:
                node_by_id[explicit_final_id]["role"] = "final_conclusion"
                node_by_id[explicit_final_id]["tier"] = 3
            executive_chain = str(red_parsed.get("executive_chain") or "").strip()

            final_lbl = node_by_id[explicit_final_id]["short_label"] if explicit_final_id else "auto"
            _emit_progress(
                progress_cb,
                "reduce_done",
                f"Global synthesis done in {red_elapsed:.1f}s → {merges_applied} symbol merge(s), +{synth_added} synthesis node(s), +{cross_edges_added} cross-chunk link(s), final: {final_lbl}.",
                level="success",
                progress=88,
                elapsed_s=round(red_elapsed, 2),
            )

    # Merge any extra symbols registered via fallback deterministic parser
    for entry in registry_obj.to_list():
        if entry["symbol"] not in registry_map:
            registry_map[entry["symbol"]] = entry

    # Also build compatible legacy `arguments` & `layer2_statements` views from the hierarchy
    arguments, layer2_statements = _project_nodes_to_arguments(all_nodes)

    chunking_meta = {
        "chunk_count": len(chunks),
        "total_chars": extraction.char_count,
        "total_blocks": len(extraction.blocks),
        "max_chunk_chars": max_chunk_chars,
        "map_llm_calls": map_llm_calls,
        "reduce_llm_calls": reduce_llm_calls,
        "repaired_asts": repaired_asts,
        "filtered_noise_count": filtered_noise_total,
        "strategy": "chunked_map_reduce_llm",
    }

    if repaired_asts > 0:
        warnings.append(
            f"Auto-repaired {repaired_asts} malformed LLM AST formula(s) via deterministic Copi fallback."
        )

    return {
        "engine": f"llm({provider_meta.get('provider', 'llm')}:{provider_meta.get('model', '')})+map_reduce_copi_verified",
        "registry": list(registry_map.values()),
        "layer2_statements": layer2_statements,
        "arguments": arguments,
        "raw_nodes": all_nodes,
        "raw_edges": all_edges,
        "executive_chain": executive_chain,
        "explicit_final_id": explicit_final_id,
        "chunking": chunking_meta,
        "academic_profile": profile.to_dict(),
        "warnings": warnings,
    }


def _project_nodes_to_arguments(
    nodes: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Projects hierarchical LogicNodes into the flat `arguments` & `layer2_statements`
    structures expected by the Truth Tables, 19-Rule Proofs, and Export tabs.
    """
    node_by_id = {n["node_id"]: n for n in nodes}
    arguments: List[Dict[str, Any]] = []
    layer2_statements: List[Dict[str, Any]] = []
    stmt_counter = 0
    node_to_arg_id: Dict[str, int] = {}

    for node in nodes:
        prems: List[Dict[str, Any]] = []
        chained_from: List[int] = []
        seen_asts: Set[str] = set()

        # Supporting upstream nodes become premises (with chaining lineage)
        for sid in node.get("support_ids") or []:
            rel = (node.get("edge_types") or {}).get(sid, "serial")
            if rel in ("rebuts", "contradicts"):
                continue
            src = node_by_id.get(sid)
            if not src or src["ast"] in seen_asts:
                continue
            seen_asts.add(src["ast"])
            stmt_counter += 1
            p_entry = {
                "id": stmt_counter,
                "raw_text": src.get("source_excerpt") or src["summary_claim"],
                "simplified_text": src["summary_claim"],
                "role": "premise",
                "copi": src["copi"],
                "ast": src["ast"],
                "ascii": src["ascii"],
                "source_node_id": sid,
                "source_node_label": src.get("short_label") or sid,
                "concept_label": src.get("label") or sid,
                "fragment_preview": src.get("fragment_preview") or "",
            }
            if sid in node_to_arg_id:
                p_entry["chained_from_argument"] = node_to_arg_id[sid]
                if node_to_arg_id[sid] not in chained_from:
                    chained_from.append(node_to_arg_id[sid])
            prems.append(p_entry)
            layer2_statements.append(p_entry)

        # Internal premises of this concept block
        for ip in node.get("internal_premises") or []:
            if ip["ast"] in seen_asts:
                continue
            seen_asts.add(ip["ast"])
            stmt_counter += 1
            p_entry = {
                "id": stmt_counter,
                "raw_text": ip.get("raw_text") or ip["simplified_text"],
                "simplified_text": ip["simplified_text"],
                "role": "premise",
                "copi": ip["copi"],
                "ast": ip["ast"],
                "ascii": ip["ascii"],
                "is_implicit": bool(ip.get("is_implicit", False)),
            }
            prems.append(p_entry)
            layer2_statements.append(p_entry)

        # Only emit a full argument entry if this node derives a conclusion from >=1 premise
        if prems:
            stmt_counter += 1
            conc_entry = {
                "id": stmt_counter,
                "raw_text": node.get("source_excerpt") or node["summary_claim"],
                "simplified_text": node["summary_claim"],
                "role": "conclusion",
                "copi": node["copi"],
                "ast": node["ast"],
                "ascii": node["ascii"],
                "node_id": node["node_id"],
            }
            layer2_statements.append(conc_entry)
            arg_id = len(arguments) + 1
            node_to_arg_id[node["node_id"]] = arg_id
            arguments.append({
                "argument_id": arg_id,
                "node_id": node["node_id"],
                "title": node.get("label") or f"{node['node_id']} · {node['title']}",
                "concept_title": node["title"],
                "concept_label": node.get("label") or node["node_id"],
                "section": node.get("section") or "Main",
                "fragment_preview": node.get("fragment_preview") or "",
                "fragment_initials": node.get("fragment_initials") or "",
                "premises": prems,
                "conclusion": conc_entry,
                "chained_from_arguments": chained_from,
                "is_final_conclusion": node["role"] == "final_conclusion",
            })
        else:
            stmt_counter += 1
            layer2_statements.append({
                "id": stmt_counter,
                "raw_text": node.get("source_excerpt") or node["summary_claim"],
                "simplified_text": node["summary_claim"],
                "role": "premise",
                "copi": node["copi"],
                "ast": node["ast"],
                "ascii": node["ascii"],
                "node_id": node["node_id"],
            })

    # If no derived arguments at all (only isolated foundation nodes), group into 1 summary argument
    if not arguments and nodes:
        prems = [
            {
                "id": i + 1,
                "raw_text": n.get("source_excerpt") or n["summary_claim"],
                "simplified_text": n["summary_claim"],
                "role": "premise",
                "copi": n["copi"],
                "ast": n["ast"],
                "ascii": n["ascii"],
            }
            for i, n in enumerate(nodes)
        ]
        arguments.append({
            "argument_id": 1,
            "title": "Extracted Concept Premises",
            "premises": prems,
            "conclusion": None,
            "chained_from_arguments": [],
            "is_final_conclusion": False,
        })

    return arguments, layer2_statements


# =============================================================================
# 4. Deterministic Hierarchy Builder (100% Offline Concept-Block Graph)
# =============================================================================

def build_deterministic_hierarchy(
    extraction: DocumentExtraction,
    arguments: List[Dict[str, Any]],
    max_chunk_chars: int = 5500,
    doc_id: str = "doc_1",
    academic_profile: Optional[AcademicProfile] = None,
) -> Dict[str, Any]:
    """
    Constructs a hierarchical LogicNode DAG from the deterministic extractor's
    arguments and blocks so deterministic mode produces the exact same rich
    hierarchical schema as chunked LLM map-reduce mode.
    """
    profile = academic_profile or analyze_academic_structure(extraction)
    block_lookup = {b.index: b for b in extraction.blocks}
    chunks = chunk_document_blocks(extraction, max_chunk_chars=max_chunk_chars, academic_profile=profile)
    block_to_chunk: Dict[int, int] = {}
    for ch in chunks:
        for b in ch.blocks:
            if b.index not in ch.overlap_block_indices or b.index not in block_to_chunk:
                block_to_chunk[b.index] = ch.chunk_index

    nodes: List[Dict[str, Any]] = []
    edges: List[Dict[str, Any]] = []
    arg_to_node_id: Dict[int, str] = {}
    ast_to_node_id: Dict[str, str] = {}

    concluding_count = sum(1 for a in arguments if a.get("conclusion"))

    for arg in arguments:
        arg_id = arg["argument_id"]
        prems = arg.get("premises") or []
        conc = arg.get("conclusion")
        is_final = bool(arg.get("is_final_conclusion"))

        # Separate chained premises (from earlier conclusions) vs. local block premises
        support_ids: List[str] = []
        edge_types: Dict[str, str] = {}
        internal_premises: List[Dict[str, Any]] = []
        source_blocks: List[int] = []

        for p_idx, p in enumerate(prems, start=1):
            bidx = p.get("block_index")
            if isinstance(bidx, int) and bidx not in source_blocks:
                source_blocks.append(bidx)

            chained_arg = p.get("chained_from_argument")
            chained_nid = arg_to_node_id.get(chained_arg) if chained_arg else None
            chained_matches_conc = (
                chained_nid is not None
                and ast_to_node_id.get(p["ast"]) == chained_nid
            )
            if chained_matches_conc:
                src_nid = chained_nid
                if src_nid not in support_ids:
                    support_ids.append(src_nid)
                    edge_types[src_nid] = "serial" if len(prems) <= 2 else "linked"
            elif p["ast"] in ast_to_node_id:
                src_nid = ast_to_node_id[p["ast"]]
                if src_nid not in support_ids:
                    support_ids.append(src_nid)
                    edge_types[src_nid] = "linked"
            else:
                internal_premises.append({
                    "id": f"P{p_idx}",
                    "raw_text": p.get("raw_text") or p["simplified_text"],
                    "simplified_text": p["simplified_text"],
                    "copi": p["copi"],
                    "ast": p["ast"],
                    "ascii": p["ascii"],
                    "is_implicit": False,
                })

        if conc:
            if isinstance(conc.get("block_index"), int) and conc["block_index"] not in source_blocks:
                source_blocks.append(conc["block_index"])
            gid = f"N{len(nodes) + 1}"
            # Prefix internal premise IDs with node ID
            for ip_i, ip in enumerate(internal_premises, start=1):
                ip["id"] = f"{gid}.P{ip_i}"

            # Also emit foundation premise nodes when multiple arguments exist and an argument
            # has standalone local premises, OR keep them cleanly encapsulated inside the Concept Block!
            role = (
                "final_conclusion"
                if is_final
                else ("sub_conclusion" if concluding_count > 1 else "concept_block")
            )
            tier = 3 if role == "final_conclusion" else 2
            section = conc.get("section") or (prems[0].get("section") if prems else "Main") or "Main"
            excerpt, pages = _node_excerpt_from_blocks(
                source_blocks, block_lookup, fallback=conc["simplified_text"]
            )
            c_f = parse_formula(conc["ast"])
            ch_idx = block_to_chunk.get(source_blocks[0], 1) if source_blocks else 1

            # Build readable title, mnemonic initials & paragraph lead fragment
            lbl_info = _build_node_labeling(
                node_id=gid,
                raw_title=conc["simplified_text"].rstrip("."),
                summary_claim=conc["simplified_text"],
                source_excerpt=excerpt,
                section=section,
            )

            node_pr = (
                profile.block_roles.get(source_blocks[0], "other")
                if profile.is_academic and source_blocks
                else "other"
            )
            nodes.append({
                "node_id": gid,
                "doc_id": doc_id,
                "tier": tier,
                "role": role,
                "paper_role": node_pr,
                "paper_role_label": PAPER_ROLE_LABELS.get(node_pr, "Body") if profile.is_academic else "",
                "title": lbl_info["title"],
                "label": lbl_info["label"],
                "short_label": lbl_info["short_label"],
                "fragment_preview": lbl_info["fragment_preview"],
                "fragment_initials": lbl_info["fragment_initials"],
                "section": section,
                "section_path": [extraction.title or "Document", section] if section != "Main" else [extraction.title or "Document"],
                "chunk_index": ch_idx,
                "source_blocks": source_blocks,
                "source_pages": pages,
                "source_excerpt": excerpt,
                "summary_claim": conc["simplified_text"],
                "symbol": _primary_symbol_for_formula(c_f),
                "copi": conc["copi"],
                "ast": conc["ast"],
                "ascii": conc["ascii"],
                "internal_premises": internal_premises,
                "support_ids": support_ids,
                "edge_types": edge_types,
                "is_implicit_bridge": False,
                "on_critical_path": False,
                "has_contradiction": False,
                "local_verification": None,
            })
            arg_to_node_id[arg_id] = gid
            ast_to_node_id[conc["ast"]] = gid

            for sid in support_ids:
                rel = edge_types.get(sid, "serial")
                edges.append({
                    "id": f"E{len(edges) + 1}",
                    "source": sid,
                    "target": gid,
                    "relation": rel,
                    "label": "chains sub-conclusion" if rel == "serial" else "linked support",
                    "on_critical_path": False,
                })
        else:
            # Premise-only group -> foundation premise nodes
            for p in prems:
                gid = f"N{len(nodes) + 1}"
                sb = [p["block_index"]] if isinstance(p.get("block_index"), int) else []
                excerpt, pages = _node_excerpt_from_blocks(sb, block_lookup, fallback=p["simplified_text"])
                pf = parse_formula(p["ast"])
                sec = p.get("section") or "Main"
                p_lbl = _build_node_labeling(
                    node_id=gid,
                    raw_title=p["simplified_text"].rstrip("."),
                    summary_claim=p["simplified_text"],
                    source_excerpt=excerpt,
                    section=sec,
                )
                p_pr = (
                    profile.block_roles.get(sb[0], "other")
                    if profile.is_academic and sb
                    else "other"
                )
                nodes.append({
                    "node_id": gid,
                    "doc_id": doc_id,
                    "tier": 1,
                    "role": "foundation_premise",
                    "paper_role": p_pr,
                    "paper_role_label": PAPER_ROLE_LABELS.get(p_pr, "Body") if profile.is_academic else "",
                    "title": p_lbl["title"],
                    "label": p_lbl["label"],
                    "short_label": p_lbl["short_label"],
                    "fragment_preview": p_lbl["fragment_preview"],
                    "fragment_initials": p_lbl["fragment_initials"],
                    "section": sec,
                    "section_path": [extraction.title or "Document", sec] if sec != "Main" else [extraction.title or "Document"],
                    "chunk_index": block_to_chunk.get(sb[0], 1) if sb else 1,
                    "source_blocks": sb,
                    "source_pages": pages,
                    "source_excerpt": excerpt,
                    "summary_claim": p["simplified_text"],
                    "symbol": _primary_symbol_for_formula(pf),
                    "copi": p["copi"],
                    "ast": p["ast"],
                    "ascii": p["ascii"],
                    "internal_premises": [],
                    "support_ids": [],
                    "edge_types": {},
                    "is_implicit_bridge": False,
                    "on_critical_path": False,
                    "has_contradiction": False,
                    "local_verification": None,
                })
                ast_to_node_id[p["ast"]] = gid

    return {
        "raw_nodes": nodes,
        "raw_edges": edges,
        "executive_chain": "",
        "explicit_final_id": None,
        "academic_profile": profile.to_dict(),
        "chunking": {
            "chunk_count": len(chunks) or 1,
            "total_chars": extraction.char_count,
            "total_blocks": len(extraction.blocks),
            "max_chunk_chars": max_chunk_chars,
            "map_llm_calls": 0,
            "reduce_llm_calls": 0,
            "repaired_asts": 0,
            "filtered_noise_count": 0,
            "strategy": "deterministic_concept_blocks",
        },
    }


# =============================================================================
# 5. Pass 4: Compositional Verification, Depth Topology & Global SAT Audit
# =============================================================================

def verify_and_finalize_hierarchy(
    nodes: List[Dict[str, Any]],
    edges: List[Dict[str, Any]],
    chunking_meta: Dict[str, Any],
    executive_chain: str = "",
    explicit_final_id: Optional[str] = None,
    include_truth_table: bool = True,
    include_proof: bool = True,
    progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
    academic_profile_dict: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Finalizes the hierarchical DAG:
    1. Computes topological reasoning depth per node & detects any cycles.
    2. Identifies Final Conclusion(s) and traces the Critical Path spine.
    3. Runs Compositional Local Verification (Truth Table + Lemma-citing Copi Proof)
       for every derived LogicNode.
    4. Runs Macro Chain Verification (sub-conclusions/lemmas -> final conclusion).
    5. Runs Document-Wide SymPy SAT Audit (contradiction core + minimal supporting premises).
    6. Builds Section Outline Tree and Executive Chain summary.
    """
    t_verif = time.monotonic()
    _emit_progress(
        progress_cb,
        "verify_start",
        f"Verifying {len(nodes)} Concept-Block Logic Node(s) (Copi 19-Rule + CP/IP) & running Global SAT Audit...",
        level="info",
        progress=91,
    )
    node_by_id = {n["node_id"]: n for n in nodes}

    # Build adjacency maps (support edges only for reasoning depth)
    incoming_support: Dict[str, List[str]] = {n["node_id"]: [] for n in nodes}
    outgoing_support: Dict[str, List[str]] = {n["node_id"]: [] for n in nodes}

    for e in edges:
        src, tgt, rel = e["source"], e["target"], e["relation"]
        if src not in node_by_id or tgt not in node_by_id or src == tgt:
            continue
        if rel not in ("rebuts", "contradicts"):
            if src not in incoming_support[tgt]:
                incoming_support[tgt].append(src)
            if tgt not in outgoing_support[src]:
                outgoing_support[src].append(tgt)

    # Topological depth computation (Kahn's algorithm; detects cycles defensively)
    in_deg = {nid: len(srcs) for nid, srcs in incoming_support.items()}
    depth: Dict[str, int] = {nid: 0 for nid in node_by_id}
    q = deque([nid for nid, d in in_deg.items() if d == 0])
    visited_order: List[str] = []

    while q:
        cur = q.popleft()
        visited_order.append(cur)
        for nxt in outgoing_support[cur]:
            depth[nxt] = max(depth[nxt], depth[cur] + 1)
            in_deg[nxt] -= 1
            if in_deg[nxt] == 0:
                q.append(nxt)

    cycle_detected = len(visited_order) < len(nodes)
    for n in nodes:
        nid = n["node_id"]
        n["depth"] = depth.get(nid, 0)
        # Upgrade tier cleanly based on depth & role
        if n["role"] == "final_conclusion":
            n["tier"] = 3
        elif n["depth"] >= 2:
            n["tier"] = max(2, n.get("tier", 2))
        elif n["internal_premises"] or incoming_support[nid]:
            n["tier"] = max(2, n.get("tier", 2))
        else:
            n["tier"] = 1

    # Identify Final Conclusion node(s)
    final_ids: List[str] = []
    if explicit_final_id and explicit_final_id in node_by_id:
        final_ids = [explicit_final_id]
    else:
        tagged_finals = [n["node_id"] for n in nodes if n["role"] == "final_conclusion"]
        if tagged_finals:
            final_ids = tagged_finals
        elif nodes:
            # Pick sink node(s) with highest reasoning depth
            sinks = [n for n in nodes if not outgoing_support[n["node_id"]] and n["role"] not in ("counter_premise", "rebuttal")]
            candidates = sinks or nodes
            max_d = max(n["depth"] for n in candidates)
            deepest = [n for n in candidates if n["depth"] == max_d]
            chosen = deepest[-1]
            chosen["role"] = "final_conclusion"
            chosen["tier"] = 3
            final_ids = [chosen["node_id"]]

    # Trace Critical Path backward from Final Conclusion(s)
    critical_set: Set[str] = set()
    walk = deque(final_ids)
    while walk:
        cur = walk.popleft()
        if cur in critical_set:
            continue
        critical_set.add(cur)
        for src in incoming_support.get(cur, []):
            if src not in critical_set:
                walk.append(src)

    for n in nodes:
        n["on_critical_path"] = n["node_id"] in critical_set
    for e in edges:
        e["on_critical_path"] = (
            e["source"] in critical_set
            and e["target"] in critical_set
            and e["relation"] not in ("rebuts", "contradicts")
        )

    critical_path_ids = [
        n["node_id"]
        for n in sorted(
            [node_by_id[nid] for nid in critical_set],
            key=lambda x: (x["depth"], int(x["node_id"][1:]) if x["node_id"][1:].isdigit() else 9999),
        )
    ]

    # -------------------------------------------------------------------------
    # Local Compositional Verification per LogicNode (Lemma-Encapsulated)
    # -------------------------------------------------------------------------
    verified_count = 0
    invalid_or_gap_count = 0
    implicit_bridge_count = 0

    for node in nodes:
        nid = node["node_id"]
        if node.get("is_implicit_bridge") or any(ip.get("is_implicit") for ip in node.get("internal_premises") or []):
            implicit_bridge_count += 1

        local_prem_asts: List[str] = []
        lemma_labels: Dict[str, str] = {}
        used_lemmas: List[str] = []
        seen_local: Set[str] = set()

        for sid in incoming_support.get(nid, []):
            src_node = node_by_id[sid]
            s_ast = src_node["ast"]
            if s_ast not in seen_local:
                seen_local.add(s_ast)
                local_prem_asts.append(s_ast)
                lemma_labels[s_ast] = f"Lemma {src_node.get('short_label') or sid}"
                used_lemmas.append(sid)

        for ip in node.get("internal_premises") or []:
            if ip["ast"] not in seen_local:
                seen_local.add(ip["ast"])
                local_prem_asts.append(ip["ast"])
                if ip.get("is_implicit"):
                    lemma_labels[ip["ast"]] = "Implicit Bridge"

        if not local_prem_asts:
            node["local_verification"] = {
                "verdict": "IMPLICIT_BRIDGE" if node.get("is_implicit_bridge") else "FOUNDATION",
                "used_lemmas": [],
                "truth_table": None,
                "proof": None,
                "explanation": (
                    "Inferred enthymeme / bridging premise."
                    if node.get("is_implicit_bridge")
                    else "Base foundation premise (no upstream derivation required)."
                ),
            }
            continue

        tt = None
        proof = None
        if include_truth_table:
            try:
                tt = build_truth_table(local_prem_asts, node["ast"])
            except Exception as exc:
                tt = {"valid": False, "verdict": "ERROR", "explanation": str(exc)}
        if include_proof:
            try:
                proof = derive_copi_proof(
                    local_prem_asts,
                    node["ast"],
                    lemma_labels=lemma_labels,
                    allow_cp_ip=True,
                )
            except Exception as exc:
                proof = {"proved": False, "steps": [], "message": str(exc)}

        is_valid = bool(tt and tt.get("valid")) if tt is not None else bool(proof and proof.get("proved"))
        verdict = "VALID" if is_valid else "GAP_OR_INVALID"
        if is_valid:
            verified_count += 1
        else:
            invalid_or_gap_count += 1

        node["local_verification"] = {
            "verdict": verdict,
            "used_lemmas": used_lemmas,
            "truth_table": tt,
            "proof": proof,
            "explanation": (tt.get("explanation") if tt else (proof.get("message") if proof else "")),
        }

    # -------------------------------------------------------------------------
    # Macro Chain Verification (Sub-Conclusions/Lemmas -> Final Conclusion)
    # -------------------------------------------------------------------------
    macro_verification = None
    primary_final_node = node_by_id[final_ids[-1]] if final_ids else None
    if primary_final_node and len(critical_path_ids) >= 2:
        # Use direct parents of the final conclusion (or all non-final critical nodes if shallow)
        direct_parents = incoming_support.get(primary_final_node["node_id"], [])
        macro_prems: List[str] = []
        macro_lemmas: Dict[str, str] = {}
        seen_m: Set[str] = set()

        for pid in direct_parents:
            pnode = node_by_id[pid]
            if pnode["ast"] not in seen_m:
                seen_m.add(pnode["ast"])
                macro_prems.append(pnode["ast"])
                macro_lemmas[pnode["ast"]] = f"Lemma {pnode.get('short_label') or pid}"
        for ip in primary_final_node.get("internal_premises") or []:
            if ip["ast"] not in seen_m:
                seen_m.add(ip["ast"])
                macro_prems.append(ip["ast"])
                if ip.get("is_implicit"):
                    macro_lemmas[ip["ast"]] = "Implicit Bridge"

        if macro_prems:
            m_tt = build_truth_table(macro_prems, primary_final_node["ast"]) if include_truth_table else None
            m_proof = (
                derive_copi_proof(
                    macro_prems,
                    primary_final_node["ast"],
                    lemma_labels=macro_lemmas,
                    allow_cp_ip=True,
                )
                if include_proof
                else None
            )
            macro_verification = {
                "final_node_id": primary_final_node["node_id"],
                "final_claim": primary_final_node["summary_claim"],
                "lemma_ids": direct_parents,
                "truth_table": m_tt,
                "proof": m_proof,
            }

    # -------------------------------------------------------------------------
    # Global SAT Consistency & Minimal Core Audit across all Base Premises
    # -------------------------------------------------------------------------
    # Nodes whose local derivation is VALID are entailed lemmas (not independent base premises).
    # Foundation premises, implicit bridges, and un-derived concept assertions (excluding final conclusions)
    # plus non-derived internal premises form the document's logical base.
    locally_entailed_asts = {
        n["ast"]
        for n in nodes
        if (n.get("local_verification") or {}).get("verdict") == "VALID"
    }
    labeled_base_premises: List[Tuple[str, str]] = []
    seen_base_ast: Set[str] = set()

    for n in nodes:
        lv_verdict = (n.get("local_verification") or {}).get("verdict")
        is_final_node = (n["role"] == "final_conclusion") or (n["node_id"] in final_ids)
        if not is_final_node and lv_verdict != "VALID":
            if n["ast"] not in seen_base_ast:
                seen_base_ast.add(n["ast"])
                labeled_base_premises.append((n["node_id"], n["ast"]))
        for ip in n.get("internal_premises") or []:
            if ip["ast"] not in locally_entailed_asts and ip["ast"] not in seen_base_ast:
                seen_base_ast.add(ip["ast"])
                labeled_base_premises.append((ip["id"], ip["ast"]))

    final_conc_ast = primary_final_node["ast"] if primary_final_node else None
    global_audit = audit_global_consistency_and_core(labeled_base_premises, final_conc_ast)

    # Mark any nodes involved in SAT contradiction core
    conflict_node_ids: Set[str] = set()
    for cid in global_audit.get("conflict_core_ids") or []:
        root_nid = cid.split(".")[0]
        if root_nid in node_by_id:
            node_by_id[root_nid]["has_contradiction"] = True
            conflict_node_ids.add(root_nid)

    # Also detect direct pairwise AST contradictions (X vs ~X) across nodes
    existing_pairs = {(e["source"], e["target"]) for e in edges}
    for i, ni in enumerate(nodes):
        fi = parse_formula(ni["ast"])
        for nj in nodes[i + 1 :]:
            fj = parse_formula(nj["ast"])
            is_neg_pair = (isinstance(fi, Not) and fi.operand == fj) or (isinstance(fj, Not) and fj.operand == fi)
            if is_neg_pair and (ni["node_id"], nj["node_id"]) not in existing_pairs and (nj["node_id"], ni["node_id"]) not in existing_pairs:
                ni["has_contradiction"] = True
                nj["has_contradiction"] = True
                edges.append({
                    "id": f"E{len(edges) + 1}",
                    "source": ni["node_id"],
                    "target": nj["node_id"],
                    "relation": "contradicts",
                    "label": "direct contradiction",
                    "on_critical_path": False,
                })
                existing_pairs.add((ni["node_id"], nj["node_id"]))

    # Build Section Outline Tree
    sections_map: Dict[str, Dict[str, Any]] = {}
    sections_list: List[Dict[str, Any]] = []
    for n in nodes:
        sec = n.get("section") or "Main"
        if sec not in sections_map:
            entry = {
                "section": sec,
                "node_ids": [],
                "sub_conclusion_ids": [],
            }
            sections_map[sec] = entry
            sections_list.append(entry)
        sections_map[sec]["node_ids"].append(n["node_id"])
        if n["role"] in ("sub_conclusion", "final_conclusion"):
            sections_map[sec]["sub_conclusion_ids"].append(n["node_id"])

    # Auto-generate concise executive chain narrative if not supplied by LLM Reduce
    if not executive_chain and critical_path_ids:
        spine_parts = [
            f"[{node_by_id[nid].get('short_label') or nid}] {node_by_id[nid]['summary_claim'].rstrip('.')}"
            for nid in critical_path_ids
        ]
        executive_chain = " → ".join(spine_parts) + "."

    # Tag potential non-proposition artifacts (section headings, captions, short label stubs)
    for n in nodes:
        n["artifact_warning"] = detect_artifact_like_claim(
            n.get("summary_claim") or "",
            section=n.get("section") or "",
        )
        for ip in n.get("internal_premises") or []:
            ip["artifact_warning"] = detect_artifact_like_claim(
                ip.get("simplified_text") or "",
                section=n.get("section") or "",
            )

    max_depth = max((n["depth"] for n in nodes), default=0)
    verif_elapsed = time.monotonic() - t_verif
    _emit_progress(
        progress_cb,
        "verify_done",
        f"Verification complete in {verif_elapsed:.2f}s → {verified_count} valid lemma(s), {implicit_bridge_count} bridge(s), Global SAT: {global_audit.get('verdict', 'N/A')}.",
        level="success" if global_audit.get("consistent", True) else "warn",
        progress=99,
        elapsed_s=round(verif_elapsed, 2),
    )

    return {
        "nodes": nodes,
        "edges": edges,
        "sections": sections_list,
        "final_conclusion_ids": final_ids,
        "critical_path_ids": critical_path_ids,
        "executive_chain": executive_chain,
        "macro_verification": macro_verification,
        "global_audit": global_audit,
        "chunking": chunking_meta,
        "academic_profile": academic_profile_dict or {"is_academic": False, "is_arxiv": False},
        "metrics": {
            "node_count": len(nodes),
            "edge_count": len(edges),
            "sub_conclusion_count": sum(1 for n in nodes if n["role"] == "sub_conclusion"),
            "final_conclusion_count": len(final_ids),
            "verified_nodes": verified_count,
            "gap_or_invalid_nodes": invalid_or_gap_count,
            "implicit_bridges": implicit_bridge_count,
            "contradiction_nodes": sum(1 for n in nodes if n.get("has_contradiction")),
            "max_chain_depth": max_depth,
            "cycle_detected": cycle_detected,
        },
    }


# =============================================================================
# 6. Macro Chain Output Formatters (Executive Granularity Views)
# =============================================================================

def format_macro_premises_text(hierarchy: Dict[str, Any]) -> str:
    """
    Formats a clean Macro-level executive view of the reasoning hierarchy:
    Section -> Concept-Block Sub-Conclusions -> Final Conclusion.
    Includes each block's readable title, mnemonic tag, and leading source fragment.
    """
    nodes = hierarchy.get("nodes") or []
    if not nodes:
        return ""
    node_by_id = {n["node_id"]: n for n in nodes}

    lines: List[str] = []
    if hierarchy.get("executive_chain"):
        lines.append("=== CHAIN OF THOUGHT SUMMARY ===")
        lines.append(hierarchy["executive_chain"])
        lines.append("")

    current_sec = None
    for n in nodes:
        sec = n.get("section") or "Main"
        if sec != current_sec:
            current_sec = sec
            lines.append(f"--- Section: {sec} ---")
        role_tag = n["role"].upper().replace("_", " ")
        verdict = (n.get("local_verification") or {}).get("verdict") or ""
        v_tag = f" [{verdict}]" if verdict else ""
        sup = n.get("support_ids") or []
        sup_labels = [node_by_id[sid].get("short_label", sid) if sid in node_by_id else sid for sid in sup]
        sup_tag = f" (from {', '.join(sup_labels)})" if sup_labels else ""
        prefix = "Therefore, " if n["role"] == "final_conclusion" else ""
        claim = n["summary_claim"]
        if prefix and claim:
            claim = claim[0].lower() + claim[1:]
        node_lbl = n.get("label") or n["node_id"]
        initials = n.get("fragment_initials")
        init_tag = f" §{initials}" if initials else ""
        lines.append(f"[{node_lbl}{init_tag} • {role_tag}{v_tag}]{sup_tag}: {prefix}{claim}")
        frag = n.get("fragment_preview")
        if frag and frag.lower().rstrip(".…") != n["summary_claim"].lower().rstrip(".…"):
            lines.append(f"    ¶ \"{frag}\"")

    return "\n".join(lines).strip()


def format_macro_symbolic_views(
    registry: List[Dict[str, str]],
    hierarchy: Dict[str, Any],
) -> Dict[str, str]:
    """Produces macro Copi & AST views showing Concept-Block titles & Sub-Conclusion spine."""
    nodes = hierarchy.get("nodes") or []
    node_by_id = {n["node_id"]: n for n in nodes}
    legend = ["=== ENTITY & SYMBOL LEGEND (Document-Wide Consistent) ==="]
    for e in registry:
        legend.append(f"  {e['symbol']:<8} [{e['kind']:<11}] : {e['meaning']}")

    copi_lines = list(legend) + ["\n=== MACRO CONCEPT-BLOCK CHAIN (COPI) ==="]
    ast_lines = list(legend) + ["\n=== MACRO CONCEPT-BLOCK CHAIN (AST) ==="]

    for n in nodes:
        sup = n.get("support_ids") or []
        sup_labels = [node_by_id[sid].get("short_label", sid) if sid in node_by_id else sid for sid in sup]
        sup_note = f"  <= [{', '.join(sup_labels)}]" if sup_labels else ""
        marker = "∴ " if n["role"] == "final_conclusion" else "  "
        node_lbl = n.get("label") or n["node_id"]
        copi_lines.append(
            f"{marker}{node_lbl} ({n['role']}): {n['copi']}{sup_note}"
        )
        ast_lines.append(
            f"  (NODE {n['node_id']} :title \"{n.get('title', n['node_id'])}\" :{n['role']} {n['ast']}{(' :from (' + ' '.join(sup) + ')') if sup else ''})"
        )

    return {
        "macro_copi": "\n".join(copi_lines),
        "macro_ast": "\n".join(ast_lines),
    }


# =============================================================================
# 7. Artifact Detection & Human-in-the-Loop Logic Reformulation
# =============================================================================

_ARTIFACT_CAPTION_RE = re.compile(
    r"^(?:fig(?:ure)?|table|tab|listing|algorithm|prompt|eq(?:uation)?|section|sec|chapter|appendix|part)\s*[0-9A-Za-z.\-]*\s*[:.\-]",
    re.IGNORECASE,
)
_ARTIFACT_NUMBERED_HEADING_RE = re.compile(
    r"^(?:\d+(?:\.\d+)*\.?|[IVX]+\.|[A-Z]\.\d*)\s+[A-Za-z][A-Za-z0-9\s\-:/()]{1,70}$"
)
_VERB_HINT_RE = re.compile(
    r"(?<!-)\b(?:is|are|was|were|be|been|has|have|had|can|could|will|would|shall|should|may|might|must|"
    r"do|does|did|implies|entails|causes|leads|reduces|increases|improves|shows|proves|demonstrates|"
    r"requires|needs|uses|enables|prevents|eliminates|produces|yields|exceeds|triggers|mandates|"
    r"authorizes|provides|achieves|outperforms|fails|lacks|depends|supports|maintains|preserves|"
    r"spends|returns|follows|indexes|cuts|runs|works|exists|holds|equals|contains)\b",
    re.IGNORECASE,
)


def detect_artifact_like_claim(text: str, section: str = "") -> Optional[str]:
    """
    Heuristically flags statements that look like swept-up document artifacts
    (section titles, figure/table labels, or verbless noun-phrase headings) rather
    than true logical propositions. Never auto-deletes — used for UI badges and
    the one-click 'Auto-Uncheck Artifacts' curation action.
    """
    clean = re.sub(r"\s+", " ", (text or "").strip()).strip(". ")
    if not clean:
        return "Empty label"

    sec_clean = re.sub(r"\s+", " ", (section or "").strip()).strip(". ")
    sec_no_num = re.sub(r"^(?:\d+(?:\.\d+)*\.?|[IVX]+\.)\s+", "", sec_clean).strip()
    if sec_clean and (clean.lower() == sec_clean.lower() or (sec_no_num and clean.lower() == sec_no_num.lower())):
        return "Matches section heading"

    words = clean.split()
    has_verb = bool(_VERB_HINT_RE.search(clean))

    if _ARTIFACT_CAPTION_RE.match(clean) and (len(words) <= 10 or not has_verb):
        return "Figure/table or section label"

    if _ARTIFACT_NUMBERED_HEADING_RE.match(clean) and len(words) <= 10 and not has_verb:
        return "Numbered section title"

    if len(words) <= 3 and not has_verb:
        return "Short label without predicate"

    # Title-Case multi-word heading without a finite verb (e.g. "Symbol-based Output Enrichment")
    if len(words) <= 7 and not has_verb:
        cap_ratio = sum(1 for w in words if w[0].isupper()) / max(1, len(words))
        if cap_ratio >= 0.65:
            return "Heading-style label"

    return None


def _prune_unused_registry_entries(
    registry: List[Dict[str, str]],
    active_nodes: List[Dict[str, Any]],
) -> List[Dict[str, str]]:
    """Keeps only symbol legend entries actively referenced in remaining node/premise ASTs."""
    used_props: Set[str] = set()
    used_preds: Set[str] = set()
    used_consts: Set[str] = set()

    formulas_to_scan: List[str] = []
    for n in active_nodes:
        if n.get("ast"):
            formulas_to_scan.append(n["ast"])
        for ip in n.get("internal_premises") or []:
            if ip.get("ast"):
                formulas_to_scan.append(ip["ast"])

    for ast_str in formulas_to_scan:
        try:
            f = parse_formula(ast_str)
            for atom in collect_atoms(f):
                if isinstance(atom, Prop):
                    used_props.add(atom.name)
                elif isinstance(atom, Pred):
                    used_preds.add(atom.predicate)
                    used_preds.add(f"{atom.predicate}(x)")
                    for a in atom.args:
                        used_consts.add(a)
        except Exception:
            continue

    if not used_props and not used_preds and not used_consts:
        return []

    kept: List[Dict[str, str]] = []
    for entry in registry:
        sym = str(entry.get("symbol") or "").strip()
        base_sym = sym.split("(")[0].strip()
        if sym in used_props or sym in used_preds or base_sym in used_preds or sym in used_consts:
            kept.append(entry)
    return kept


def reformulate_analysis(
    analysis: Dict[str, Any],
    excluded_node_ids: Sequence[str] = (),
    excluded_premise_ids: Sequence[str] = (),
    include_truth_table: bool = True,
    include_proof: bool = True,
) -> Dict[str, Any]:
    """
    Rebuilds and re-verifies the entire logical structure (Concept-Block DAG,
    Arguments, Copi Truth Tables, 19-Rule/CP/IP Proofs, Global SAT Audit,
    Symbol Registry, and Output 1/2 views) after the user unchecks artifact
    nodes, internal premises, or contradicting nodes — instantaneously and
    without re-running the LLM.
    """
    import copy
    from premise_factory.pipeline import _format_premises_text_output, _format_symbolic_output

    prior_curation = analysis.get("curation") or {}
    prior_hier = analysis.get("hierarchy") or {}

    original_nodes = copy.deepcopy(
        prior_curation.get("original_nodes") or prior_hier.get("nodes") or []
    )
    original_edges = copy.deepcopy(
        prior_curation.get("original_edges") or prior_hier.get("edges") or []
    )
    original_registry = copy.deepcopy(
        prior_curation.get("original_registry") or analysis.get("entity_registry") or []
    )

    excl_nodes = {str(x).strip() for x in (excluded_node_ids or []) if str(x).strip()}
    excl_prems = {str(x).strip() for x in (excluded_premise_ids or []) if str(x).strip()}

    # 1. Filter active nodes & active internal premises
    active_nodes: List[Dict[str, Any]] = []
    for orig in original_nodes:
        nid = orig["node_id"]
        if nid in excl_nodes:
            continue
        node_copy = copy.deepcopy(orig)
        node_copy["internal_premises"] = [
            ip for ip in (node_copy.get("internal_premises") or [])
            if ip.get("id") not in excl_prems
        ]
        node_copy["has_contradiction"] = False
        node_copy["on_critical_path"] = False
        node_copy["local_verification"] = None
        active_nodes.append(node_copy)

    active_id_set = {n["node_id"] for n in active_nodes}
    active_by_id = {n["node_id"]: n for n in active_nodes}

    # 2. Rebuild active edges & preserve transitive support chains across removed bridge nodes
    active_edges: List[Dict[str, Any]] = []
    edge_pairs: Set[Tuple[str, str]] = set()
    support_parents_orig: Dict[str, List[str]] = {}
    support_children_orig: Dict[str, List[str]] = {}

    for e in original_edges:
        src, tgt, rel = e["source"], e["target"], e.get("relation", "serial")
        if rel not in ("rebuts", "contradicts"):
            support_parents_orig.setdefault(tgt, []).append(src)
            support_children_orig.setdefault(src, []).append(tgt)
        if src in active_id_set and tgt in active_id_set and src != tgt and (src, tgt) not in edge_pairs:
            # Drop stale auto-detected contradiction edges; verify_and_finalize_hierarchy will re-detect real ones
            if rel == "contradicts" and e.get("label") == "direct contradiction":
                continue
            edge_pairs.add((src, tgt))
            active_edges.append({
                **copy.deepcopy(e),
                "id": f"E{len(active_edges) + 1}",
                "on_critical_path": False,
            })

    # Reconnect active ancestors -> active descendants across excluded intermediate nodes
    for removed_id in excl_nodes:
        # Walk up to nearest active ancestors & down to nearest active descendants
        ancestors: Set[str] = set()
        q_up = deque(support_parents_orig.get(removed_id, []))
        seen_up: Set[str] = {removed_id}
        while q_up:
            cur = q_up.popleft()
            if cur in seen_up:
                continue
            seen_up.add(cur)
            if cur in active_id_set:
                ancestors.add(cur)
            else:
                q_up.extend(support_parents_orig.get(cur, []))

        descendants: Set[str] = set()
        q_dn = deque(support_children_orig.get(removed_id, []))
        seen_dn: Set[str] = {removed_id}
        while q_dn:
            cur = q_dn.popleft()
            if cur in seen_dn:
                continue
            seen_dn.add(cur)
            if cur in active_id_set:
                descendants.add(cur)
            else:
                q_dn.extend(support_children_orig.get(cur, []))

        for anc in ancestors:
            for desc in descendants:
                if anc != desc and (anc, desc) not in edge_pairs:
                    edge_pairs.add((anc, desc))
                    active_edges.append({
                        "id": f"E{len(active_edges) + 1}",
                        "source": anc,
                        "target": desc,
                        "relation": "serial",
                        "label": f"bridged past {removed_id}",
                        "on_critical_path": False,
                    })

    # Sync support_ids & edge_types on each active node
    for n in active_nodes:
        n["support_ids"] = []
        n["edge_types"] = {}
    for e in active_edges:
        tgt_n = active_by_id.get(e["target"])
        if tgt_n and e["source"] not in tgt_n["support_ids"]:
            tgt_n["support_ids"].append(e["source"])
            tgt_n["edge_types"][e["source"]] = e["relation"]

    # 3. Prune unused symbols from the document registry
    active_registry = _prune_unused_registry_entries(original_registry, active_nodes)

    # 4. Re-run Pass 4 verification & Global SAT Audit on the curated active graph
    chunking_meta = copy.deepcopy(prior_hier.get("chunking") or {})
    academic_profile_dict = copy.deepcopy(prior_hier.get("academic_profile") or {"is_academic": False, "is_arxiv": False})

    # Pick explicit final if original final is still active
    prior_finals = [fid for fid in (prior_hier.get("final_conclusion_ids") or []) if fid in active_id_set]
    explicit_final = prior_finals[-1] if prior_finals else None

    new_hierarchy = verify_and_finalize_hierarchy(
        nodes=active_nodes,
        edges=active_edges,
        chunking_meta=chunking_meta,
        executive_chain="",
        explicit_final_id=explicit_final,
        include_truth_table=include_truth_table,
        include_proof=include_proof,
        academic_profile_dict=academic_profile_dict,
    )

    # 5. Re-project curated arguments, truth tables, proofs, and chained summary
    projected_args, layer2_statements = _project_nodes_to_arguments(new_hierarchy["nodes"])
    enriched_arguments: List[Dict[str, Any]] = []
    for arg in projected_args:
        clean_prems = arg.get("premises") or []
        clean_conc = arg.get("conclusion")
        tt = None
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
                    tt = build_truth_table(prem_asts, conc_ast)
                except Exception as exc:
                    tt = {"valid": False, "verdict": "ERROR", "explanation": str(exc)}
            if include_proof:
                try:
                    proof = derive_copi_proof(
                        prem_asts,
                        conc_ast,
                        lemma_labels=lemma_labels or None,
                        allow_cp_ip=True,
                    )
                except Exception as exc:
                    proof = {"proved": False, "steps": [], "message": str(exc)}
        enriched_arguments.append({
            **arg,
            "truth_table": tt,
            "proof": proof,
        })

    chained_summary = None
    concluding_args = [a for a in enriched_arguments if a.get("conclusion")]
    if len(concluding_args) > 1:
        final_arg = next((a for a in reversed(concluding_args) if a.get("is_final_conclusion")), concluding_args[-1])
        derived_asts = {a["conclusion"]["ast"] for a in concluding_args[:-1] if a.get("conclusion")}
        base_premises = []
        seen_bp: Set[str] = set()
        for a in enriched_arguments:
            for p in a["premises"]:
                if p["ast"] not in derived_asts and p["ast"] not in seen_bp:
                    seen_bp.add(p["ast"])
                    base_premises.append(p)
        if base_premises and final_arg.get("conclusion"):
            try:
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
                    "truth_table": build_truth_table(
                        [p["ast"] for p in base_premises],
                        final_arg["conclusion"]["ast"],
                    ) if include_truth_table else None,
                    "proof": derive_copi_proof(
                        [p["ast"] for p in base_premises],
                        final_arg["conclusion"]["ast"],
                        allow_cp_ip=True,
                    ) if include_proof else None,
                }
            except Exception:
                chained_summary = None

    premises_text = _format_premises_text_output(enriched_arguments)
    macro_premises_text = format_macro_premises_text(new_hierarchy)
    symbolic_views = _format_symbolic_output(active_registry, enriched_arguments)
    symbolic_views.update(format_macro_symbolic_views(active_registry, new_hierarchy))

    prior_layers = analysis.get("layers") or {}
    return {
        "status": "success",
        "engine": f"{analysis.get('engine', 'copi')} (curated)",
        "warnings": list(analysis.get("warnings") or []),
        "document": analysis.get("document") or {},
        "entity_registry": active_registry,
        "premises_text": premises_text,
        "premises_views": {
            "full": premises_text,
            "macro": macro_premises_text,
        },
        "symbolic_output": symbolic_views,
        "arguments": enriched_arguments,
        "chained_summary": chained_summary,
        "hierarchy": new_hierarchy,
        "curation": {
            "reformulated": True,
            "excluded_node_ids": sorted(excl_nodes),
            "excluded_premise_ids": sorted(excl_prems),
            "active_node_count": len(active_nodes),
            "total_extracted_node_count": len(original_nodes),
            "original_nodes": original_nodes,
            "original_edges": original_edges,
            "original_registry": original_registry,
        },
        "layers": {
            "layer1_block_count": prior_layers.get("layer1_block_count", 0),
            "layer2_statement_count": len(layer2_statements),
            "layer2_statements": layer2_statements,
            "layer3_argument_count": len(enriched_arguments),
            "layer3_symbol_count": len(active_registry),
            "hierarchy_node_count": len(new_hierarchy["nodes"]),
            "hierarchy_edge_count": len(new_hierarchy["edges"]),
            "chunk_count": new_hierarchy["chunking"].get("chunk_count", 1),
        },
    }
