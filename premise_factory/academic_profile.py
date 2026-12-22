# premise_factory/academic_profile.py
"""
Academic & ArXiv Paper Structural Profile Classifier.

Recognizes standard scientific / arXiv paper chapter architecture (IMRaD + Abstract,
Related Work, Methodology, Experiments, Discussion/Limitations, Conclusion) and
maps each chapter to its epistemological & logical role in Copi's argument hierarchy:

  - abstract      -> Executive Thesis Anchor (injected into every chunk's context)
  - introduction  -> Problem premises, gaps in prior work, research hypotheses
  - related_work  -> Contrastive baseline premises (compressed; not conflated with paper's thesis)
  - background    -> Preliminaries, formal definitions, axioms
  - methodology   -> Core proposed mechanism, algorithms, conditional rules (M ⊃ E)
  - theory        -> Formal theorems, lemmas, proofs
  - experiments   -> Empirical evidence & ablation sub-conclusions confirming claims
  - discussion    -> Interpretation, synthesis, implications
  - limitations   -> Scope boundaries, caveats, counter-premises / rebuttals
  - conclusion    -> Final synthesis & overarching Final Conclusion
  - skip          -> Acknowledgments, funding, references, ethics boilerplate, author contributions
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple

from premise_factory.text_extractor import DocumentExtraction, TextBlock

PAPER_ROLE_ORDER = {
    "abstract": 0,
    "introduction": 1,
    "background": 2,
    "related_work": 3,
    "methodology": 4,
    "theory": 4,
    "experiments": 5,
    "discussion": 6,
    "limitations": 7,
    "conclusion": 8,
    "appendix": 9,
    "other": 5,
    "skip": 99,
}

PAPER_ROLE_LABELS = {
    "abstract": "Abstract",
    "introduction": "Introduction",
    "background": "Background",
    "related_work": "Related Work",
    "methodology": "Methodology",
    "theory": "Theory / Proofs",
    "experiments": "Experiments",
    "discussion": "Discussion",
    "limitations": "Limitations",
    "conclusion": "Conclusion",
    "appendix": "Appendix",
    "other": "Body",
    "skip": "Auxiliary (Skipped)",
}

# Ordered (paper_role, regex) rules matched against normalized section headings
_SECTION_ROLE_RULES: List[Tuple[str, re.Pattern]] = [
    ("skip", re.compile(
        r"\b(acknowledg(?:e)?ments?|references|bibliography|funding|broader\s+impact|"
        r"ethics\s+statement|ethical\s+considerations|author\s+contributions?|"
        r"competing\s+interests?|conflict\s+of\s+interest|reproducibility\s+statement|"
        r"data\s+availability|code\s+availability|checklist|societal\s+impact)\b",
        re.IGNORECASE,
    )),
    ("abstract", re.compile(r"^\s*abstract\b", re.IGNORECASE)),
    ("introduction", re.compile(r"\b(introduction|overview|motivation|problem\s+(?:statement|formulation|setup))\b", re.IGNORECASE)),
    ("related_work", re.compile(r"\b(related\s+work|prior\s+work|literature\s+review|existing\s+approaches|previous\s+work)\b", re.IGNORECASE)),
    ("background", re.compile(r"\b(background|preliminaries|notation|definitions|foundations)\b", re.IGNORECASE)),
    ("limitations", re.compile(r"\b(limitations?|threats?\s+to\s+validity|failure\s+(?:cases|modes|analysis)|caveats?)\b", re.IGNORECASE)),
    ("conclusion", re.compile(r"\b(conclusions?|concluding\s+remarks|summary\s+and\s+(?:conclusion|future\s+work)|future\s+work|final\s+remarks)\b", re.IGNORECASE)),
    ("experiments", re.compile(
        r"\b(experiments?|experimental\s+(?:setup|results|evaluation)|evaluation|empirical\s+(?:study|results|analysis)|"
        r"results?|benchmarks?|ablations?|case\s+stud(?:y|ies)|quantitative\s+analysis|token\s+cost|performance)\b",
        re.IGNORECASE,
    )),
    ("theory", re.compile(r"\b(theor(?:y|etical\s+analysis)|proofs?|convergence|complexity\s+analysis|formal\s+analysis)\b", re.IGNORECASE)),
    ("discussion", re.compile(r"\b(discussion|implications|analysis\s+and\s+discussion|qualitative\s+analysis|takeaways)\b", re.IGNORECASE)),
    ("methodology", re.compile(
        r"\b(method(?:ology|s)?|approach|proposed\s+(?:method|system|framework)|architecture|system\s+design|"
        r"design|framework|algorithm|implementation|model|pipeline|indexing|enrichment|navigation|formulation)\b",
        re.IGNORECASE,
    )),
    ("appendix", re.compile(r"^\s*(?:appendix|[A-Z]\.?\s+)", re.IGNORECASE)),
]

_ARXIV_ID_RE = re.compile(r"arxiv\.org/(?:abs|html|pdf)/([0-9]{4}\.[0-9]{4,5}(?:v\d+)?)", re.IGNORECASE)


def classify_section_role(section_heading: str) -> str:
    """Maps a raw heading (e.g. '4.2 Experimental Evaluation') to a canonical academic chapter role."""
    s = (section_heading or "").strip()
    if not s or s.lower() in ("main", "document", "untitled document"):
        return "other"
    # Strip leading section numbers like "1.", "4.2", "II.", "A.1"
    stripped = re.sub(r"^(?:[IVX]+\.|[A-Z]\.\d*|\d+(?:\.\d+)*\.?)\s+", "", s).strip()
    for role, pattern in _SECTION_ROLE_RULES:
        if pattern.search(stripped) or pattern.search(s):
            return role
    return "other"


@dataclass
class AcademicProfile:
    is_academic: bool = False
    is_arxiv: bool = False
    arxiv_id: Optional[str] = None
    abstract_text: str = ""
    chapter_outline: List[Dict[str, Any]] = field(default_factory=list)
    block_roles: Dict[int, str] = field(default_factory=dict)
    skipped_block_indices: List[int] = field(default_factory=list)
    skipped_sections: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_academic": self.is_academic,
            "is_arxiv": self.is_arxiv,
            "arxiv_id": self.arxiv_id,
            "abstract_preview": self.abstract_text[:400],
            "chapter_outline": self.chapter_outline,
            "skipped_block_count": len(self.skipped_block_indices),
            "skipped_sections": self.skipped_sections,
        }


def analyze_academic_structure(extraction: DocumentExtraction) -> AcademicProfile:
    """
    Inspects a DocumentExtraction to determine if it follows an academic/arXiv paper
    structure, classifies every block by canonical chapter role, extracts the Abstract
    as the Research Thesis Anchor, and identifies auxiliary sections to skip before LLM chunking.
    """
    src_name = extraction.source_name or ""
    arxiv_m = _ARXIV_ID_RE.search(src_name)
    is_arxiv = bool(arxiv_m) or ("arxiv.org" in src_name.lower())
    arxiv_id = arxiv_m.group(1) if arxiv_m else None

    # Build ordered section statistics and classify each heading
    section_order: List[str] = []
    section_stats: Dict[str, Dict[str, Any]] = {}
    block_roles: Dict[int, str] = {}
    abstract_parts: List[str] = []
    skipped_blocks: List[int] = []
    skipped_sections_set: List[str] = []

    recognized_core_roles = set()
    active_major_role = "other"

    for b in extraction.blocks:
        sec = (b.section or "Main").strip()
        role = classify_section_role(sec)

        # Subsections under a recognized major chapter inherit its role if their own title is domain-specific
        if b.kind == "heading":
            is_top_numbered = bool(re.match(r"^(?:\d+\.?\s+|[IVX]+\.\s+|abstract\b|conclusion\b|related\s+work\b)", b.text.strip(), re.IGNORECASE))
            if role != "other":
                active_major_role = role
            elif is_top_numbered:
                # Top-level domain-named chapter (e.g. "4 SWElsp System") -> treat as methodology if after intro/related_work
                if active_major_role in ("introduction", "related_work", "background"):
                    role = "methodology"
                    active_major_role = "methodology"
                else:
                    active_major_role = "other"
            else:
                role = active_major_role
        else:
            if role == "other" and active_major_role != "other":
                role = active_major_role

        block_roles[b.index] = role
        if role in ("abstract", "introduction", "related_work", "methodology", "experiments", "conclusion"):
            recognized_core_roles.add(role)

        if role == "abstract" and b.kind != "heading":
            abstract_parts.append(b.text)

        if role == "skip":
            skipped_blocks.append(b.index)
            if sec not in skipped_sections_set:
                skipped_sections_set.append(sec)

        if sec not in section_stats:
            section_order.append(sec)
            section_stats[sec] = {
                "section": sec,
                "paper_role": role,
                "role_label": PAPER_ROLE_LABELS.get(role, "Body"),
                "block_count": 0,
                "char_count": 0,
                "skipped": role == "skip",
            }
        section_stats[sec]["block_count"] += 1
        section_stats[sec]["char_count"] += len(b.text)

    # Consider document an academic paper if from arXiv OR has >= 2 distinct canonical IMRaD roles
    is_academic = is_arxiv or (len(recognized_core_roles) >= 2)

    # Only skip auxiliary blocks (acknowledgments/references/ethics) on detected academic papers
    if not is_academic:
        skipped_blocks = []
        skipped_sections_set = []
        for k in list(block_roles.keys()):
            block_roles[k] = "other"

    abstract_text = " ".join(abstract_parts).strip()
    # Fallback: if academic paper has no explicit Abstract heading, use first non-heading paragraph under title
    if is_academic and not abstract_text:
        for b in extraction.blocks[:6]:
            if b.kind == "paragraph" and len(b.text) >= 120:
                abstract_text = b.text
                break
    if len(abstract_text) > 1200:
        abstract_text = abstract_text[:1197].rsplit(" ", 1)[0] + "…"

    outline = [section_stats[s] for s in section_order]
    return AcademicProfile(
        is_academic=is_academic,
        is_arxiv=is_arxiv,
        arxiv_id=arxiv_id,
        abstract_text=abstract_text,
        chapter_outline=outline,
        block_roles=block_roles,
        skipped_block_indices=skipped_blocks,
        skipped_sections=skipped_sections_set,
    )


def filter_extraction_for_academic_chunks(
    extraction: DocumentExtraction,
    profile: AcademicProfile,
) -> DocumentExtraction:
    """
    Returns a shallow-filtered DocumentExtraction omitting auxiliary non-argumentative
    sections (acknowledgments, funding, ethics checklists, bibliography) when an academic
    paper is detected, preserving original block indices for provenance!
    """
    if not profile.is_academic or not profile.skipped_block_indices:
        return extraction
    skip_set = set(profile.skipped_block_indices)
    kept_blocks = [b for b in extraction.blocks if b.index not in skip_set]
    if not kept_blocks:
        return extraction
    return DocumentExtraction(
        source_type=extraction.source_type,
        source_name=extraction.source_name,
        title=extraction.title,
        extractor_used=extraction.extractor_used,
        blocks=kept_blocks,
        full_text=extraction.full_text,
        char_count=sum(len(b.text) for b in kept_blocks),
        warnings=list(extraction.warnings),
    )


def get_chapter_extraction_guidance(paper_role: str) -> str:
    """Returns targeted Copi logic extraction guidance tailored to the current academic chapter."""
    guidance_map = {
        "abstract": (
            "CHAPTER ROLE: ABSTRACT (Executive Thesis Blueprint). "
            "Extract the paper's core problem premise, proposed method/mechanism conditional, "
            "and headline conclusion claim. These anchor the symbols for the entire paper."
        ),
        "introduction": (
            "CHAPTER ROLE: INTRODUCTION (Problem Statement & Research Proposal). "
            "Focus on foundation premises describing the problem/bottleneck, limitations of existing approaches, "
            "and the paper's central proposal/hypothesis (e.g. 'If Mechanism M is used, then Metric Y improves'). "
            "Filter introductory motivation filler."
        ),
        "related_work": (
            "CHAPTER ROLE: RELATED WORK (Contrastive Literature Context). "
            "DO NOT extract every cited paper as a separate node! Compress routine citation surveys as filtered noise. "
            "Extract ONLY 1-3 high-level contrastive premises (`foundation_premise` or `counter_premise`) stating what "
            "prior families of approaches lack compared to THIS paper's proposal."
        ),
        "background": (
            "CHAPTER ROLE: BACKGROUND / PRELIMINARIES. "
            "Extract only formal definitions, axioms, or baseline assumptions (`foundation_premise`) "
            "that are directly used in the paper's later methodology or proofs."
        ),
        "methodology": (
            "CHAPTER ROLE: METHODOLOGY / PROPOSED SYSTEM (Core Mechanism & Conditional Rules). "
            "Extract the key architectural/algorithmic design mechanisms as conditional or structural rules "
            "(`concept_block` / `sub_conclusion`) connecting the paper's method to its claimed benefits (M ⊃ E)."
        ),
        "theory": (
            "CHAPTER ROLE: THEORY / FORMAL PROOFS. "
            "Extract theorems, lemmas, and theoretical guarantees as `sub_conclusion` nodes with their assumptions in `internal_premises`."
        ),
        "experiments": (
            "CHAPTER ROLE: EXPERIMENTS / EVALUATION (Empirical Verification). "
            "Extract headline empirical findings, benchmark gains, and ablation results as `evidence` or `sub_conclusion` nodes "
            "that confirm (or qualify) the Methodology's claims. Link them via `supports_from` to the Mechanism/Hypothesis nodes they verify."
        ),
        "discussion": (
            "CHAPTER ROLE: DISCUSSION (Synthesis & Implications). "
            "Extract higher-level analytical takeaways (`sub_conclusion`) that interpret the experimental evidence."
        ),
        "limitations": (
            "CHAPTER ROLE: LIMITATIONS / THREATS TO VALIDITY. "
            "Extract scope restrictions, failure modes, and caveats as `counter_premise` or `rebuttal` nodes "
            "linked with `rebuts` to the claims they qualify."
        ),
        "conclusion": (
            "CHAPTER ROLE: CONCLUSION (Final Document Synthesis). "
            "Extract the paper's overarching validated thesis as `final_conclusion`, linking via `supports_from` "
            "to upstream Problem (Intro), Mechanism (Methodology), and Empirical Confirmation (Experiments) nodes."
        ),
        "appendix": (
            "CHAPTER ROLE: APPENDIX (Supplementary Details). "
            "Skip routine tables/prompts/hyperparameter dumps as filtered noise; extract ONLY substantive additional proofs or findings."
        ),
    }
    return guidance_map.get(
        paper_role,
        "CHAPTER ROLE: BODY SECTION. Extract the core logical claims, mechanisms, and sub-conclusions relevant to the paper's thesis.",
    )
