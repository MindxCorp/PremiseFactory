"""
PremiseFactory: Standalone Multi-Layer Context Extraction, Logical Premise
Simplification, and Copi Symbolic Logic AST / 19-Rule / Truth Table Engine.
"""

from premise_factory.config import APP_NAME, APP_VERSION
from premise_factory.text_extractor import (
    DocumentExtraction,
    TextBlock,
    extract_from_text,
    extract_from_file,
    extract_from_url,
)
from premise_factory.copi_engine import (
    parse_formula,
    format_copi,
    format_ast,
    format_ascii,
    build_truth_table,
    derive_copi_proof,
    apply_replacement_rules,
    apply_inference_rules,
    get_copi_reference_catalog,
)
from premise_factory.pipeline import analyze_document

__all__ = [
    "APP_NAME",
    "APP_VERSION",
    "DocumentExtraction",
    "TextBlock",
    "extract_from_text",
    "extract_from_file",
    "extract_from_url",
    "parse_formula",
    "format_copi",
    "format_ast",
    "format_ascii",
    "build_truth_table",
    "derive_copi_proof",
    "apply_replacement_rules",
    "apply_inference_rules",
    "get_copi_reference_catalog",
    "analyze_document",
]
