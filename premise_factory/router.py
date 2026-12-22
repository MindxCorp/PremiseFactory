"""
Modular FastAPI API Router for PremiseFactory.

Endpoints:
- GET    /api/health
- GET    /api/rules
- POST   /api/analyze
- POST   /api/analyze-file
- POST   /api/evaluate-symbolic
- POST   /api/apply-rule
- GET    /api/state
- POST   /api/state
- DELETE /api/state
- GET    /api/llm/config
- POST   /api/llm/config
- GET    /api/llm/ollama/models
"""

from __future__ import annotations

import asyncio
import json
import queue
import threading
import time
from typing import Any, Callable, Dict, List, Optional

from fastapi import APIRouter, Body, File, Form, Query, Request, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse

from premise_factory.config import APP_NAME, APP_VERSION, MAX_UPLOAD_BYTES
from premise_factory.copi_engine import (
    apply_inference_rules,
    apply_replacement_rules,
    build_truth_table,
    derive_copi_proof,
    get_copi_reference_catalog,
    parse_formula,
)
from premise_factory.hierarchy import reformulate_analysis
from premise_factory.llm_client import (
    fetch_ollama_models,
    get_llm_config,
    set_llm_config,
)
from premise_factory.pipeline import analyze_document
from premise_factory.projection_engine import parse_sandbox_premise, project_conclusions
from premise_factory.state_store import (
    delete_workspace_state,
    get_workspace_state,
    save_workspace_state,
)
from premise_factory.text_extractor import (
    extract_from_file,
    extract_from_text,
    extract_from_url,
)

router = APIRouter(prefix="/api", tags=["PremiseFactory"])


# =============================================================================
# Health & Reference Catalog
# =============================================================================

@router.get("/health")
def health_check():
    """Returns standalone service health and active extraction engine status."""
    llm_cfg = get_llm_config()
    return {
        "status": "ok",
        "app": APP_NAME,
        "version": APP_VERSION,
        "llm": {
            "provider": llm_cfg["provider"],
            "model": llm_cfg["model"],
            "ready": llm_cfg["ready"],
            "status_note": llm_cfg["status_note"],
        },
    }


@router.get("/rules")
def get_rules_catalog():
    """Returns the complete Copi symbol table & 19 Rules (Part A + Part B)."""
    return get_copi_reference_catalog()


# =============================================================================
# Multi-Layer Premise Extraction & Analysis
# =============================================================================

@router.post("/analyze")
def analyze_text_or_url(payload: Dict[str, Any] = Body(...)):
    """
    Runs the 3-layer PremiseFactory pipeline on raw text or a URL.
    Body:
      - text: optional raw prose/argument text
      - url: optional http(s) URL to fetch & extract
      - extraction_mode: "deterministic" | "auto" | "llm"
      - include_truth_table: bool (default True)
      - include_proof: bool (default True)
    """
    text = (payload.get("text") or "").strip()
    url = (payload.get("url") or "").strip()
    extraction_mode = str(payload.get("extraction_mode") or "auto")
    include_truth_table = bool(payload.get("include_truth_table", True))
    include_proof = bool(payload.get("include_proof", True))
    max_chunk_chars = int(payload.get("max_chunk_chars") or 5500)

    if not text and not url:
        return JSONResponse(
            status_code=400,
            content={"status": "error", "error": "Please supply input text, a URL, or upload a document file."},
        )

    try:
        if url:
            extraction = extract_from_url(url)
        else:
            extraction = extract_from_text(text, source_name="Direct Input")

        if not extraction.blocks:
            return JSONResponse(
                status_code=422,
                content={
                    "status": "error",
                    "error": "No readable text blocks could be extracted.",
                    "warnings": extraction.warnings,
                },
            )

        return analyze_document(
            extraction=extraction,
            extraction_mode=extraction_mode,
            include_truth_table=include_truth_table,
            include_proof=include_proof,
            max_chunk_chars=max_chunk_chars,
        )
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"status": "error", "error": f"Analysis failed: {str(e)}"},
        )


@router.post("/analyze-file")
async def analyze_uploaded_file(
    file: UploadFile = File(...),
    extraction_mode: str = Form("auto"),
    include_truth_table: bool = Form(True),
    include_proof: bool = Form(True),
    max_chunk_chars: int = Form(5500),
):
    """
    Accepts an uploaded file (.pdf, .docx, .txt, .md, .html, .rtf, .json, .csv),
    extracts context-preserving blocks, and runs the hierarchical multi-layer pipeline.
    """
    try:
        content = await file.read()
        if not content:
            return JSONResponse(
                status_code=400,
                content={"status": "error", "error": "Uploaded file is empty."},
            )
        if len(content) > MAX_UPLOAD_BYTES:
            max_mb = MAX_UPLOAD_BYTES // (1024 * 1024)
            return JSONResponse(
                status_code=413,
                content={"status": "error", "error": f"File exceeds {max_mb} MB size limit."},
            )

        filename = file.filename or "uploaded_document.txt"
        extraction = extract_from_file(filename, content)

        if not extraction.blocks:
            return JSONResponse(
                status_code=422,
                content={
                    "status": "error",
                    "error": "No readable text could be extracted from the uploaded file.",
                    "warnings": extraction.warnings,
                    "extractor_used": extraction.extractor_used,
                },
            )

        return analyze_document(
            extraction=extraction,
            extraction_mode=extraction_mode,
            include_truth_table=include_truth_table,
            include_proof=include_proof,
            max_chunk_chars=max_chunk_chars,
        )
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"status": "error", "error": f"File analysis failed: {str(e)}"},
        )


def _sse_stream_worker(
    request: Request,
    worker_fn: Callable[[Callable[[Dict[str, Any]], None], Callable[[], bool]], Dict[str, Any]],
) -> StreamingResponse:
    """
    Runs `worker_fn(emit, is_cancelled)` in a background thread and streams live
    Server-Sent Events (`data: {...}\\n\\n`) back to the client with keepalives
    and disconnect cancellation.
    """
    event_q: "queue.Queue[Optional[Dict[str, Any]]]" = queue.Queue()
    cancel_evt = threading.Event()

    def _emit(evt: Dict[str, Any]) -> None:
        event_q.put(evt)

    def _is_cancelled() -> bool:
        return cancel_evt.is_set()

    def _run():
        try:
            result = worker_fn(_emit, _is_cancelled)
            if not cancel_evt.is_set():
                event_q.put({"type": "result", "data": result})
        except Exception as exc:
            if not cancel_evt.is_set():
                event_q.put({"type": "error", "error": str(exc)})
        finally:
            event_q.put(None)

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()

    async def _gen():
        started = time.monotonic()
        last_beat = started
        try:
            while True:
                if await request.is_disconnected():
                    cancel_evt.set()
                    break
                try:
                    item = event_q.get_nowait()
                except queue.Empty:
                    now = time.monotonic()
                    if now - last_beat >= 2.0:
                        last_beat = now
                        yield f"data: {json.dumps({'type': 'heartbeat', 'elapsed_s': round(now - started, 1)})}\n\n"
                    await asyncio.sleep(0.08)
                    continue

                if item is None:
                    break
                yield f"data: {json.dumps(item, ensure_ascii=False)}\n\n"
        finally:
            cancel_evt.set()

    return StreamingResponse(
        _gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/analyze/stream")
async def analyze_text_or_url_stream(request: Request, payload: Dict[str, Any] = Body(...)):
    """Streaming SSE variant of `/api/analyze` emitting live extraction progress log rows."""
    text = (payload.get("text") or "").strip()
    url = (payload.get("url") or "").strip()
    extraction_mode = str(payload.get("extraction_mode") or "auto")
    include_truth_table = bool(payload.get("include_truth_table", True))
    include_proof = bool(payload.get("include_proof", True))
    max_chunk_chars = int(payload.get("max_chunk_chars") or 5500)

    if not text and not url:
        return JSONResponse(
            status_code=400,
            content={"status": "error", "error": "Please supply input text, a URL, or upload a document file."},
        )

    def _work(emit, is_cancelled):
        if url:
            emit({
                "type": "log",
                "ts": time.strftime("%H:%M:%S"),
                "stage": "fetch",
                "level": "info",
                "progress": 4,
                "message": f"Fetching remote URL: {url} ...",
            })
            t0 = time.monotonic()
            extraction = extract_from_url(url)
            emit({
                "type": "log",
                "ts": time.strftime("%H:%M:%S"),
                "stage": "fetch_done",
                "level": "success",
                "progress": 8,
                "message": f"Fetched & stripped boilerplate in {time.monotonic() - t0:.1f}s ({len(extraction.blocks)} blocks, {extraction.char_count:,} chars via {extraction.extractor_used}).",
            })
        else:
            emit({
                "type": "log",
                "ts": time.strftime("%H:%M:%S"),
                "stage": "ingest",
                "level": "info",
                "progress": 5,
                "message": f"Structuring input text ({len(text):,} chars)...",
            })
            extraction = extract_from_text(text, source_name="Direct Input")

        if not extraction.blocks:
            raise ValueError("No readable text blocks could be extracted.")

        return analyze_document(
            extraction=extraction,
            extraction_mode=extraction_mode,
            include_truth_table=include_truth_table,
            include_proof=include_proof,
            max_chunk_chars=max_chunk_chars,
            progress_cb=emit,
            cancel_check=is_cancelled,
        )

    return _sse_stream_worker(request, _work)


@router.post("/analyze-file/stream")
async def analyze_uploaded_file_stream(
    request: Request,
    file: UploadFile = File(...),
    extraction_mode: str = Form("auto"),
    include_truth_table: bool = Form(True),
    include_proof: bool = Form(True),
    max_chunk_chars: int = Form(5500),
):
    """Streaming SSE variant of `/api/analyze-file` emitting live extraction progress log rows."""
    content = await file.read()
    if not content:
        return JSONResponse(status_code=400, content={"status": "error", "error": "Uploaded file is empty."})
    if len(content) > MAX_UPLOAD_BYTES:
        max_mb = MAX_UPLOAD_BYTES // (1024 * 1024)
        return JSONResponse(status_code=413, content={"status": "error", "error": f"File exceeds {max_mb} MB size limit."})

    filename = file.filename or "uploaded_document.txt"

    def _work(emit, is_cancelled):
        emit({
            "type": "log",
            "ts": time.strftime("%H:%M:%S"),
            "stage": "file_parse",
            "level": "info",
            "progress": 5,
            "message": f"Parsing uploaded file '{filename}' ({len(content) / 1024:.1f} KB)...",
        })
        extraction = extract_from_file(filename, content)
        if not extraction.blocks:
            raise ValueError("No readable text could be extracted from the uploaded file.")

        return analyze_document(
            extraction=extraction,
            extraction_mode=extraction_mode,
            include_truth_table=include_truth_table,
            include_proof=include_proof,
            max_chunk_chars=max_chunk_chars,
            progress_cb=emit,
            cancel_check=is_cancelled,
        )

    return _sse_stream_worker(request, _work)


@router.post("/reformulate")
def reformulate_curated_logic(payload: Dict[str, Any] = Body(...)):
    """
    Recomputes the entire hierarchical argument DAG, Copi Truth Tables,
    19-Rule/CP/IP Proofs, Global SAT Audit, Symbol Registry, and Output 1/2 views
    after the user unchecks artifact nodes, internal premises, or contradicting nodes.
    """
    analysis = payload.get("analysis")
    if not isinstance(analysis, dict) or not isinstance(analysis.get("hierarchy"), dict):
        return JSONResponse(
            status_code=400,
            content={"status": "error", "error": "A valid analysis payload with hierarchy data is required."},
        )

    excluded_node_ids = payload.get("excluded_node_ids") or []
    excluded_premise_ids = payload.get("excluded_premise_ids") or []
    include_truth_table = bool(payload.get("include_truth_table", True))
    include_proof = bool(payload.get("include_proof", True))

    try:
        return reformulate_analysis(
            analysis=analysis,
            excluded_node_ids=excluded_node_ids,
            excluded_premise_ids=excluded_premise_ids,
            include_truth_table=include_truth_table,
            include_proof=include_proof,
        )
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"status": "error", "error": f"Logic reformulation failed: {str(e)}"},
        )


@router.post("/parse-premise")
def parse_sandbox_premise_endpoint(payload: Dict[str, Any] = Body(...)):
    """
    Parses a natural-language or Copi/AST premise in the context of the sandbox's
    existing proposition legend, returning canonical English, Copi, AST, and updated symbols.
    """
    text = str(payload.get("text") or "").strip()
    propositions = payload.get("propositions") or []
    if not text:
        return JSONResponse(status_code=400, content={"status": "error", "error": "Premise text is required."})
    try:
        res = parse_sandbox_premise(text, propositions)
        return {"status": "success", **res}
    except Exception as e:
        return JSONResponse(status_code=400, content={"status": "error", "error": f"Could not parse premise: {str(e)}"})


@router.post("/project-conclusions")
def project_possible_conclusions(payload: Dict[str, Any] = Body(...)):
    """
    Projects multiple possible conclusions, sub-conclusions, alternate logical views,
    unlockable hypotheticals, counterfactual flips, and optional SAT-verified LLM
    alternate-perspective conclusions from a mutable sandbox set of propositions & premises.
    """
    propositions = payload.get("propositions") or []
    premises = payload.get("premises") or []
    perspective = str(payload.get("perspective") or "deductive").strip().lower()
    custom_angle = str(payload.get("custom_angle") or "").strip()
    use_llm = bool(payload.get("use_llm", False))

    try:
        return project_conclusions(
            propositions=propositions,
            premises=premises,
            perspective=perspective,
            custom_angle=custom_angle,
            use_llm=use_llm,
        )
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"status": "error", "error": f"Conclusion projection failed: {str(e)}"},
        )


# =============================================================================
# Direct Symbolic Evaluator & 19-Rule Sandbox
# =============================================================================

@router.post("/evaluate-symbolic")
def evaluate_symbolic_argument(payload: Dict[str, Any] = Body(...)):
    """
    Parses user-edited Copi/AST symbolic formulas directly and computes:
    - Canonical Copi, AST, and Normalized ASCII representations
    - Copi 2^n Truth Table validity test
    - 19-Rule Automated Forward-Chaining Copi Proof
    """
    premises_raw: List[str] = [str(p).strip() for p in (payload.get("premises") or []) if str(p).strip()]
    conclusion_raw: str = str(payload.get("conclusion") or "").strip()

    if not premises_raw or not conclusion_raw:
        return JSONResponse(
            status_code=400,
            content={"status": "error", "error": "Both premises and a conclusion are required."},
        )

    try:
        parsed_prems = [parse_formula(p) for p in premises_raw]
        parsed_conc = parse_formula(conclusion_raw)

        truth_table = build_truth_table(parsed_prems, parsed_conc)
        proof = derive_copi_proof(parsed_prems, parsed_conc)

        return {
            "status": "success",
            "premises": [
                {"copi": f.to_copi(), "ast": f.to_ast(), "ascii": f.to_ascii()}
                for f in parsed_prems
            ],
            "conclusion": {
                "copi": parsed_conc.to_copi(),
                "ast": parsed_conc.to_ast(),
                "ascii": parsed_conc.to_ascii(),
            },
            "truth_table": truth_table,
            "proof": proof,
        }
    except Exception as e:
        return JSONResponse(
            status_code=400,
            content={"status": "error", "error": f"Symbolic parse/evaluation error: {str(e)}"},
        )


@router.post("/apply-rule")
def apply_copi_rule(payload: Dict[str, Any] = Body(...)):
    """
    Interactive Copi 19-Rule Sandbox:
    - mode == "replacement": applies Part B bidirectional AST rewrites to `formula`
    - mode == "inference": applies Part A top-level forward-chaining rules to `lines`
    """
    mode = str(payload.get("mode") or "replacement").lower()
    try:
        if mode == "replacement":
            formula_str = str(payload.get("formula") or "").strip()
            rule_code: Optional[str] = payload.get("rule_code") or None
            if not formula_str:
                return JSONResponse(status_code=400, content={"status": "error", "error": "Formula is required."})
            f = parse_formula(formula_str)
            rewrites = apply_replacement_rules(f, rule_code=rule_code)
            return {
                "status": "success",
                "mode": "replacement",
                "input": {"copi": f.to_copi(), "ast": f.to_ast(), "ascii": f.to_ascii()},
                "results": rewrites,
            }
        elif mode == "inference":
            lines_raw = [str(x).strip() for x in (payload.get("lines") or []) if str(x).strip()]
            goal_raw = (payload.get("goal") or "").strip() or None
            include_abs = bool(payload.get("include_abs", True))
            if not lines_raw:
                return JSONResponse(status_code=400, content={"status": "error", "error": "At least one proof line is required."})
            parsed_lines = [parse_formula(x) for x in lines_raw]
            emitted = apply_inference_rules(parsed_lines, goal=goal_raw, include_conj=True, include_abs=include_abs)
            return {
                "status": "success",
                "mode": "inference",
                "lines": [{"line": i + 1, "copi": f.to_copi(), "ast": f.to_ast()} for i, f in enumerate(parsed_lines)],
                "results": [
                    {
                        "rule": r["rule"],
                        "citations": r["citations"],
                        "copi": r["copi"],
                        "ast": r["ast"],
                        "ascii": r["ascii"],
                    }
                    for r in emitted
                ],
            }
        else:
            return JSONResponse(status_code=400, content={"status": "error", "error": f"Unknown mode '{mode}'."})
    except Exception as e:
        return JSONResponse(
            status_code=400,
            content={"status": "error", "error": f"Rule application error: {str(e)}"},
        )


# =============================================================================
# Standalone Workspace State Persistence
# =============================================================================

@router.get("/state")
def read_state(namespace: str = Query("workbench")):
    return {"namespace": namespace, "state": get_workspace_state(namespace)}


@router.post("/state")
def write_state(payload: Dict[str, Any] = Body(...), namespace: str = Query("workbench")):
    save_workspace_state(payload, namespace)
    return {"status": "saved", "namespace": namespace}


@router.delete("/state")
def clear_state(namespace: str = Query("workbench")):
    delete_workspace_state(namespace)
    return {"status": "cleared", "namespace": namespace}


# =============================================================================
# Optional Standalone LLM Provider Settings
# =============================================================================

@router.get("/llm/config")
def read_llm_config():
    return {"status": "ok", "config": get_llm_config()}


@router.post("/llm/config")
def update_llm_config(payload: Dict[str, Any] = Body(...)):
    try:
        persist = bool(payload.get("persist", True))
        cfg = set_llm_config(payload, persist_to_env=persist)
        return {"status": "ok", "config": cfg}
    except ValueError as e:
        return JSONResponse(status_code=400, content={"status": "error", "error": str(e)})
    except Exception as e:
        return JSONResponse(status_code=500, content={"status": "error", "error": str(e)})


@router.get("/llm/ollama/models")
def list_ollama_models(base_url: Optional[str] = Query(None)):
    return fetch_ollama_models(base_url)
