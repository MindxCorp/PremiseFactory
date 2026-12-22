"""Comprehensive unit & standalone FastAPI integration tests for PremiseFactory."""

from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from premise_factory.copi_engine import (
    apply_inference_rules,
    apply_replacement_rules,
    parse_formula,
)
from premise_factory.pipeline import analyze_document
from premise_factory.server import app
from premise_factory.text_extractor import extract_from_file, extract_from_text


def test_copi_symbols_and_ast():
    cases = [
        ("(NOT p)", "~p"),
        ("(AND p q)", "p • q"),
        ("(OR p q)", "p ∨ q"),
        ("(IMP p q)", "p ⊃ q"),
        ("(IFF p q)", "p ≡ q"),
        ("(FORALL x (P x))", "(x)Px"),
        ("(EXISTS x (P x))", "(∃x)Px"),
        ("(FORALL x (IMP (H x) (M x)))", "(x)(Hx ⊃ Mx)"),
    ]
    for ast_str, expected_copi in cases:
        f = parse_formula(ast_str)
        assert f.to_ast() == ast_str
        assert f.to_copi() == expected_copi
        f2 = parse_formula(expected_copi)
        assert f2.to_ast() == ast_str


def test_all_19_copi_rules():
    # Part A: Rules of Inference
    assert any(r["rule"] == "MP" and r["ast"] == "Q" for r in apply_inference_rules(["(IMP P Q)", "P"]))
    assert any(r["rule"] == "MT" and r["ast"] == "(NOT P)" for r in apply_inference_rules(["(IMP P Q)", "(NOT Q)"]))
    assert any(r["rule"] == "HS" and r["ast"] == "(IMP P R)" for r in apply_inference_rules(["(IMP P Q)", "(IMP Q R)"]))
    assert any(r["rule"] == "DS" and r["ast"] == "Q" for r in apply_inference_rules(["(OR P Q)", "(NOT P)"]))
    assert any(
        r["rule"] == "CD" and r["ast"] == "(OR Q S)"
        for r in apply_inference_rules(["(AND (IMP P Q) (IMP R S))", "(OR P R)"])
    )
    assert any(
        r["rule"] == "DD" and r["ast"] == "(OR (NOT P) (NOT R))"
        for r in apply_inference_rules(["(AND (IMP P Q) (IMP R S))", "(OR (NOT Q) (NOT S))"])
    )
    assert any(
        r["rule"] == "Abs" and r["ast"] == "(IMP P (AND P Q))"
        for r in apply_inference_rules(["(IMP P Q)"], include_abs=True)
    )
    assert any(r["rule"] == "Simp" and r["ast"] == "P" for r in apply_inference_rules(["(AND P Q)"]))
    assert any(r["rule"] == "Conj" and r["ast"] == "(AND P Q)" for r in apply_inference_rules(["P", "Q"], goal="(AND P Q)"))
    assert any(r["rule"] == "Add" and r["ast"] == "(OR P Q)" for r in apply_inference_rules(["P"], goal="(OR P Q)"))

    # Part B: Rules of Replacement (including nested sub-tree rewriting)
    assert any(r["ast"] == "(OR (NOT P) (NOT Q))" for r in apply_replacement_rules("(NOT (AND P Q))", "DeM"))
    assert any(r["ast"] == "(AND (NOT P) (NOT Q))" for r in apply_replacement_rules("(NOT (OR P Q))", "DeM"))
    assert any(r["ast"] == "(OR Q P)" for r in apply_replacement_rules("(OR P Q)", "Com"))
    assert any(r["ast"] == "(AND Q P)" for r in apply_replacement_rules("(AND P Q)", "Com"))
    assert any(r["ast"] == "(OR (OR P Q) R)" for r in apply_replacement_rules("(OR P (OR Q R))", "Assoc"))
    assert any(r["ast"] == "(OR (AND P Q) (AND P R))" for r in apply_replacement_rules("(AND P (OR Q R))", "Dist"))
    assert any(r["ast"] == "(AND (OR P Q) (OR P R))" for r in apply_replacement_rules("(OR P (AND Q R))", "Dist"))
    assert any(r["ast"] == "P" for r in apply_replacement_rules("(NOT (NOT P))", "DN"))
    assert any(r["ast"] == "(IMP (NOT Q) (NOT P))" for r in apply_replacement_rules("(IMP P Q)", "Trans"))
    assert any(r["ast"] == "(OR (NOT P) Q)" for r in apply_replacement_rules("(IMP P Q)", "Impl"))
    assert any(r["ast"] == "(AND (IMP P Q) (IMP Q P))" for r in apply_replacement_rules("(IFF P Q)", "Equiv"))
    assert any(r["ast"] == "(OR (AND P Q) (AND (NOT P) (NOT Q)))" for r in apply_replacement_rules("(IFF P Q)", "Equiv"))
    assert any(r["ast"] == "(IMP P (IMP Q R))" for r in apply_replacement_rules("(IMP (AND P Q) R)", "Exp"))
    assert any(r["ast"] == "P" for r in apply_replacement_rules("(OR P P)", "Taut"))
    assert any(
        r["ast"] == "(IMP (OR (NOT P) (NOT Q)) R)"
        for r in apply_replacement_rules("(IMP (NOT (AND P Q)) R)", "DeM")
    )


def test_socrates_example_exact():
    text = (
        "As far as we know, every human is mortal.\n"
        "We know that Socrates is a human.\n"
        "And so, Socrates is definitely mortal."
    )
    result = analyze_document(extract_from_text(text), extraction_mode="deterministic")

    expected = "All humans are mortals.\nSocrates is human.\nTherefore, Socrates is mortal."
    assert result["premises_text"] == expected

    arg = result["arguments"][0]
    assert arg["truth_table"]["valid"] is True
    assert arg["truth_table"]["verdict"] == "VALID"
    assert arg["truth_table"]["total_rows"] == 4
    assert arg["truth_table"]["critical_row_count"] == 1
    assert arg["proof"]["proved"] is True
    rules_used = [s["rule"] for s in arg["proof"]["steps"]]
    assert "UI" in rules_used and "MP" in rules_used


def test_multi_argument_chained_and_consistency():
    text = """# Stage 1
If the primary database loses quorum, then the cluster enters read-only mode.
In fact, the primary database loses quorum.
Therefore, the cluster enters read-only mode.

# Stage 2
If the cluster enters read-only mode, then the failover coordinator promotes the replica.
Consequently, the failover coordinator promotes the replica."""
    result = analyze_document(extract_from_text(text), extraction_mode="deterministic")

    assert len(result["arguments"]) == 2
    arg1_conc_ast = result["arguments"][0]["conclusion"]["ast"]
    arg2_prem_asts = [p["ast"] for p in result["arguments"][1]["premises"]]
    assert arg1_conc_ast in arg2_prem_asts
    assert 1 in result["arguments"][1]["chained_from_arguments"]
    assert result["arguments"][1]["is_final_conclusion"] is True
    assert result["chained_summary"] is not None
    assert result["chained_summary"]["truth_table"]["valid"] is True


def test_invalid_fallacy_counterexample():
    text = (
        "If it rains heavily, then the street gets wet.\n"
        "The street gets wet.\n"
        "Therefore, it rains heavily."
    )
    result = analyze_document(extract_from_text(text), extraction_mode="deterministic")
    tt = result["arguments"][0]["truth_table"]
    assert tt["valid"] is False
    assert tt["verdict"] == "INVALID"
    assert len(tt["counterexamples"]) == 1


def test_file_extractors():
    html_bytes = (
        b"<html><head><title>Logic Note</title></head>"
        b"<body><nav>Menu</nav><main><h1>Argument</h1>"
        b"<p>Every human is mortal. Socrates is a human. Therefore, Socrates is mortal.</p>"
        b"</main></body></html>"
    )
    ext_html = extract_from_file("test.html", html_bytes)
    assert "Menu" not in ext_html.full_text
    assert "Socrates" in ext_html.full_text

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(
            "word/document.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            "<w:body><w:p><w:r><w:t>Every human is mortal.</w:t></w:r></w:p>"
            "<w:p><w:r><w:t>Socrates is a human.</w:t></w:r></w:p>"
            "<w:p><w:r><w:t>Therefore, Socrates is mortal.</w:t></w:r></w:p></w:body></w:document>",
        )
    ext_docx = extract_from_file("test.docx", buf.getvalue())
    assert "Socrates is a human." in ext_docx.full_text


def test_standalone_fastapi_endpoints():
    client = TestClient(app)

    # Standalone UI shell & modular static assets
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "no-store" in r_home.headers.get("cache-control", "")
    assert "PremiseFactory" in r_home.text
    assert "/static/js/app.js" in r_home.text
    assert "/chat" not in r_home.text
    assert "Mission Control" not in r_home.text

    for asset in (
        "/static/css/theme.css",
        "/static/css/workbench.css",
        "/static/js/api.js",
        "/static/js/state.js",
        "/static/js/renderers.js",
        "/static/js/hierarchy_view.js",
        "/static/js/projection_sandbox.js",
        "/static/js/app.js",
    ):
        r_asset = client.get(asset)
        assert r_asset.status_code == 200, f"Asset failed: {asset}"
        assert "no-store" in r_asset.headers.get("cache-control", "")

    # Health & LLM Config
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_llm = client.get("/api/llm/config")
    assert r_llm.status_code == 200
    assert r_llm.json()["config"]["provider"] in {"none", "ollama", "openai", "anthropic", "custom"}

    # Workspace state round-trip (isolated test namespace)
    r_save = client.post("/api/state?namespace=_pytest_tmp", json={"textInput": "hello", "savedAt": 42})
    assert r_save.status_code == 200
    r_get = client.get("/api/state?namespace=_pytest_tmp")
    assert r_get.status_code == 200
    assert r_get.json()["state"]["textInput"] == "hello"
    r_del = client.delete("/api/state?namespace=_pytest_tmp")
    assert r_del.status_code == 200
    assert client.get("/api/state?namespace=_pytest_tmp").json()["state"] is None

    # Rules catalog
    r_rules = client.get("/api/rules")
    assert r_rules.status_code == 200
    rules_data = r_rules.json()
    assert len(rules_data["symbols"]) == 7
    assert len(rules_data["rules_of_inference"]) == 10
    assert len(rules_data["rules_of_replacement"]) == 10

    # Analyze text
    r_analyze = client.post(
        "/api/analyze",
        json={
            "text": "As far as we know, every human is mortal.\nWe know that Socrates is a human.\nAnd so, Socrates is definitely mortal.",
            "extraction_mode": "deterministic",
        },
    )
    assert r_analyze.status_code == 200
    data = r_analyze.json()
    assert data["status"] == "success"
    assert "All humans are mortals." in data["premises_text"]
    assert "(FORALL x (IMP (H x) (M x)))" in data["symbolic_output"]["ast"]

    # Analyze uploaded file
    r_file = client.post(
        "/api/analyze-file",
        files={"file": ("socrates.txt", b"Every human is mortal.\nSocrates is a human.\nTherefore, Socrates is mortal.", "text/plain")},
        data={"extraction_mode": "deterministic"},
    )
    assert r_file.status_code == 200
    assert r_file.json()["arguments"][0]["truth_table"]["verdict"] == "VALID"

    # Direct symbolic evaluator
    r_eval = client.post(
        "/api/evaluate-symbolic",
        json={"premises": ["(IMP P Q)", "(NOT Q)", "(OR P R)"], "conclusion": "R"},
    )
    assert r_eval.status_code == 200
    ev = r_eval.json()
    assert ev["truth_table"]["verdict"] == "VALID"
    assert ev["proof"]["proved"] is True

    # 19-Rule Sandbox
    r_rule = client.post(
        "/api/apply-rule",
        json={"mode": "replacement", "formula": "(NOT (AND P Q))", "rule_code": "DeM"},
    )
    assert r_rule.status_code == 200
    assert r_rule.json()["results"][0]["ast"] == "(OR (NOT P) (NOT Q))"


def test_copi_rules_preset_and_chained_preset():
    copi_txt = """Premise 1: If the encryption key is rotated, then the session token expires.
Premise 2: The session token does not expire.
Premise 3: Either the encryption key is rotated or the audit alarm triggers.
Therefore, the audit alarm triggers."""
    res = analyze_document(extract_from_text(copi_txt), extraction_mode="deterministic")
    arg = res["arguments"][0]
    assert arg["truth_table"]["verdict"] == "VALID"
    assert arg["proof"]["proved"] is True
    rules = [s["rule"] for s in arg["proof"]["steps"]]
    assert "MT" in rules and "DS" in rules

    chained_txt = """# System Failover Audit
If the primary database loses quorum, then the cluster enters read-only mode.
In fact, the primary database loses quorum.
Therefore, the cluster enters read-only mode.

# Escalation Policy
If the cluster enters read-only mode, then the failover coordinator promotes the replica.
If the failover coordinator promotes the replica, then client writes resume safely.
Consequently, the failover coordinator promotes the replica.
In conclusion, client writes resume safely."""
    res2 = analyze_document(extract_from_text(chained_txt), extraction_mode="deterministic")
    assert res2["chained_summary"] is not None
    assert res2["chained_summary"]["truth_table"]["valid"] is True
    assert res2["chained_summary"]["proof"]["proved"] is True
    assert res2["hierarchy"]["metrics"]["node_count"] >= 2
    assert res2["hierarchy"]["global_audit"]["verdict"] == "VALID"
    assert res2["premises_views"]["macro"]
    assert res2["symbolic_output"]["macro_copi"]


def test_cp_ip_lemma_proofs_and_global_sat_audit():
    from premise_factory.copi_engine import audit_global_consistency_and_core, derive_copi_proof

    # Conditional Proof (CP): (P v Q) -> R  |-  P -> R
    cp_res = derive_copi_proof(["(IMP (OR P Q) R)"], "(IMP P R)")
    assert cp_res["proved"] is True
    assert cp_res["method"] == "CP"
    assert any(s["rule"] == "CP" for s in cp_res["steps"])
    assert any(s.get("indent", 0) == 1 for s in cp_res["steps"])

    # Indirect Proof (IP): P -> Q, P -> ~Q  |-  ~P
    ip_res = derive_copi_proof(["(IMP P Q)", "(IMP P (NOT Q))"], "(NOT P)")
    assert ip_res["proved"] is True
    assert ip_res["method"] == "IP"
    assert any(s["rule"] == "IP" for s in ip_res["steps"])

    # Lemma citation formatting
    lem_res = derive_copi_proof(
        ["A", "(IMP A B)"],
        "B",
        lemma_labels={"A": "Lemma N1"},
    )
    assert lem_res["proved"] is True
    assert any("Lemma N1" in s["justification"] for s in lem_res["steps"])

    # Global SAT audit: minimal supporting core + unused premise detection
    audit_valid = audit_global_consistency_and_core(
        [("N1", "P"), ("N2", "(IMP P Q)"), ("N3", "Z")],
        "Q",
    )
    assert audit_valid["consistent"] is True
    assert audit_valid["verdict"] == "VALID"
    assert set(audit_valid["supporting_core_ids"]) == {"N1", "N2"}
    assert audit_valid["unused_premise_ids"] == ["N3"]

    # Global SAT audit: contradiction detection + minimal unsatisfiable core (MUS)
    audit_conflict = audit_global_consistency_and_core(
        [("N1", "P"), ("N2", "(IMP P Q)"), ("N3", "R"), ("N4", "(NOT Q)")],
        "S",
    )
    assert audit_conflict["consistent"] is False
    assert audit_conflict["verdict"] == "INCONSISTENT"
    assert set(audit_conflict["conflict_core_ids"]) == {"N1", "N2", "N4"}


def test_large_document_chunking_and_llm_map_reduce(monkeypatch):
    import json
    from premise_factory.hierarchy import chunk_document_blocks
    import premise_factory.llm_client as llm_client

    # Build a multi-section large document (> 4,000 chars) and chunk at 1,500 chars
    sections = []
    for i in range(1, 5):
        filler = " ".join([f"Background context sentence {j} in section {i}." for j in range(20)])
        sections.append(f"# Section {i}\n\n{filler}\n\nKey claim for section {i} holds.")
    big_doc = extract_from_text("\n\n".join(sections), source_name="Large Policy Brief")
    chunks = chunk_document_blocks(big_doc, max_chunk_chars=1500, overlap_blocks=1)
    assert len(chunks) >= 3
    # Every non-heading block must appear in at least one chunk (no truncation!)
    covered = {b.index for ch in chunks for b in ch.blocks}
    assert all(b.index in covered for b in big_doc.blocks)

    # Simulate Map-Reduce LLM calls (with 1 alias AST + 1 broken AST to test auto-repair + symbol merge)
    calls = {"map": 0, "reduce": 0}

    def fake_has_active_llm():
        return True, ""

    def fake_chat(system_prompt: str, user_prompt: str, **kwargs):
        if "CURRENT CHUNK CONTENT" in user_prompt:
            calls["map"] += 1
            if calls["map"] == 1:
                payload = {
                    "filtered_noise_count": 18,
                    "new_symbols": [
                        {"symbol": "D", "kind": "proposition", "meaning": "Peak demand exceeds margins"},
                        {"symbol": "R", "kind": "proposition", "meaning": "Blackout risk rises"},
                    ],
                    "nodes": [
                        {
                            "local_id": "L1",
                            "role": "sub_conclusion",
                            "title": "Blackout Risk Escalates",
                            "section": "Section 1",
                            "source_blocks": [2],
                            "summary_claim": "Blackout risk rises.",
                            "ast": "R",
                            "internal_premises": [
                                {"raw_text": "demand", "simplified_text": "Peak demand exceeds margins.", "ast": "D"},
                                {"raw_text": "if demand then risk", "simplified_text": "If peak demand exceeds margins, then blackout risk rises.", "ast": "(IMPLIES D R)"},
                            ],
                            "supports_from": [],
                        }
                    ],
                }
            else:
                # Subsequent chunk introduces a duplicate symbol R_DUP and 1 unparseable AST for repair test
                payload = {
                    "filtered_noise_count": 12,
                    "new_symbols": [
                        {"symbol": "R_DUP", "kind": "proposition", "meaning": "Blackout risk rises"},
                        {"symbol": "B", "kind": "proposition", "meaning": "Utility authorizes grid bond"},
                    ],
                    "nodes": [
                        {
                            "local_id": "L1",
                            "role": "concept_block",
                            "title": "Bond Authorization Trigger",
                            "section": f"Section {calls['map']}",
                            "source_blocks": [4],
                            "summary_claim": "If blackout risk rises, then the utility authorizes the grid bond.",
                            "ast": "(IMP R_DUP B)",
                            "internal_premises": [
                                {"raw_text": "noise bad ast", "simplified_text": "Blackout risk rises.", "ast": "((INVALID AST"}
                            ] if calls["map"] == 2 else [],
                            "supports_from": [{"source_id": "N1", "relation": "linked"}],
                        }
                    ],
                }
            return json.dumps(payload), {"provider": "ollama", "model": "mock-r1"}

        # Reduce pass
        calls["reduce"] += 1
        reduce_payload = {
            "symbol_merges": [{"from": "R_DUP", "to": "R", "reason": "Identical risk claim"}],
            "synthesis_nodes": [
                {
                    "local_id": "S1",
                    "role": "final_conclusion",
                    "title": "Authorize Grid Modernization Bond",
                    "section": "Global Synthesis",
                    "summary_claim": "The utility authorizes the grid bond.",
                    "ast": "B",
                    "supports_from": [
                        {"source_id": "N1", "relation": "linked", "label": "risk sub-conclusion"},
                        {"source_id": "N2", "relation": "linked", "label": "bond trigger"},
                    ],
                }
            ],
            "cross_chunk_edges": [],
            "final_conclusion_node_id": "S1",
            "executive_chain": "Rising peak demand elevates blackout risk (N1), which triggers grid bond authorization (N2), concluding the utility authorizes the grid bond (S1).",
        }
        return json.dumps(reduce_payload), {"provider": "ollama", "model": "mock-r1"}

    monkeypatch.setattr(llm_client, "has_active_llm", fake_has_active_llm)
    monkeypatch.setattr(llm_client, "request_chat_completion", fake_chat)

    res = analyze_document(big_doc, extraction_mode="llm", max_chunk_chars=1500)
    h = res["hierarchy"]

    assert calls["map"] == len(chunks)
    assert calls["reduce"] == 1
    assert h["chunking"]["strategy"] == "chunked_map_reduce_llm"
    assert h["chunking"]["chunk_count"] == len(chunks)
    assert h["chunking"]["repaired_asts"] >= 1
    assert h["chunking"]["filtered_noise_count"] >= 30

    # Verify symbol merge R_DUP -> R took effect on N2
    n2 = next(n for n in h["nodes"] if n["node_id"] == "N2")
    assert n2["ast"] == "(IMP R B)"

    # Verify final synthesis node S1 (mapped to N{k}) is locally & globally valid with Lemma citations
    final_id = h["final_conclusion_ids"][0]
    final_node = next(n for n in h["nodes"] if n["node_id"] == final_id)
    assert final_node["ast"] == "B"
    assert final_node["local_verification"]["verdict"] == "VALID"
    assert final_node["local_verification"]["proof"]["proved"] is True
    assert h["global_audit"]["verdict"] == "VALID"
    assert "N1" in h["critical_path_ids"] and final_id in h["critical_path_ids"]
    assert "=== CHAIN OF THOUGHT SUMMARY ===" in res["premises_views"]["macro"]
    assert "MACRO CONCEPT-BLOCK CHAIN" in res["symbolic_output"]["macro_copi"]


def test_sse_streaming_progress_logs_and_rich_node_labels():
    import json
    from premise_factory.hierarchy import _build_node_labeling

    # 1. Generic titles auto-synthesize from claim/paragraph lead + generate initials & fragment preview
    lbl = _build_node_labeling(
        node_id="N3",
        raw_title="Concept Block 1",
        summary_claim="Regional peak demand exceeds legacy transmission margins.",
        source_excerpt="As far as we know, regional peak demand has exceeded legacy transmission margins for three consecutive summers.",
        section="Grid Reliability",
    )
    assert lbl["title"] != "Concept Block 1"
    assert "Regional peak demand" in lbl["title"]
    assert lbl["label"].startswith("N3 · ")
    assert lbl["short_label"].startswith("N3: ")
    assert len(lbl["fragment_initials"]) >= 2
    assert lbl["fragment_preview"].startswith("As far as we know, regional peak demand")

    # 2. ArXiv-style LaTeXML bibliography & MathML annotation stripping
    arxiv_html = (
        b"<html><head><title>Test Paper</title></head><body><article>"
        b"<h1>Main Theorem</h1>"
        b"<p>If gradient variance is bounded<math><annotation>\\sigma^2</annotation></math>, then training converges.</p>"
        b"<section class='ltx_bibliography'><ul class='ltx_biblist'><li>[1] Smith et al., 2020.</li></ul></section>"
        b"</article></body></html>"
    )
    ext = extract_from_file("arxiv_sample.html", arxiv_html)
    assert "Smith et al." not in ext.full_text
    assert "\\sigma^2" not in ext.full_text
    assert "training converges" in ext.full_text

    # 3. SSE streaming endpoint emits rolling log rows + final result event
    client = TestClient(app)
    with client.stream(
        "POST",
        "/api/analyze/stream",
        json={
            "text": (
                "# Risk\n"
                "If regional demand exceeds margins, then blackout risk rises.\n"
                "Regional demand exceeds margins.\n"
                "Therefore, blackout risk rises."
            ),
            "extraction_mode": "deterministic",
        },
    ) as resp:
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers.get("content-type", "")
        events = []
        for raw_line in resp.iter_lines():
            if raw_line and raw_line.startswith("data:"):
                events.append(json.loads(raw_line[5:].strip()))

    log_events = [e for e in events if e.get("type") == "log"]
    result_events = [e for e in events if e.get("type") == "result"]
    assert len(log_events) >= 3
    assert len(result_events) == 1

    res_data = result_events[0]["data"]
    node0 = res_data["hierarchy"]["nodes"][0]
    assert node0["title"]
    assert node0["label"].startswith("N1 · ")
    assert node0["fragment_initials"]
    assert node0["fragment_preview"]
    arg0 = res_data["arguments"][0]
    assert arg0["concept_label"].startswith("N1 · ")
    assert arg0["fragment_preview"]

    # 4. File SSE streaming endpoint works cleanly
    with client.stream(
        "POST",
        "/api/analyze-file/stream",
        files={"file": ("brief.txt", b"Every human is mortal.\nSocrates is a human.\nTherefore, Socrates is mortal.", "text/plain")},
        data={"extraction_mode": "deterministic"},
    ) as resp_f:
        assert resp_f.status_code == 200
        f_events = [
            json.loads(ln[5:].strip())
            for ln in resp_f.iter_lines()
            if ln and ln.startswith("data:")
        ]
    assert any(e.get("type") == "log" and e.get("stage") == "file_parse" for e in f_events)
    assert any(e.get("type") == "result" for e in f_events)


def test_llm_schema_drift_distinct_block_grounding_and_latexml_cleanup(monkeypatch):
    """
    Regression test for arXiv HTML LaTeXML leakage + LLM schema drift where an LLM
    omits `summary_claim`/`title`, uses alternate keys (`claim`/`statement`), or
    omits/duplicates `source_blocks` across multiple nodes in the same chunk.
    """
    import json
    import premise_factory.llm_client as llm_client

    html = (
        b"<html><head><title>Code Graph Agents</title></head><body><article>"
        b"<h1>1 Introduction</h1>"
        b"<p>prompt[Prompt][List of Prompts] Coding agents spend substantial token budgets exploring repositories through text searches and code reads. "
        b"These operations return line-based fragments, often prompting additional queries to identify complete definitions and follow relationships between symbols.</p>"
        b"<p>Precomputing a persistent symbol dependency graph eliminates repeated grep traversals and delivers complete function signatures in a single lookup.</p>"
        b"<h2>2 Evaluation</h2>"
        b"<p>Across fifty benchmark repositories, graph-guided agents reduce exploration tokens by sixty percent while preserving patch accuracy.</p>"
        b"</article></body></html>"
    )
    ext = extract_from_file("arxiv_2612.html", html)
    assert "prompt[Prompt][List of Prompts]" not in ext.full_text
    assert "Coding agents spend substantial token budgets" in ext.full_text

    def fake_has_active_llm():
        return True, ""

    def fake_chat(system_prompt: str, user_prompt: str, **kwargs):
        # Simulate an Ollama model that uses alternate keys, omits title/summary_claim on node 3,
        # and stamps the exact same source_blocks onto all 3 nodes!
        payload = {
            "new_symbols": [
                {"symbol": "T", "kind": "proposition", "meaning": "Coding agents spend substantial token budgets on text searches"},
                {"symbol": "G", "kind": "proposition", "meaning": "Persistent symbol dependency graphs eliminate repeated traversals"},
                {"symbol": "R", "kind": "proposition", "meaning": "Graph-guided agents reduce exploration tokens by sixty percent"},
            ],
            "nodes": [
                {
                    "local_id": "L1",
                    "role": "foundation_premise",
                    "claim": "Coding agents spend substantial token budgets on text searches.",
                    "source_blocks": [2, 3],
                    "ast": "T",
                },
                {
                    "local_id": "L2",
                    "role": "concept_block",
                    "statement": "Persistent symbol dependency graphs eliminate repeated grep traversals.",
                    "source_blocks": [2, 3],
                    "ast": "(IMP T G)",
                },
                {
                    "local_id": "L3",
                    "role": "final_conclusion",
                    # No title and no summary_claim — must reconstruct from AST / matched block, NEVER "Extracted claim."
                    "ast": "R",
                    "supports_from": [{"source_id": "L1", "relation": "serial"}],
                },
            ],
        }
        return json.dumps(payload), {"provider": "ollama", "model": "mock-ollama"}

    monkeypatch.setattr(llm_client, "has_active_llm", fake_has_active_llm)
    monkeypatch.setattr(llm_client, "request_chat_completion", fake_chat)

    res = analyze_document(ext, extraction_mode="llm", max_chunk_chars=5500)
    nodes = res["hierarchy"]["nodes"]
    assert len(nodes) == 3

    # None of the nodes may fall back to "Extracted claim."
    for n in nodes:
        assert "extracted claim" not in n["title"].lower()
        assert "extracted claim" not in n["summary_claim"].lower()
        assert "prompt[Prompt]" not in n["source_excerpt"]
        assert "prompt[Prompt]" not in n["fragment_preview"]

    # Every node must ground to its own distinct block, title, excerpt, and section
    block_tuples = [tuple(n["source_blocks"]) for n in nodes]
    assert len(set(block_tuples)) == 3, f"Expected 3 distinct block bindings, got {block_tuples}"
    titles = [n["title"] for n in nodes]
    assert len(set(titles)) == 3, f"Expected 3 distinct titles, got {titles}"
    excerpts = [n["source_excerpt"] for n in nodes]
    assert len(set(excerpts)) == 3

    # Verify lexical grounding matched each node to its actual paragraph & section
    assert "token budgets" in nodes[0]["source_excerpt"]
    assert "symbol dependency graph" in nodes[1]["source_excerpt"]
    assert "sixty percent" in nodes[2]["source_excerpt"]
    assert nodes[2]["section"] == "2 Evaluation"


def test_resilient_json_extraction_for_deepseek_r1_and_arxiv_latex():
    from premise_factory.hierarchy import _extract_json_object, _normalize_map_payload
    from premise_factory.llm_client import strip_think_tags

    # 1. Orphan closing </think> (Ollama pre-filled <think> template) + stray {math} braces + raw LaTeX \sigma & trailing comma
    messy_r1 = (
        "Let me analyze {SWElsp} carefully before outputting JSON.\n</think>\n"
        "Here is the JSON for {x}:\n"
        '{"nodes": [{"local_id": "L1", "title": "Token Cost Bound", "summary_claim": "Cost scales as \\sigma and \\alpha.", "ast": "C",},]}'
    )
    assert "SWElsp" not in strip_think_tags(messy_r1)
    p1 = _normalize_map_payload(_extract_json_object(messy_r1))
    assert p1 is not None and len(p1["nodes"]) == 1
    assert "\\sigma" in p1["nodes"][0]["summary_claim"]

    # 2. Top-level JSON array instead of object
    arr_reply = '[{"local_id": "L1", "title": "Graph Index", "summary_claim": "Symbol index cuts reads.", "ast": "G"}]'
    p2 = _normalize_map_payload(_extract_json_object(arr_reply))
    assert p2 is not None and len(p2["nodes"]) == 1

    # 3. Alternate top-level key `logic_nodes`
    alt_reply = '{"logic_nodes": [{"local_id": "L1", "title": "LSP Cache", "summary_claim": "LSP lookup returns full definitions.", "ast": "L"}]}'
    p3 = _normalize_map_payload(_extract_json_object(alt_reply))
    assert p3 is not None and len(p3["nodes"]) == 1

    # 4. Truncated mid-JSON output salvages completed nodes
    truncated_reply = (
        '{"nodes": ['
        '{"local_id": "L1", "title": "Search Overhead", "summary_claim": "Text search wastes tokens.", "ast": "T"},'
        '{"local_id": "L2", "title": "Symbol Enrichment", "summary_claim": "SWElsp enriches outputs.", "ast": "S"},'
        '{"local_id": "L3", "title": "Incomplete Node", "summary_claim": "Cut off mid-sent'
    )
    p4 = _normalize_map_payload(_extract_json_object(truncated_reply))
    assert p4 is not None and len(p4["nodes"]) == 2
    assert p4.get("_recovered_truncated") is True


def test_wikipedia_url_uses_mediawiki_api_and_strips_boilerplate(monkeypatch):
    import httpx
    from premise_factory.text_extractor import extract_from_url

    captured = {}

    class FakeResp:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return {
                "parse": {
                    "title": "Universal basic income",
                    "displaytitle": "Universal basic income",
                    "text": (
                        "<h2>Arguments<span class='mw-editsection'>[edit]</span></h2>"
                        "<p>Universal basic income guarantees regular cash transfers to every citizen<sup class='reference'>[1]</sup>.</p>"
                        "<div class='reflist'><ol class='references'><li>Citation 1</li></ol></div>"
                    ),
                }
            }

    class FakeClient:
        def __init__(self, *args, **kwargs):
            captured["headers"] = kwargs.get("headers") or {}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, url, params=None):
            captured["url"] = url
            captured["params"] = params
            return FakeResp()

    monkeypatch.setattr(httpx, "Client", FakeClient)

    res = extract_from_url("https://en.wikipedia.org/wiki/Universal_basic_income")
    assert captured["url"] == "https://en.wikipedia.org/w/api.php"
    assert captured["params"]["action"] == "parse"
    assert captured["params"]["page"] == "Universal_basic_income"
    assert "https://" in captured["headers"].get("User-Agent", "")
    assert res.title == "Universal basic income"
    assert "wikimedia_api" in res.extractor_used
    assert "[edit]" not in res.full_text
    assert "[1]" not in res.full_text
    assert "Citation 1" not in res.full_text
    assert "Universal basic income guarantees regular cash transfers" in res.full_text


def test_arxiv_imrad_chapter_profile_chunking_and_thesis_anchor(monkeypatch):
    import json
    from premise_factory.academic_profile import analyze_academic_structure
    from premise_factory.hierarchy import chunk_document_blocks
    import premise_factory.llm_client as llm_client

    arxiv_html = (
        b"<html><head><title>SWElsp Paper</title></head><body><article>"
        b"<div class='ltx_abstract'><h6>Abstract</h6>"
        b"<p>We propose SWElsp, a symbol-indexed navigation layer that reduces coding agent token budgets by 60%.</p></div>"
        b"<h2>1 Introduction</h2>"
        b"<p>Coding agents waste tokens on repeated text searches across large repositories.</p>"
        b"<h2>2 Related Work</h2>"
        b"<p>Prior retrieval methods rely on flat grep or chunked embeddings without symbol graphs.</p>"
        b"<h2>3 Methodology</h2>"
        b"<p>SWElsp indexes language-server symbol graphs so one query returns complete definitions and callers.</p>"
        b"<h2>4 Experiments</h2>"
        b"<p>Across 50 repositories, SWElsp cuts exploration tokens by 60% while maintaining patch accuracy.</p>"
        b"<h2>5 Limitations</h2>"
        b"<p>Dynamic languages without language-server support require lexical fallback.</p>"
        b"<h2>6 Conclusion</h2>"
        b"<p>Therefore, symbol-indexed navigation makes coding agents substantially more token-efficient.</p>"
        b"<h2>Acknowledgments</h2>"
        b"<p>We thank grant #99999 for compute funding.</p>"
        b"</article></body></html>"
    )
    ext = extract_from_file("arxiv_2612.29124v1.html", arxiv_html)
    ext.source_name = "https://arxiv.org/html/2612.29124v1"

    profile = analyze_academic_structure(ext)
    assert profile.is_academic is True
    assert profile.is_arxiv is True
    assert profile.arxiv_id == "2612.29124v1"
    assert "SWElsp" in profile.abstract_text
    assert "Acknowledgments" in profile.skipped_sections

    # Chapter-aware chunking skips Acknowledgments and splits cleanly by chapter role
    chunks = chunk_document_blocks(ext, max_chunk_chars=5500, academic_profile=profile)
    chunk_roles = [c.paper_role for c in chunks]
    assert "skip" not in chunk_roles
    assert "abstract" in chunk_roles
    assert "introduction" in chunk_roles
    assert "related_work" in chunk_roles
    assert "methodology" in chunk_roles
    assert "experiments" in chunk_roles
    assert "conclusion" in chunk_roles
    # Verify Acknowledgments text was excluded from all chunks
    all_chunk_text = "\n".join(b.text for c in chunks for b in c.blocks)
    assert "grant #99999" not in all_chunk_text

    # Verify Map prompts receive Abstract Thesis Anchor + chapter-specific guidance, and Reduce uses Research Arc
    seen_prompts = []

    def fake_has_active_llm():
        return True, ""

    def fake_chat(system_prompt: str, user_prompt: str, **kwargs):
        seen_prompts.append(user_prompt)
        if "CURRENT CHUNK CONTENT" in user_prompt:
            if "CHAPTER ROLE: ABSTRACT" in user_prompt:
                return json.dumps({
                    "nodes": [{"local_id": "L1", "role": "foundation_premise", "title": "SWElsp Proposal", "summary_claim": "SWElsp uses symbol-indexed navigation.", "ast": "M"}]
                }), {"provider": "ollama", "model": "mock"}
            if "CHAPTER ROLE: METHODOLOGY" in user_prompt:
                return json.dumps({
                    "nodes": [{"local_id": "L1", "role": "concept_block", "title": "Symbol Graph Cuts Tokens", "summary_claim": "If SWElsp uses symbol-indexed navigation, then token usage drops.", "ast": "(IMP M E)"}]
                }), {"provider": "ollama", "model": "mock"}
            if "CHAPTER ROLE: CONCLUSION" in user_prompt:
                return json.dumps({
                    "nodes": [{"local_id": "L1", "role": "final_conclusion", "title": "Agents Become Token-Efficient", "summary_claim": "Token usage drops.", "ast": "E", "supports_from": [{"source_id": "N1", "relation": "linked"}, {"source_id": "N2", "relation": "linked"}]}]
                }), {"provider": "ollama", "model": "mock"}
            return json.dumps({
                "nodes": [{"local_id": "L1", "role": "evidence", "title": "Chapter Finding", "summary_claim": "Supporting observation.", "ast": "O"}]
            }), {"provider": "ollama", "model": "mock"}
        # Reduce pass
        return json.dumps({
            "symbol_merges": [],
            "synthesis_nodes": [],
            "cross_chunk_edges": [],
            "final_conclusion_node_id": "N7",
            "executive_chain": "SWElsp symbol indexing (Abstract/Method) is confirmed by experiments and establishes token efficiency (Conclusion).",
        }), {"provider": "ollama", "model": "mock"}

    monkeypatch.setattr(llm_client, "has_active_llm", fake_has_active_llm)
    monkeypatch.setattr(llm_client, "request_chat_completion", fake_chat)

    res = analyze_document(ext, extraction_mode="llm", max_chunk_chars=5500)
    h = res["hierarchy"]
    assert h["academic_profile"]["is_academic"] is True
    assert h["academic_profile"]["is_arxiv"] is True
    assert any("RESEARCH PAPER THESIS ANCHOR (ABSTRACT)" in p for p in seen_prompts)
    assert any("CHAPTER ROLE: RELATED WORK" in p for p in seen_prompts)
    assert any("EXTRACTED LOGIC NODES BY RESEARCH PAPER CHAPTER ARC" in p for p in seen_prompts)
    # Every node has a classified paper_role
    roles_on_nodes = {n.get("paper_role") for n in h["nodes"]}
    assert "methodology" in roles_on_nodes
    assert "conclusion" in roles_on_nodes


def test_curation_artifact_detection_and_logic_reformulation(monkeypatch):
    import json
    from premise_factory.hierarchy import detect_artifact_like_claim
    import premise_factory.llm_client as llm_client

    # 1. Artifact detector flags headings/captions/short labels, not real propositions
    assert detect_artifact_like_claim("4.2 Symbol-based Output Enrichment.", section="4.2 Symbol-based Output Enrichment") is not None
    assert detect_artifact_like_claim("Table 1: Evaluation Results.", section="Experiments") is not None
    assert detect_artifact_like_claim("Appendix A.", section="Appendix") is not None
    assert detect_artifact_like_claim("Symbol indexing reduces agent token budgets by sixty percent.", section="Experiments") is None

    # 2. Simulate an extraction containing a valid chain + a section-title artifact + a contradicting node
    def fake_has_active_llm():
        return True, ""

    def fake_chat(system_prompt: str, user_prompt: str, **kwargs):
        if "CURRENT CHUNK CONTENT" in user_prompt:
            return json.dumps({
                "new_symbols": [
                    {"symbol": "P", "kind": "proposition", "meaning": "Symbol graph is indexed"},
                    {"symbol": "Q", "kind": "proposition", "meaning": "Exploration token usage drops"},
                    {"symbol": "A", "kind": "proposition", "meaning": "4.2 Symbol-based Output Enrichment"},
                    {"symbol": "Z", "kind": "proposition", "meaning": "Figure 1"},
                ],
                "nodes": [
                    {
                        "local_id": "L1",
                        "role": "foundation_premise",
                        "title": "Symbol Graph Indexed",
                        "section": "Methodology",
                        "summary_claim": "The symbol graph is indexed.",
                        "ast": "P",
                    },
                    {
                        "local_id": "L2",
                        "role": "concept_block",
                        "title": "Indexing Cuts Tokens",
                        "section": "Methodology",
                        "summary_claim": "If the symbol graph is indexed, then exploration token usage drops.",
                        "ast": "(IMP P Q)",
                    },
                    {
                        "local_id": "L3",
                        "role": "foundation_premise",
                        "title": "4.2 Symbol-based Output Enrichment",
                        "section": "4.2 Symbol-based Output Enrichment",
                        "summary_claim": "4.2 Symbol-based Output Enrichment.",
                        "ast": "A",
                    },
                    {
                        "local_id": "L4",
                        "role": "counter_premise",
                        "title": "Contradicting Claim",
                        "section": "Noise",
                        "summary_claim": "The symbol graph is not indexed.",
                        "ast": "(NOT P)",
                    },
                    {
                        "local_id": "L5",
                        "role": "final_conclusion",
                        "title": "Token Usage Drops",
                        "section": "Conclusion",
                        "summary_claim": "Exploration token usage drops.",
                        "ast": "Q",
                        "internal_premises": [
                            {"raw_text": "Figure 1:", "simplified_text": "Figure 1.", "ast": "Z"}
                        ],
                        "supports_from": [
                            {"source_id": "L1", "relation": "linked"},
                            {"source_id": "L2", "relation": "linked"},
                        ],
                    },
                ],
            }), {"provider": "ollama", "model": "mock"}
        return json.dumps({
            "symbol_merges": [],
            "synthesis_nodes": [],
            "cross_chunk_edges": [],
            "final_conclusion_node_id": "N5",
            "executive_chain": "Indexed symbol graph drives token reduction.",
        }), {"provider": "ollama", "model": "mock"}

    monkeypatch.setattr(llm_client, "has_active_llm", fake_has_active_llm)
    monkeypatch.setattr(llm_client, "request_chat_completion", fake_chat)

    doc = extract_from_text("The symbol graph is indexed. Exploration token usage drops.")
    initial = analyze_document(doc, extraction_mode="llm")

    # Initially: N3 & N5.P1 are flagged as artifacts, and N1 vs N4 causes SAT INCONSISTENT!
    init_nodes = {n["node_id"]: n for n in initial["hierarchy"]["nodes"]}
    assert init_nodes["N3"]["artifact_warning"] is not None
    assert init_nodes["N5"]["internal_premises"][0]["artifact_warning"] is not None
    assert initial["hierarchy"]["global_audit"]["verdict"] == "INCONSISTENT"
    assert init_nodes["N4"]["has_contradiction"] is True

    # 3. Reformulate via POST /api/reformulate excluding artifact N3, contradicting N4, and noisy premise N5.P1
    client = TestClient(app)
    resp = client.post(
        "/api/reformulate",
        json={
            "analysis": initial,
            "excluded_node_ids": ["N3", "N4"],
            "excluded_premise_ids": ["N5.P1"],
        },
    )
    assert resp.status_code == 200
    curated = resp.json()

    # Contradiction resolved -> Global SAT flips from INCONSISTENT to VALID!
    assert curated["hierarchy"]["global_audit"]["verdict"] == "VALID"
    assert curated["hierarchy"]["global_audit"]["consistent"] is True
    active_ids = [n["node_id"] for n in curated["hierarchy"]["nodes"]]
    assert active_ids == ["N1", "N2", "N5"]

    # Unused artifact symbols A and Z pruned from entity_registry!
    kept_syms = {e["symbol"] for e in curated["entity_registry"]}
    assert "P" in kept_syms and "Q" in kept_syms
    assert "A" not in kept_syms and "Z" not in kept_syms

    # N5 local proof succeeds cleanly via MP with Lemma citations
    n5 = next(n for n in curated["hierarchy"]["nodes"] if n["node_id"] == "N5")
    assert n5["local_verification"]["verdict"] == "VALID"
    assert n5["local_verification"]["proof"]["proved"] is True
    assert n5["internal_premises"] == []

    # 4. Re-checking all nodes (empty exclusions) restores all 5 original nodes cleanly!
    resp_restore = client.post(
        "/api/reformulate",
        json={"analysis": curated, "excluded_node_ids": [], "excluded_premise_ids": []},
    )
    assert resp_restore.status_code == 200
    assert len(resp_restore.json()["hierarchy"]["nodes"]) == 5


def test_conclusion_projection_sandbox_and_alternate_views(monkeypatch):
    import json
    import premise_factory.llm_client as llm_client

    client = TestClient(app)

    propositions = [
        {"symbol": "L", "kind": "proposition", "meaning": "Repository has LSP support"},
        {"symbol": "F", "kind": "proposition", "meaning": "Lexical grep fallback is triggered"},
        {"symbol": "S", "kind": "proposition", "meaning": "Symbol graph indexing is enabled"},
        {"symbol": "T", "kind": "proposition", "meaning": "Exploration token cost drops"},
        {"symbol": "A", "kind": "proposition", "meaning": "Agent stays within latency budget"},
        {"symbol": "D", "kind": "proposition", "meaning": "Automated deployment is approved"},
        {"symbol": "X", "kind": "proposition", "meaning": "Multi-repo cache is warm"},
        {"symbol": "Y", "kind": "proposition", "meaning": "Cross-repo lookup is instantaneous"},
    ]

    # 1. Test /api/parse-premise with both Copi/AST and natural English reusing existing symbols
    r_parse_sym = client.post(
        "/api/parse-premise",
        json={"text": "A ⊃ D", "propositions": propositions},
    )
    assert r_parse_sym.status_code == 200
    assert r_parse_sym.json()["ast"] == "(IMP A D)"
    assert "automated deployment is approved" in r_parse_sym.json()["simplified_text"].lower()

    r_parse_nl = client.post(
        "/api/parse-premise",
        json={"text": "If exploration token cost drops, then automated deployment is approved.", "propositions": propositions},
    )
    assert r_parse_nl.status_code == 200
    assert r_parse_nl.json()["ast"] == "(IMP T D)"

    # 2. Project formal conclusions, sub-conclusions, alternate views, hypotheticals, and counterfactuals
    premises = [
        {"id": "P1", "included": True, "ast": "(IMP L S)"},
        {"id": "P2", "included": True, "ast": "(IMP S T)"},
        {"id": "P3", "included": True, "ast": "(IMP T A)"},
        {"id": "P4", "included": True, "ast": "(OR L F)"},
        {"id": "P5", "included": True, "ast": "L"},
        {"id": "P6", "included": True, "ast": "(IMP X Y)"},
        {"id": "P7", "included": False, "ast": "(IMP A D)"},  # Unchecked initially
    ]

    r_proj = client.post(
        "/api/project-conclusions",
        json={
            "propositions": propositions,
            "premises": premises,
            "perspective": "deductive",
            "use_llm": False,
        },
    )
    assert r_proj.status_code == 200
    proj = r_proj.json()
    assert proj["audit"]["consistent"] is True

    # Must derive S, T, A (and NOT D since P7 is unchecked)
    all_derived_asts = {c["ast"] for c in (proj["primary_conclusions"] + proj["sub_conclusions"])}
    assert "S" in all_derived_asts
    assert "T" in all_derived_asts
    assert "A" in all_derived_asts
    assert "D" not in all_derived_asts
    assert any(c["ast"] == "A" and c["proof"]["proved"] is True for c in proj["primary_conclusions"])

    # Alternate views should include contrapositives / disjunctive reframings
    assert len(proj["alternate_views"]) >= 1

    # Hypotheticals should discover that assuming X unlocks Y (from P6: X -> Y)
    assert any(
        h["assumption_ast"] == "X" and any(u["ast"] == "Y" for u in h["unlocked_conclusions"])
        for h in proj["hypothetical_conclusions"]
    )

    # Counterfactuals should discover that flipping P5 (L -> ~L) unlocks F via DS on (L v F)!
    assert any(
        cf["premise_id"] == "P5"
        and cf["flipped_ast"] == "(NOT L)"
        and any(u["ast"] == "F" for u in cf["emergent_conclusions"])
        for cf in proj["counterfactuals"]
    )

    # 3. Enable P7 (A -> D) and re-project -> D is now newly derived!
    premises[-1]["included"] = True
    r_proj2 = client.post(
        "/api/project-conclusions",
        json={"propositions": propositions, "premises": premises, "perspective": "strategic", "use_llm": False},
    )
    assert r_proj2.status_code == 200
    proj2 = r_proj2.json()
    all_derived_2 = {c["ast"] for c in (proj2["primary_conclusions"] + proj2["sub_conclusions"])}
    assert "D" in all_derived_2

    # 4. Test LLM Alternate-Perspective synthesis with strict SAT classification
    monkeypatch.setattr(llm_client, "has_active_llm", lambda: (True, ""))

    def fake_llm(system_prompt: str, user_prompt: str, **kwargs):
        return json.dumps({
            "projections": [
                {
                    "title": "Deployment Approved",
                    "english": "Automated deployment is approved.",
                    "ast": "D",
                    "perspective_tag": "strategic",
                    "rationale": "Follows from LSP support through token and latency gains.",
                    "required_bridge_ast": None,
                    "required_bridge_english": None,
                },
                {
                    "title": "Instant Lookup Under Warm Cache",
                    "english": "Cross-repo lookup is instantaneous.",
                    "ast": "Y",
                    "perspective_tag": "strategic",
                    "rationale": "Requires assuming the multi-repo cache is warm.",
                    "required_bridge_ast": "X",
                    "required_bridge_english": "Multi-repo cache is warm.",
                },
                {
                    "title": "No LSP Support",
                    "english": "Repository does not have LSP support.",
                    "ast": "(NOT L)",
                    "perspective_tag": "contrarian",
                    "rationale": "Contradicts premise P5.",
                    "required_bridge_ast": None,
                    "required_bridge_english": None,
                },
            ]
        }), {"provider": "ollama", "model": "mock"}

    monkeypatch.setattr(llm_client, "request_chat_completion", fake_llm)
    r_llm_proj = client.post(
        "/api/project-conclusions",
        json={"propositions": propositions, "premises": premises, "perspective": "strategic", "use_llm": True},
    )
    assert r_llm_proj.status_code == 200
    llm_items = {x["title"]: x for x in r_llm_proj.json()["llm_perspectives"]}
    assert llm_items["Deployment Approved"]["sat_status"] == "STRICTLY_ENTAILED"
    assert llm_items["Instant Lookup Under Warm Cache"]["sat_status"] == "ENTAILED_WITH_BRIDGE"
    assert llm_items["No LSP Support"]["sat_status"] == "CONFLICTS_WITH_PREMISES"
