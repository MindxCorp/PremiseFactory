# PremiseFactory

[![License: AGPL v3](https://img.shields.io/badge/License-AGPL_v3-blue.svg)](https://www.gnu.org/licenses/agpl-3.0)

**PremiseFactory** is a standalone multi-layer logical extraction, hierarchical argument mapping, and formal verification workbench built around **Copi's Symbolic Logic** and **SymPy SAT** verification.

> **Why PremiseFactory? Key Use Cases**
>
> - **Logical Analysis & Auditing of Content**: Decompose essays, policy briefs, legal arguments, Wikipedia articles, and lengthy arXiv research papers (`.pdf`, `.docx`, `.txt`, `.md`, `.html`, `.rtf`, `.json`, `.csv`, or live URLs) into clean logical premises, hierarchical sub-conclusions, formal Copi proofs, and document-wide contradiction / gap audits.
> - **Prompt Development from Initial Text, Documents, or URLs**: Distill noisy source material into compact, hallucination-resistant **Macro Chains of Thought**, canonical **Entity & Symbol Legends**, and curated premise sets that can be copied or exported (Markdown / JSON) as high-precision, logically structured context and constraints for downstream LLM prompt engineering.
> - **What-If & Alternate-View Reasoning**: Use the **Conclusion Projection Sandbox** to add, remove, toggle, or negate propositions and premises to project possible conclusions, sub-conclusions, contrapositive reframings, unlockable hypotheticals, and counterfactual outcomes.

---

## Core Capabilities

### 1. Context-Preserving Ingestion (Text, Files, ArXiv & Wikipedia URLs)
- Ingests raw prose, uploaded files (`.pdf`, `.docx`, `.txt`, `.md`, `.html`, `.rtf`, `.json`, `.csv`), or remote web URLs while preserving headings, sections, paragraphs, lists, and page numbers.
- **ArXiv / Academic Paper Pipeline**: Automatically detects arXiv papers (auto-upgrading `/abs/<id>` URLs to full-paper `/html/<id>` when available), isolates LaTeXML abstracts as a **Research Paper Thesis Anchor**, strips bibliography/author/acknowledgment boilerplate and leaked LaTeXML macros, and classifies chapters into canonical IMRaD roles (`Abstract`, `Introduction`, `Related Work`, `Methodology`, `Experiments`, `Limitations`, `Conclusion`).
- **Wikipedia API Support**: Automatically routes `*.wikipedia.org/wiki/<Title>` URLs through the official MediaWiki Action API and strips citation/navigation boilerplate.

### 2. Chunked Map-Reduce LLM Extraction & Live Rolling Progress Log
- Handles arbitrarily large documents with heading- and chapter-aware chunking (`3.5k`, `5.5k`, or `10k` character budgets) and a **Rolling Symbol Ledger** that maintains consistent symbols across the entire document.
- Works **100% offline** with the built-in deterministic Copi engine (`LLM_PROVIDER=none`) or with an optional **Ollama**, **OpenAI**, **Anthropic**, or **Custom OpenAI-compatible** endpoint (`LLM Settings`).
- Resilient JSON/AST parsing with LaTeX backslash repair, DeepSeek-R1 `<think>` handling, automatic dynamic Ollama `num_ctx` sizing, single-claim AST fallback repair, and **Server-Sent Events (SSE)** live rolling progress logs with elapsed timing and one-click **Cancel**.

### 3. Hierarchical Concept-Block DAG & Chain-of-Thought Visualizer
- Represents documents as tiered **Concept-Block Logic Nodes (`LogicNode`)** rather than flat sentence dumps—each tagged with a readable concept title, mnemonic initials (`§`), paragraph lead fragment (`¶ "..."`), section/chunk provenance, and full recorded source text on **Inspect**.
- Interactive SVG Bezier dependency graph supporting **By Chapter Arc (IMRaD)** and **By Proof Depth** layouts, bottom-up / top-down orientation flip, hover lineage tracing, critical-spine filtering, and **Full** vs. **Macro Chain** granularity toggles on Output 1 & Output 2.

### 4. Human-in-the-Loop Premise Curation & Instant Logic Reformulation
- Uncheck any swept-up artifact (section titles, figure/table labels, short stubs) or contradicting node/internal premise right inside the Hierarchy tab—assisted by automatic **`🏷️ Artifact?`** flags, **🧹 Uncheck Artifacts**, and **⚡ Uncheck Contradicting** bulk actions.
- Click **🔄 Reformulate Logic** (`POST /api/reformulate`) to instantaneously rewire transitive links, prune orphan symbols, and recompute every truth table, Copi proof, Global SAT audit, and output view without re-running the LLM.

### 5. 🔮 Conclusion Projection Sandbox (Possible & Alternate Conclusions)
- Dedicated interactive sandbox tab (`ui/js/projection_sandbox.js` + `premise_factory/projection_engine.py`) to test **"what else follows?"** from any set of propositions and premises:
  - **Sync from Extraction** (pulls your curated document propositions & premises) or **Load Sample** / build from scratch.
  - **Add, remove, toggle (`☑`), or negate (`~ Flip`)** propositions and premises using either plain English or direct Copi/AST syntax (`~`, `•`, `∨`, `⊃`, `≡`).
  - Projects six structured views:
    1. **🎯 Primary Projected Conclusions** (multi-step terminal conclusions, formally proved with expandable Copi derivations),
    2. **🧩 Intermediate Sub-Conclusions** (Depth-1 building-block inferences),
    3. **🔄 Alternate Logical Views** (Contrapositives `Trans`, De Morgan `DeM`, Disjunctive Reframings `Impl`, Biconditional Decompositions `Equiv`),
    4. **🌉 Hypothetical / Unlockable Conclusions** (identifies single consistent assumptions/bridges that unlock downstream conclusions, with one-click **➕ Add Assumption**),
    5. **🔀 Counterfactual What-If Projections** (flips base premises to surface emergent alternate conclusions via Modus Tollens / Disjunctive Syllogism, with one-click **🔀 Apply Flip**),
    6. **🧠 Optional LLM Alternate-Perspective Synthesis** (`Deductive`, `Strategic`, `Skeptical`, `Contrarian`, or custom angle), with every LLM claim strictly SAT-classified as `STRICTLY ENTAILED`, `ENTAILED WITH BRIDGE`, `PLAUSIBLE HYPOTHESIS`, or `CONFLICTS WITH PREMISES`.

### 6. Formal Copi Verification & Global SAT Audit
- Bidirectional parser accepting Copi notation (`~`, `•`, `∨`, `⊃`, `≡`, `(x)`, `(∃x)`), canonical S-expression ASTs (`(IMP P Q)`), and normalized ASCII tokens.
- Automated natural deduction across **all 19 Copi Rules** (Part A Rules of Inference + Part B Rules of Replacement) + **Universal Instantiation (UI)** + **Conditional Proof (CP)** + **Indirect Proof / Reductio (IP)** + **Lemma citations**.
- $2^n$ Copi truth tables with critical-row / counterexample highlighting plus document-wide **SymPy SAT** audits computing **Minimal Unsatisfiable Cores** (exact conflicting nodes) and **Minimal Supporting Premise Cores**.

---

## Quick Start (Windows)

Double-click or run from a terminal:

```bat
start.bat
```

`start.bat` will:
1. Detect a local `.venv` (if present) or system Python (`3.10+`).
2. Verify and install dependencies from `requirements.txt` if needed.
3. Start the FastAPI + Uvicorn server on `http://127.0.0.1:8090` (configurable via `.env`).
4. Automatically open the PremiseFactory UI in your default browser.

### Manual Launch (Cross-Platform)

```bash
pip install -r requirements.txt
python run.py
```

Optional flags:
- `--host 127.0.0.1`
- `--port 8090`
- `--reload` (auto-reload during development)
- `--no-browser` (start headless without opening a browser tab)

---

## Architecture

PremiseFactory is structured as a decoupled, extensible standalone app:

```text
PremiseFactory/
├── start.bat                      # One-click Windows local launcher
├── run.py                         # CLI entry point (Uvicorn + browser launch)
├── requirements.txt               # Standalone Python dependencies
├── .env.example                   # Optional host/port & LLM configuration template
├── premise_factory/               # Core Python package
│   ├── config.py                  # Paths, server defaults, .env loading
│   ├── text_extractor.py          # Layer 1: Text / File / URL / ArXiv HTML / MediaWiki extraction
│   ├── academic_profile.py        # IMRaD academic/ArXiv chapter classifier & thesis anchor
│   ├── pipeline.py                # Layer 2: Premise simplification, entity registry & orchestration
│   ├── hierarchy.py               # Concept-Block DAG, chunked Map-Reduce LLM, curation & reformulation
│   ├── projection_engine.py       # Possible conclusions, alternate views, hypotheticals & counterfactuals
│   ├── copi_engine.py             # Layer 3: Copi AST, 19 Rules + UI + CP + IP, Truth Tables & Global SAT
│   ├── llm_client.py              # Optional standalone LLM client (Ollama/OpenAI/Anthropic/Custom)
│   ├── state_store.py             # Local JSON workspace persistence (data/workspace_state.json)
│   ├── router.py                  # Modular FastAPI REST + SSE API router (/api/*)
│   └── server.py                  # FastAPI application factory & static UI hosting
├── ui/                            # Standalone modular frontend workbench
│   ├── index.html                 # App shell, live progress log panel & extensible workspace tabs
│   ├── css/
│   │   ├── theme.css              # Design tokens, buttons, forms, modals
│   │   └── workbench.css          # Workbench grid, DAG cards, curation bar, projection sandbox
│   └── js/
│       ├── api.js                 # Centralized REST + SSE stream client
│       ├── state.js               # localStorage + server workspace state sync
│       ├── renderers.js           # Truth tables, Copi proofs (with CP/IP bars), layers & Markdown export
│       ├── hierarchy_view.js      # Interactive Concept-Block DAG, Chapter Arc & Curation UI
│       ├── projection_sandbox.js  # Interactive Conclusion Projection Sandbox UI
│       └── app.js                 # App controller + `PremiseFactoryUI` tab/view extension registry
└── tests/
    └── test_premise_factory.py    # Unit & FastAPI integration test suite
```

---

## Key REST & Streaming Endpoints

- `POST /api/analyze` & `POST /api/analyze/stream` — Extract & verify raw text or URL (JSON or live SSE progress stream).
- `POST /api/analyze-file` & `POST /api/analyze-file/stream` — Upload and analyze documents (`.pdf`, `.docx`, `.html`, `.txt`, `.md`, `.rtf`, `.json`, `.csv`).
- `POST /api/reformulate` — Recompute DAG, proofs, SAT audit, symbol table, and outputs after unchecking artifacts or contradicting nodes.
- `POST /api/parse-premise` — Parse a natural-language or Copi/AST sandbox premise against an existing proposition legend.
- `POST /api/project-conclusions` — Project primary conclusions, sub-conclusions, alternate logical views, unlockable hypotheticals, counterfactuals, and optional SAT-verified LLM perspectives.
- `POST /api/evaluate-symbolic` & `POST /api/apply-rule` — Direct symbolic truth-table/proof evaluator and interactive 19-Rule sandbox.
- `GET/POST/DELETE /api/state` & `GET/POST /api/llm/config` — Local workspace persistence and optional LLM provider settings.

---

## Running Tests

```bash
pytest -v
```

---

## License

PremiseFactory is free software licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)** — see the [LICENSE](LICENSE) file for full details.
