/**
 * PremiseFactory Standalone Application Controller (ui/js/app.js)
 *
 * Provides a clean, extensible UI framework with:
 * - Declarative input & workspace view switching (extensible via `PremiseFactoryUI.registerWorkspaceTab`)
 * - Multi-source ingestion (Text, File Drop/Upload, URL)
 * - Synchronized Dual Output Workbench (Simplified Premises + Copi/AST/ASCII Symbols)
 * - Direct Symbolic Evaluator & Interactive 19-Rule Sandbox
 * - Export utilities (Markdown Report & Structured JSON)
 * - Standalone Optional LLM Engine Settings modal
 */

import { api } from "./api.js";
import { HierarchyVisualizer } from "./hierarchy_view.js";
import { ConclusionProjectionSandbox } from "./projection_sandbox.js";
import { WorkspaceStateManager } from "./state.js";
import {
  buildMarkdownReport,
  escapeHtml,
  renderEntityChipsHtml,
  renderLayersInspectorHtml,
  renderProofsHtml,
  renderReferenceCatalogHtml,
  renderSingleProofHtml,
  renderSingleTruthTableHtml,
  renderTruthTablesHtml,
} from "./renderers.js";

const PRESETS = {
  socrates: `As far as we know, every human is mortal.
We know that Socrates is a human.
And so, Socrates is definitely mortal.`,

  chained: `# System Failover Audit
If the primary database loses quorum, then the cluster enters read-only mode.
In fact, the primary database loses quorum.
Therefore, the cluster enters read-only mode.

# Escalation Policy
If the cluster enters read-only mode, then the failover coordinator promotes the replica.
If the failover coordinator promotes the replica, then client writes resume safely.
Consequently, the failover coordinator promotes the replica.
In conclusion, client writes resume safely.`,

  policy_brief: `# Section 1: Grid Reliability Risk
As far as we know, regional peak demand has exceeded legacy transmission margins for three consecutive summers.
If regional peak demand exceeds transmission margins, then summer blackout risk rises sharply.
In fact, regional peak demand exceeds transmission margins.
Therefore, summer blackout risk rises sharply.

# Section 2: Storage Deployment Case
Clearly, utility planners debate many short-term operational fixes, though long-duration storage remains central.
If summer blackout risk rises sharply, then the regulator mandates grid-scale battery reserves.
If the regulator mandates grid-scale battery reserves, then interconnection queues must be modernized.
Thus, the regulator mandates grid-scale battery reserves.

# Section 3: Final Capital Recommendation
If interconnection queues must be modernized, then the utility authorizes the grid modernization bond.
Consequently, interconnection queues must be modernized.
In conclusion, the utility authorizes the grid modernization bond.`,

  copi_rules: `Premise 1: If the encryption key is rotated, then the session token expires.
Premise 2: The session token does not expire.
Premise 3: Either the encryption key is rotated or the audit alarm triggers.
Therefore, the audit alarm triggers.`,

  fallacy: `As far as we know, if it rains heavily, then the street gets wet.
We know that the street gets wet.
Therefore, it rains heavily.`,
};

const stateManager = new WorkspaceStateManager("workbench");
let hierarchyVisualizer = null;
let projectionSandbox = null;

const appState = {
  activeInputTab: "text",
  activePremisesView: "full",
  activeSymbolicView: "combined",
  activeWorkspaceTab: "hierarchy",
  selectedFile: null,
  selectedFileInfo: null,
  lastAnalysis: null,
  llmConfig: null,
};

// =============================================================================
// Extensible UI Extension Registry (for future feature modules)
// =============================================================================

const extensionRegistry = {
  /**
   * Registers a new tab & pane into the Deep Analysis Workspace dynamically.
   * Example: PremiseFactoryUI.registerWorkspaceTab({ id: "graph", label: "Graph", render: (el, data) => ... })
   */
  registerWorkspaceTab({ id, label, initialHtml = "", onData = null }) {
    const tabsBar = document.getElementById("pf-workspace-tabs");
    const wsCard = tabsBar?.closest("section");
    if (!tabsBar || !wsCard || document.getElementById(`ws-pane-${id}`)) return;

    const btn = document.createElement("button");
    btn.className = "pf-tab-btn";
    btn.dataset.wsTab = id;
    btn.setAttribute("role", "tab");
    btn.textContent = label;
    btn.addEventListener("click", () => switchWorkspaceTab(id));
    tabsBar.appendChild(btn);

    const pane = document.createElement("div");
    pane.id = `ws-pane-${id}`;
    pane.className = "pf-workspace-pane";
    pane.innerHTML = initialHtml;
    wsCard.appendChild(pane);

    if (typeof onData === "function") {
      this._dataListeners.push((data) => onData(pane, data));
      if (appState.lastAnalysis) onData(pane, appState.lastAnalysis);
    }
  },
  _dataListeners: [],
  getState: () => ({ ...appState }),
  api,
};

window.PremiseFactoryUI = extensionRegistry;

// =============================================================================
// DOM Helpers & Status Banner
// =============================================================================

const $ = (id) => document.getElementById(id);

function showBanner(type, htmlMessage) {
  const banner = $("pf-status-banner");
  banner.className = `pf-status-banner ${type}`;
  banner.innerHTML = htmlMessage;
  banner.classList.remove("hidden");
}

function hideBanner() {
  $("pf-status-banner").classList.add("hidden");
}

function updateActionButtons() {
  const hasAnalysis = Boolean(appState.lastAnalysis);
  const hasPremises = ($("pf-output-premises")?.value || "").trim().length > 0;
  $("pf-btn-export-md").disabled = !hasAnalysis && !hasPremises;
  $("pf-btn-export-json").disabled = !hasAnalysis;
  $("pf-btn-load-evaluator").disabled = !hasAnalysis;
}

function buildSnapshot() {
  return {
    activeInputTab: appState.activeInputTab,
    activePremisesView: appState.activePremisesView,
    activeSymbolicView: appState.activeSymbolicView,
    activeWorkspaceTab: appState.activeWorkspaceTab,
    textInput: $("pf-text-input")?.value || "",
    urlInput: $("pf-url-input")?.value || "",
    extractionMode: $("pf-extraction-mode")?.value || "auto",
    maxChunkChars: $("pf-chunk-size")?.value || "5500",
    selectedFileInfo: appState.selectedFileInfo,
    outputPremises: $("pf-output-premises")?.value || "",
    outputSymbolic: $("pf-output-symbolic")?.value || "",
    customPremises: $("pf-custom-premises")?.value || "",
    customConclusion: $("pf-custom-conclusion")?.value || "",
    sbInfLines: $("sb-inf-lines")?.value || "",
    sbInfGoal: $("sb-inf-goal")?.value || "",
    sbRepFormula: $("sb-rep-formula")?.value || "",
    sbRepRule: $("sb-rep-rule")?.value || "",
    projectionSandbox: projectionSandbox ? projectionSandbox.exportState() : null,
    lastAnalysis: appState.lastAnalysis,
    savedAt: Date.now(),
  };
}

function persistState(immediate = false) {
  stateManager.save(buildSnapshot(), immediate);
}

// =============================================================================
// Tab & View Switchers
// =============================================================================

function switchInputTab(tab, skipSave = false) {
  appState.activeInputTab = tab;
  document.querySelectorAll("[data-input-tab]").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.inputTab === tab);
  });
  document.querySelectorAll(".pf-input-pane").forEach((pane) => {
    pane.classList.toggle("active", pane.id === `input-pane-${tab}`);
  });
  if (!skipSave) persistState();
}

function switchWorkspaceTab(tab, skipSave = false) {
  appState.activeWorkspaceTab = tab;
  document.querySelectorAll("[data-ws-tab]").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.wsTab === tab);
  });
  document.querySelectorAll(".pf-workspace-pane").forEach((pane) => {
    pane.classList.toggle("active", pane.id === `ws-pane-${tab}`);
  });
  if (tab === "hierarchy" && hierarchyVisualizer) {
    requestAnimationFrame(() => hierarchyVisualizer.drawEdges());
  }
  if (!skipSave) persistState();
}

function switchPremisesView(view, skipSave = false) {
  appState.activePremisesView = view;
  document.querySelectorAll("[data-prem-view]").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.premView === view);
  });
  if (appState.lastAnalysis) {
    const pv = appState.lastAnalysis.premises_views || {};
    $("pf-output-premises").value =
      pv[view] || appState.lastAnalysis.premises_text || "";
  }
  if (!skipSave) persistState();
}

function switchSymbolicView(view, skipSave = false) {
  appState.activeSymbolicView = view;
  document.querySelectorAll("[data-sym-view]").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.symView === view);
  });
  if (appState.lastAnalysis?.symbolic_output) {
    $("pf-output-symbolic").value =
      appState.lastAnalysis.symbolic_output[view] ||
      appState.lastAnalysis.symbolic_output.combined ||
      "";
  }
  if (!skipSave) persistState();
}

// =============================================================================
// Core Extraction & Rendering Flow
// =============================================================================

function setSelectedFile(file) {
  appState.selectedFile = file;
  appState.selectedFileInfo = { name: file.name, size: file.size };
  const meta = $("pf-file-meta");
  const kb = (file.size / 1024).toFixed(1);
  meta.textContent = `✅ Selected: ${file.name} (${kb} KB)`;
  meta.classList.remove("hidden");
  persistState(true);
}

let activeAbortController = null;
let progressTimerId = null;
let progressStartedAt = 0;

function formatStageBadge(evt) {
  const stage = (evt.stage || "info").toLowerCase();
  if (stage === "map_start" || stage === "map_done" || stage === "map_warn") {
    return evt.chunk && evt.total_chunks ? `MAP ${evt.chunk}/${evt.total_chunks}` : "MAP";
  }
  const map = {
    fetch: "FETCH",
    fetch_done: "FETCH",
    file_parse: "FILE",
    ingest: "INGEST",
    ingest_done: "INGEST",
    paper_profile: "PAPER",
    chunking: "CHUNK",
    reduce_start: "REDUCE",
    reduce_done: "REDUCE",
    reduce_warn: "REDUCE",
    verify_start: "VERIFY",
    verify_done: "VERIFY",
    deterministic: "COPI",
    fallback: "FALLBACK",
    cancelled: "CANCEL",
    done: "DONE",
    error: "ERROR",
  };
  return map[stage] || stage.toUpperCase().slice(0, 9);
}

function appendProgressLogRow(evt) {
  const logBox = $("pf-progress-log");
  if (!logBox) return;
  const level = evt.level || "info";
  const ts = evt.ts || new Date().toTimeString().slice(0, 8);
  const stageText = formatStageBadge(evt);
  const row = document.createElement("div");
  row.className = `pf-log-row ${level}`;
  row.innerHTML = `
    <span class="pf-log-ts">[${escapeHtml(ts)}]</span>
    <span class="pf-log-stage">${escapeHtml(stageText)}</span>
    <span class="pf-log-msg">${escapeHtml(evt.message || "")}</span>`;
  logBox.appendChild(row);
  logBox.scrollTop = logBox.scrollHeight;

  if (typeof evt.progress === "number") {
    const pct = Math.max(0, Math.min(100, Math.round(evt.progress)));
    $("pf-progress-fill").style.width = `${pct}%`;
    $("pf-progress-pct").textContent = `${pct}%`;
  }
}

function startProgressLog(headlineText) {
  const panel = $("pf-progress-panel");
  const logBox = $("pf-progress-log");
  const spinner = $("pf-progress-spinner");
  const cancelBtn = $("pf-btn-cancel-extract");
  const toggleBtn = $("pf-btn-toggle-log");
  if (!panel) return;

  panel.classList.remove("hidden", "done");
  logBox.classList.remove("collapsed");
  logBox.innerHTML = "";
  spinner.className = "pf-spinner";
  $("pf-progress-headline").textContent = headlineText || "Extracting Premises & Hierarchy...";
  $("pf-progress-fill").style.width = "2%";
  $("pf-progress-pct").textContent = "2%";
  $("pf-progress-elapsed").textContent = "0.0s";
  cancelBtn.classList.remove("hidden");
  toggleBtn.textContent = "▾ Collapse Log";

  progressStartedAt = performance.now();
  if (progressTimerId) clearInterval(progressTimerId);
  progressTimerId = setInterval(() => {
    const sec = (performance.now() - progressStartedAt) / 1000;
    const el = $("pf-progress-elapsed");
    if (el) el.textContent = `${sec.toFixed(1)}s`;
  }, 200);
}

function finishProgressLog({ status = "done", headline = "Extraction Complete" } = {}) {
  if (progressTimerId) {
    clearInterval(progressTimerId);
    progressTimerId = null;
  }
  const sec = progressStartedAt ? (performance.now() - progressStartedAt) / 1000 : 0;
  const panel = $("pf-progress-panel");
  const spinner = $("pf-progress-spinner");
  const cancelBtn = $("pf-btn-cancel-extract");
  if (!panel) return;

  panel.classList.add("done");
  cancelBtn.classList.add("hidden");
  $("pf-progress-headline").textContent = headline;
  $("pf-progress-elapsed").textContent = `${sec.toFixed(1)}s`;

  if (status === "done") {
    spinner.className = "pf-spinner stopped";
    $("pf-progress-fill").style.width = "100%";
    $("pf-progress-pct").textContent = "100%";
    appendProgressLogRow({
      stage: "done",
      level: "success",
      message: `Completed full extraction & verification in ${sec.toFixed(1)}s.`,
      progress: 100,
    });
  } else {
    spinner.className = "pf-spinner errored";
  }
}

async function runAnalysis() {
  const btn = $("pf-btn-analyze");
  const mode = $("pf-extraction-mode").value;
  const maxChunkChars = parseInt($("pf-chunk-size")?.value || "5500", 10) || 5500;
  hideBanner();

  // Pre-validate input before opening stream panel
  let targetKind = appState.activeInputTab;
  let url = "";
  let text = "";
  if (targetKind === "file") {
    if (!appState.selectedFile) {
      showBanner("error", "Please select or drop a file to analyze.");
      return;
    }
  } else if (targetKind === "url") {
    url = $("pf-url-input").value.trim();
    if (!url) {
      showBanner("error", "Please enter an http:// or https:// URL to fetch.");
      return;
    }
  } else {
    text = $("pf-text-input").value.trim();
    if (!text) {
      showBanner("error", "Please enter or paste text in the input box (or click an Example above).");
      return;
    }
  }

  if (activeAbortController) {
    activeAbortController.abort();
  }
  activeAbortController = new AbortController();

  btn.disabled = true;
  btn.innerHTML = `<span>⏳</span> Extracting...`;

  const sourceDesc =
    targetKind === "file"
      ? `Extracting file: ${appState.selectedFile.name}`
      : targetKind === "url"
      ? `Extracting URL: ${url}`
      : `Extracting text (${text.length.toLocaleString()} chars)`;
  startProgressLog(sourceDesc);

  const onEvent = (evt) => {
    if (evt.type === "log") {
      appendProgressLogRow(evt);
    }
  };

  try {
    let data;
    if (targetKind === "file") {
      data = await api.analyzeFileStream(
        appState.selectedFile,
        { extractionMode: mode, maxChunkChars },
        { onEvent, signal: activeAbortController.signal }
      );
    } else if (targetKind === "url") {
      data = await api.analyzeTextOrUrlStream(
        { url, extractionMode: mode, maxChunkChars },
        { onEvent, signal: activeAbortController.signal }
      );
    } else {
      data = await api.analyzeTextOrUrlStream(
        { text, extractionMode: mode, maxChunkChars },
        { onEvent, signal: activeAbortController.signal }
      );
    }

    finishProgressLog({ status: "done", headline: "Extraction & Verification Complete" });
    appState.lastAnalysis = data;
    renderAnalysisResults(data);
  } catch (err) {
    if (err.name === "AbortError") {
      appendProgressLogRow({
        stage: "cancelled",
        level: "warn",
        message: "Extraction cancelled by user.",
      });
      finishProgressLog({ status: "cancelled", headline: "Extraction Cancelled" });
      showBanner("warn", "⏹ Extraction cancelled.");
    } else {
      appendProgressLogRow({
        stage: "error",
        level: "error",
        message: err.message || "Extraction failed.",
      });
      finishProgressLog({ status: "error", headline: "Extraction Failed" });
      const warnings = err.payload?.warnings || [];
      const warnText = warnings.length ? `<br><small>${escapeHtml(warnings.join(" | "))}</small>` : "";
      showBanner("error", `❌ ${escapeHtml(err.message)}${warnText}`);
    }
  } finally {
    activeAbortController = null;
    btn.disabled = false;
    btn.innerHTML = `<span>⚙️</span> Extract Premises &amp; Hierarchy`;
  }
}

function renderAnalysisResults(data, skipSave = false, { preserveHierarchyView = false } = {}) {
  const premViews = data.premises_views || {};
  $("pf-output-premises").value =
    premViews[appState.activePremisesView] || data.premises_text || "";

  const symOut = data.symbolic_output || {};
  $("pf-output-symbolic").value = symOut[appState.activeSymbolicView] || symOut.combined || "";

  const argCount = (data.arguments || []).length;
  const nodeCount = data.hierarchy?.metrics?.node_count || 0;
  const chunkCount = data.hierarchy?.chunking?.chunk_count || 1;
  const excludedCount =
    (data.curation?.excluded_node_ids?.length || 0) +
    (data.curation?.excluded_premise_ids?.length || 0);
  $("pf-arg-count-badge").textContent = `${nodeCount || argCount} Node${(nodeCount || argCount) === 1 ? "" : "s"} • ${argCount} Arg${argCount === 1 ? "" : "s"}`;
  $("pf-engine-badge").textContent = `Engine: ${data.engine || "copi"}`;

  const warnings = data.warnings || [];
  const docInfo = data.document || {};
  const satVerdict = data.hierarchy?.global_audit?.verdict || "";
  const summaryMsg = data.curation?.reformulated
    ? `🔄 Reformulated logic with <strong>${nodeCount}</strong> active node(s) (<strong>${excludedCount}</strong> excluded) → <strong>${argCount}</strong> argument(s), <strong>${
        (data.entity_registry || []).length
      }</strong> active symbol(s) • Global SAT: <strong>${escapeHtml(satVerdict || "N/A")}</strong>.`
    : `✅ Extracted <strong>${
        data.layers?.layer1_block_count || 0
      }</strong> block(s) across <strong>${chunkCount}</strong> chunk(s) via <code>${escapeHtml(
        docInfo.extractor_used || "text"
      )}</code> → <strong>${nodeCount}</strong> Logic Node(s) &amp; <strong>${argCount}</strong> argument(s) with <strong>${
        (data.entity_registry || []).length
      }</strong> consistent symbol(s).`;

  if (warnings.length > 0) {
    showBanner(
      "warn",
      `${summaryMsg}<div style="font-size:0.78rem;">⚠️ ${escapeHtml(warnings.join(" • "))}</div>`
    );
  } else {
    showBanner("info", summaryMsg);
  }

  $("pf-entity-chips").innerHTML = renderEntityChipsHtml(data.entity_registry || []);
  if (hierarchyVisualizer) {
    hierarchyVisualizer.setAnalysisData(data, { preserveView: preserveHierarchyView });
  }
  if (projectionSandbox) {
    // Auto-populate the Projection Sandbox when empty, or keep its button enabled to sync on demand
    if (!projectionSandbox.premises.length) {
      projectionSandbox.syncFromAnalysis(data, { autoProject: false });
    } else {
      projectionSandbox.render();
    }
  }
  $("pf-truthtable-container").innerHTML = renderTruthTablesHtml(
    data.arguments || [],
    data.chained_summary
  );
  $("pf-proofs-container").innerHTML = renderProofsHtml(
    data.arguments || [],
    data.chained_summary
  );
  $("pf-layers-container").innerHTML = renderLayersInspectorHtml(data);

  preloadEvaluatorFromAnalysis(data);
  extensionRegistry._dataListeners.forEach((fn) => {
    try {
      fn(data);
    } catch (_) {}
  });

  updateActionButtons();
  if (!skipSave) persistState(true);
}

function loadHierarchyNodeIntoEvaluator(node, hierarchy) {
  const nodeById = new Map((hierarchy?.nodes || []).map((n) => [n.node_id, n]));
  const premAsts = [];
  for (const sid of node.support_ids || []) {
    const src = nodeById.get(sid);
    if (src?.ast && !premAsts.includes(src.ast)) premAsts.push(src.ast);
  }
  for (const ip of node.internal_premises || []) {
    if (ip.ast && !premAsts.includes(ip.ast)) premAsts.push(ip.ast);
  }
  if (premAsts.length) {
    $("pf-custom-premises").value = premAsts.join("\n");
    $("sb-inf-lines").value = premAsts.join("\n");
  }
  if (node.ast) {
    $("pf-custom-conclusion").value = node.ast;
    $("sb-inf-goal").value = node.ast;
  }
  switchWorkspaceTab("truthtable");
  evaluateCustomSymbolic();
}

function preloadEvaluatorFromAnalysis(data) {
  const first = (data?.arguments || [])[0];
  if (!first) return;
  if (first.premises?.length) {
    const premAsts = first.premises.map((p) => p.ast).join("\n");
    $("pf-custom-premises").value = premAsts;
    $("sb-inf-lines").value = premAsts;
    $("sb-rep-formula").value = first.premises[0].ast;
  }
  if (first.conclusion) {
    $("pf-custom-conclusion").value = first.conclusion.ast;
    $("sb-inf-goal").value = first.conclusion.ast;
  }
}

// =============================================================================
// Direct Symbolic Evaluator & 19-Rule Sandboxes
// =============================================================================

async function evaluateCustomSymbolic() {
  const premLines = $("pf-custom-premises")
    .value.split("\n")
    .map((s) => s.trim())
    .filter(Boolean);
  const conc = $("pf-custom-conclusion").value.trim();
  const out = $("pf-custom-eval-result");
  out.innerHTML = `<span style="color:var(--text-muted);">Evaluating...</span>`;

  try {
    const data = await api.evaluateSymbolic({ premises: premLines, conclusion: conc });
    out.innerHTML =
      renderSingleTruthTableHtml("Custom Symbolic Argument", data.truth_table) +
      renderSingleProofHtml("Custom Symbolic Argument", data.proof);
  } catch (err) {
    out.innerHTML = `<div class="pf-status-banner error">❌ ${escapeHtml(err.message)}</div>`;
  }
}

async function runInferenceSandbox() {
  const lines = $("sb-inf-lines")
    .value.split("\n")
    .map((s) => s.trim())
    .filter(Boolean);
  const goal = $("sb-inf-goal").value.trim();
  const out = $("sb-inf-output");
  out.innerHTML = `<span style="color:var(--text-muted);font-size:0.82rem;">Running forward-chaining rules...</span>`;

  try {
    const data = await api.applyRule({ mode: "inference", lines, goal });
    if (!data.results.length) {
      out.innerHTML = `<div style="font-size:0.82rem;color:var(--text-dim);">No new top-level lines emitted from the current proof state.</div>`;
      return;
    }
    out.innerHTML = data.results
      .map(
        (r) => `
        <div class="pf-layer-item">
          <div class="pf-layer-meta">
            <span>Rule: <strong>${escapeHtml(r.rule)}</strong> (Lines ${r.citations.join(", ")})</span>
            <span>ASCII: ${escapeHtml(r.ascii)}</span>
          </div>
          <div style="font-family:var(--font-mono);color:#fff;">
            ${escapeHtml(r.copi)} &nbsp; <span style="color:#93c5fd;">| AST: ${escapeHtml(r.ast)}</span>
          </div>
        </div>`
      )
      .join("");
  } catch (err) {
    out.innerHTML = `<div class="pf-status-banner error">❌ ${escapeHtml(err.message)}</div>`;
  }
}

async function runReplacementSandbox() {
  const formula = $("sb-rep-formula").value.trim();
  const rule_code = $("sb-rep-rule").value || null;
  const out = $("sb-rep-output");
  out.innerHTML = `<span style="color:var(--text-muted);font-size:0.82rem;">Applying bidirectional AST rewrites...</span>`;

  try {
    const data = await api.applyRule({ mode: "replacement", formula, rule_code });
    if (!data.results.length) {
      out.innerHTML = `<div style="font-size:0.82rem;color:var(--text-dim);">No matching sub-tree rewrites for this formula/rule.</div>`;
      return;
    }
    out.innerHTML = data.results
      .map(
        (r) => `
        <div class="pf-layer-item">
          <div class="pf-layer-meta">
            <span>Replacement Rule: <strong>${escapeHtml(r.rule)}</strong></span>
            <span>ASCII: ${escapeHtml(r.ascii)}</span>
          </div>
          <div style="font-family:var(--font-mono);color:#fff;">
            ${escapeHtml(r.copi)} &nbsp; <span style="color:#93c5fd;">| AST: ${escapeHtml(r.ast)}</span>
          </div>
        </div>`
      )
      .join("");
  } catch (err) {
    out.innerHTML = `<div class="pf-status-banner error">❌ ${escapeHtml(err.message)}</div>`;
  }
}

// =============================================================================
// Clipboard & File Export Helpers
// =============================================================================

function copyTextarea(elementId, btnEl) {
  const val = $(elementId)?.value || "";
  if (!val) return;
  navigator.clipboard.writeText(val).then(() => {
    const orig = btnEl.innerHTML;
    btnEl.innerHTML = `<span>✅</span> Copied`;
    setTimeout(() => {
      btnEl.innerHTML = orig;
    }, 1400);
  });
}

function downloadFile(filename, content, mimeType) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

function exportJson() {
  if (!appState.lastAnalysis) return;
  const payload = {
    ...appState.lastAnalysis,
    edited_premises_text: $("pf-output-premises").value,
    edited_symbolic_output: $("pf-output-symbolic").value,
  };
  downloadFile("premise_factory_analysis.json", JSON.stringify(payload, null, 2), "application/json");
}

function exportMarkdown() {
  const md = buildMarkdownReport(
    appState.lastAnalysis,
    $("pf-output-premises").value,
    $("pf-output-symbolic").value
  );
  downloadFile("premise_factory_report.md", md, "text/markdown;charset=utf-8");
}

// =============================================================================
// Reset & Hydration
// =============================================================================

function applySnapshot(saved) {
  if (!saved || typeof saved !== "object") return;

  if (saved.activeInputTab) switchInputTab(saved.activeInputTab, true);
  if (saved.activeWorkspaceTab) switchWorkspaceTab(saved.activeWorkspaceTab, true);
  if (saved.activePremisesView) {
    appState.activePremisesView = saved.activePremisesView;
    document.querySelectorAll("[data-prem-view]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.premView === appState.activePremisesView);
    });
  }
  if (saved.activeSymbolicView) {
    appState.activeSymbolicView = saved.activeSymbolicView;
    document.querySelectorAll("[data-sym-view]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.symView === appState.activeSymbolicView);
    });
  }

  if (typeof saved.textInput === "string") $("pf-text-input").value = saved.textInput;
  if (typeof saved.urlInput === "string") $("pf-url-input").value = saved.urlInput;
  if (saved.extractionMode) $("pf-extraction-mode").value = saved.extractionMode;
  if (saved.maxChunkChars && $("pf-chunk-size")) $("pf-chunk-size").value = String(saved.maxChunkChars);

  if (saved.selectedFileInfo?.name) {
    appState.selectedFileInfo = saved.selectedFileInfo;
    const kb = ((saved.selectedFileInfo.size || 0) / 1024).toFixed(1);
    const meta = $("pf-file-meta");
    meta.textContent = `📄 Last analyzed file: ${saved.selectedFileInfo.name} (${kb} KB) — re-select file to re-extract`;
    meta.classList.remove("hidden");
  }

  if (saved.lastAnalysis) {
    appState.lastAnalysis = saved.lastAnalysis;
    renderAnalysisResults(saved.lastAnalysis, true);
  }

  if (typeof saved.outputPremises === "string" && saved.outputPremises) {
    $("pf-output-premises").value = saved.outputPremises;
  }
  if (typeof saved.outputSymbolic === "string" && saved.outputSymbolic) {
    $("pf-output-symbolic").value = saved.outputSymbolic;
  }
  if (typeof saved.customPremises === "string" && saved.customPremises) {
    $("pf-custom-premises").value = saved.customPremises;
  }
  if (typeof saved.customConclusion === "string" && saved.customConclusion) {
    $("pf-custom-conclusion").value = saved.customConclusion;
  }
  if (typeof saved.sbInfLines === "string" && saved.sbInfLines) {
    $("sb-inf-lines").value = saved.sbInfLines;
  }
  if (typeof saved.sbInfGoal === "string") {
    $("sb-inf-goal").value = saved.sbInfGoal;
  }
  if (typeof saved.sbRepFormula === "string" && saved.sbRepFormula) {
    $("sb-rep-formula").value = saved.sbRepFormula;
  }
  if (typeof saved.sbRepRule === "string") {
    $("sb-rep-rule").value = saved.sbRepRule;
  }
  if (saved.projectionSandbox && projectionSandbox) {
    projectionSandbox.hydrateState(saved.projectionSandbox);
  }

  updateActionButtons();
}

function resetWorkbench() {
  stateManager.clear();

  appState.selectedFile = null;
  appState.selectedFileInfo = null;
  appState.lastAnalysis = null;
  appState.activePremisesView = "full";
  appState.activeSymbolicView = "combined";

  switchInputTab("text", true);
  switchWorkspaceTab("hierarchy", true);
  document.querySelectorAll("[data-prem-view]").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.premView === "full");
  });
  document.querySelectorAll("[data-sym-view]").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.symView === "combined");
  });

  $("pf-text-input").value = "";
  $("pf-url-input").value = "";
  $("pf-file-input").value = "";
  $("pf-file-meta").classList.add("hidden");
  $("pf-file-meta").textContent = "";
  $("pf-extraction-mode").value = "auto";
  if ($("pf-chunk-size")) $("pf-chunk-size").value = "5500";
  if (activeAbortController) {
    activeAbortController.abort();
    activeAbortController = null;
  }
  if (progressTimerId) {
    clearInterval(progressTimerId);
    progressTimerId = null;
  }
  $("pf-progress-panel")?.classList.add("hidden");
  if ($("pf-progress-log")) $("pf-progress-log").innerHTML = "";
  if (hierarchyVisualizer) hierarchyVisualizer.clear();
  if (projectionSandbox) projectionSandbox.clear();

  $("pf-output-premises").value = "";
  $("pf-output-symbolic").value = "";
  $("pf-arg-count-badge").textContent = "0 Arguments";
  $("pf-engine-badge").textContent = "Ready";
  $("pf-entity-chips").innerHTML = `<span style="font-size: 0.78rem; color: var(--text-dim);">Entity symbol registry will appear after extraction.</span>`;

  $("pf-truthtable-container").innerHTML = `<p style="color: var(--text-muted); font-size: 0.88rem;">Extract premises above (or load one of the example arguments) to generate Copi-style <strong>2<sup>n</sup></strong> truth tables with highlighted critical (all-premises-true) rows and validity verdicts.</p>`;
  $("pf-proofs-container").innerHTML = `<p style="color: var(--text-muted); font-size: 0.88rem;">Automated step-by-step Copi derivations (using Part A Rules of Inference &amp; Part B Rules of Replacement) will appear here after extraction.</p>`;
  $("pf-layers-container").innerHTML = `<p style="color: var(--text-muted); font-size: 0.88rem;">Run an extraction to inspect Layer 1 (Context-Preserving Document Blocks), Layer 2 (Raw-to-Simplified Statement Normalization &amp; Consistent Entity Mapping), and Layer 3 (Multi-Argument Chaining).</p>`;

  $("pf-custom-premises").value = "";
  $("pf-custom-conclusion").value = "";
  $("pf-custom-eval-result").innerHTML = "";
  $("sb-inf-lines").value = "(IMP P Q)\n(IMP Q R)\nP";
  $("sb-inf-goal").value = "";
  $("sb-inf-output").innerHTML = "";
  $("sb-rep-formula").value = "(NOT (AND P Q))";
  $("sb-rep-rule").value = "";
  $("sb-rep-output").innerHTML = "";

  updateActionButtons();
  showBanner("info", "🔄 PremiseFactory cleared. Ready for new input.");
}

// =============================================================================
// Optional Standalone LLM Settings Modal
// =============================================================================

function updateLlmStatusPill(cfg) {
  const pill = $("pf-llm-status-pill");
  if (!cfg || !cfg.ready || cfg.provider === "none") {
    pill.textContent = "⚡ Deterministic Engine";
    pill.className = "pf-badge";
    pill.title = "Offline Copi rule-based engine (click LLM Settings to optionally connect an LLM)";
  } else {
    pill.textContent = `🧠 ${cfg.provider}: ${cfg.model}`;
    pill.className = "pf-badge valid";
    pill.title = cfg.status_note || "";
  }
}

function toggleProviderFields(provider) {
  $("cfg-provider-fields").classList.toggle("hidden", provider === "none");
  $("cfg-ollama-group").classList.toggle("hidden", provider !== "ollama");
  $("cfg-openai-group").classList.toggle("hidden", provider !== "openai");
  $("cfg-anthropic-group").classList.toggle("hidden", provider !== "anthropic");
  $("cfg-custom-group").classList.toggle("hidden", provider !== "custom");
}

async function openSettingsModal() {
  $("cfg-status-msg").classList.add("hidden");
  $("pf-settings-modal").classList.remove("hidden");
  try {
    const resp = await api.getLlmConfig();
    const cfg = resp.config;
    appState.llmConfig = cfg;
    $("cfg-provider").value = cfg.provider || "none";
    $("cfg-model").value = cfg.model || "";
    $("cfg-ollama-url").value = cfg.ollama_base_url || "http://127.0.0.1:11434";
    $("cfg-custom-url").value = cfg.custom_base_url || "https://api.deepseek.com/v1";
    $("cfg-temperature").value = cfg.temperature ?? 0.1;
    $("cfg-timeout").value = cfg.timeout ?? 45;
    $("cfg-openai-key").value = "";
    $("cfg-anthropic-key").value = "";
    $("cfg-custom-key").value = "";
    $("cfg-openai-hint").textContent = cfg.openai_api_key_set
      ? `Saved key: ${cfg.openai_api_key_masked}`
      : "No API key configured.";
    $("cfg-anthropic-hint").textContent = cfg.anthropic_api_key_set
      ? `Saved key: ${cfg.anthropic_api_key_masked}`
      : "No API key configured.";
    $("cfg-custom-hint").textContent = cfg.custom_api_key_set
      ? `Saved key: ${cfg.custom_api_key_masked}`
      : "Optional for local OpenAI-compatible servers.";
    toggleProviderFields(cfg.provider || "none");
  } catch (err) {
    const msg = $("cfg-status-msg");
    msg.className = "pf-status-banner error";
    msg.textContent = `Failed to load LLM settings: ${err.message}`;
    msg.classList.remove("hidden");
  }
}

function closeSettingsModal() {
  $("pf-settings-modal").classList.add("hidden");
}

async function saveSettingsModal() {
  const msg = $("cfg-status-msg");
  const payload = {
    provider: $("cfg-provider").value,
    model: $("cfg-model").value.trim(),
    ollama_base_url: $("cfg-ollama-url").value.trim(),
    openai_api_key: $("cfg-openai-key").value.trim(),
    anthropic_api_key: $("cfg-anthropic-key").value.trim(),
    custom_base_url: $("cfg-custom-url").value.trim(),
    custom_api_key: $("cfg-custom-key").value.trim(),
    temperature: parseFloat($("cfg-temperature").value),
    timeout: parseFloat($("cfg-timeout").value),
    persist: true,
  };
  try {
    const resp = await api.saveLlmConfig(payload);
    appState.llmConfig = resp.config;
    updateLlmStatusPill(resp.config);
    msg.className = "pf-status-banner info";
    msg.textContent = `✅ Saved! Status: ${resp.config.status_note}`;
    msg.classList.remove("hidden");
    setTimeout(closeSettingsModal, 700);
  } catch (err) {
    msg.className = "pf-status-banner error";
    msg.textContent = `❌ ${err.message}`;
    msg.classList.remove("hidden");
  }
}

async function detectOllamaModels() {
  const out = $("cfg-ollama-models");
  out.textContent = "Querying Ollama...";
  try {
    const data = await api.listOllamaModels($("cfg-ollama-url").value.trim());
    if (!data.connected) {
      out.textContent = `⚠️ Could not connect to ${data.url}: ${data.error || "unreachable"}`;
      return;
    }
    if (!data.models.length) {
      out.textContent = `Connected to ${data.url}, but no models were found.`;
      return;
    }
    out.innerHTML =
      `Found ${data.models.length} model(s): ` +
      data.models
        .map(
          (m) =>
            `<button type="button" class="pf-preset-chip" data-ollama-pick="${escapeHtml(m)}" style="margin:2px;">${escapeHtml(m)}</button>`
        )
        .join("");
    out.querySelectorAll("[data-ollama-pick]").forEach((btn) => {
      btn.addEventListener("click", () => {
        $("cfg-model").value = btn.dataset.ollamaPick;
      });
    });
  } catch (err) {
    out.textContent = `⚠️ ${err.message}`;
  }
}

// =============================================================================
// Initialization & Event Wiring
// =============================================================================

async function reformulateCuratedHierarchy({ excludedNodeIds = [], excludedPremiseIds = [] }) {
  if (!appState.lastAnalysis) return;
  try {
    const reformulated = await api.reformulate({
      analysis: appState.lastAnalysis,
      excludedNodeIds,
      excludedPremiseIds,
    });
    appState.lastAnalysis = reformulated;
    renderAnalysisResults(reformulated, false, { preserveHierarchyView: true });
  } catch (err) {
    showBanner("error", `❌ Reformulation failed: ${escapeHtml(err.message)}`);
  }
}

async function init() {
  hierarchyVisualizer = new HierarchyVisualizer($("pf-hierarchy-container"), {
    onLoadNodeToEvaluator: loadHierarchyNodeIntoEvaluator,
    onReformulate: reformulateCuratedHierarchy,
  });
  hierarchyVisualizer.render();

  projectionSandbox = new ConclusionProjectionSandbox($("pf-projection-container"), {
    onStateChange: () => persistState(false),
    getLastAnalysis: () => appState.lastAnalysis,
  });
  projectionSandbox.render();

  // Input tabs
  document.querySelectorAll("[data-input-tab]").forEach((btn) => {
    btn.addEventListener("click", () => switchInputTab(btn.dataset.inputTab));
  });

  // Workspace tabs
  document.querySelectorAll("[data-ws-tab]").forEach((btn) => {
    btn.addEventListener("click", () => switchWorkspaceTab(btn.dataset.wsTab));
  });

  // Premises granularity mini-tabs
  document.querySelectorAll("[data-prem-view]").forEach((btn) => {
    btn.addEventListener("click", () => switchPremisesView(btn.dataset.premView));
  });

  // Symbolic view mini-tabs
  document.querySelectorAll("[data-sym-view]").forEach((btn) => {
    btn.addEventListener("click", () => switchSymbolicView(btn.dataset.symView));
  });

  // Preset chips
  document.querySelectorAll("[data-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const key = btn.dataset.preset;
      if (!PRESETS[key]) return;
      switchInputTab("text");
      $("pf-text-input").value = PRESETS[key];
      runAnalysis();
    });
  });

  // File dropzone
  const dropzone = $("pf-dropzone");
  const fileInput = $("pf-file-input");
  dropzone.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", (e) => {
    if (e.target.files?.length) setSelectedFile(e.target.files[0]);
  });
  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    if (e.dataTransfer.files?.length) setSelectedFile(e.dataTransfer.files[0]);
  });

  // Core actions
  $("pf-btn-analyze").addEventListener("click", runAnalysis);
  $("pf-btn-cancel-extract")?.addEventListener("click", () => {
    if (activeAbortController) activeAbortController.abort();
  });
  $("pf-btn-toggle-log")?.addEventListener("click", (e) => {
    const logBox = $("pf-progress-log");
    if (!logBox) return;
    const isCollapsed = logBox.classList.toggle("collapsed");
    e.currentTarget.textContent = isCollapsed ? "▸ Show Log" : "▾ Collapse Log";
  });
  $("pf-btn-reset").addEventListener("click", resetWorkbench);
  $("pf-btn-export-md").addEventListener("click", exportMarkdown);
  $("pf-btn-export-json").addEventListener("click", exportJson);
  $("pf-btn-copy-premises").addEventListener("click", (e) =>
    copyTextarea("pf-output-premises", e.currentTarget)
  );
  $("pf-btn-copy-symbolic").addEventListener("click", (e) =>
    copyTextarea("pf-output-symbolic", e.currentTarget)
  );
  $("pf-btn-load-evaluator").addEventListener("click", () => {
    preloadEvaluatorFromAnalysis(appState.lastAnalysis);
    switchWorkspaceTab("truthtable");
    $("pf-custom-premises").focus();
  });

  // Symbolic evaluator & sandboxes
  $("pf-btn-eval-custom").addEventListener("click", evaluateCustomSymbolic);
  $("pf-btn-run-inf").addEventListener("click", runInferenceSandbox);
  $("pf-btn-run-rep").addEventListener("click", runReplacementSandbox);

  // LLM settings modal
  $("pf-btn-settings").addEventListener("click", openSettingsModal);
  $("pf-btn-close-settings").addEventListener("click", closeSettingsModal);
  $("pf-btn-cancel-settings").addEventListener("click", closeSettingsModal);
  $("pf-btn-save-settings").addEventListener("click", saveSettingsModal);
  $("pf-btn-detect-ollama").addEventListener("click", detectOllamaModels);
  $("cfg-provider").addEventListener("change", (e) => toggleProviderFields(e.target.value));
  $("pf-settings-modal").addEventListener("click", (e) => {
    if (e.target === $("pf-settings-modal")) closeSettingsModal();
  });

  // Ctrl+Enter shortcut in text input
  $("pf-text-input").addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") runAnalysis();
  });

  // Auto-save field edits
  const autoSaveIds = [
    "pf-text-input",
    "pf-url-input",
    "pf-extraction-mode",
    "pf-chunk-size",
    "pf-output-premises",
    "pf-output-symbolic",
    "pf-custom-premises",
    "pf-custom-conclusion",
    "sb-inf-lines",
    "sb-inf-goal",
    "sb-rep-formula",
    "sb-rep-rule",
  ];
  autoSaveIds.forEach((id) => {
    const el = $(id);
    if (!el) return;
    const evt = el.tagName === "SELECT" ? "change" : "input";
    el.addEventListener(evt, () => {
      if (id === "pf-output-premises") updateActionButtons();
      persistState(false);
    });
  });

  window.addEventListener("beforeunload", () => persistState(true));
  window.addEventListener("pagehide", () => persistState(true));

  // Hydrate persisted state, service health, and Copi Reference catalog in parallel
  const [savedState, health, catalog] = await Promise.allSettled([
    stateManager.hydrate(),
    api.getHealth(),
    api.getRulesCatalog(),
  ]);

  if (savedState.status === "fulfilled" && savedState.value) {
    applySnapshot(savedState.value);
  }

  if (health.status === "fulfilled" && health.value) {
    if (health.value.version) {
      $("pf-version-badge").textContent = `v${health.value.version}`;
    }
    updateLlmStatusPill(health.value.llm);
  }

  if (catalog.status === "fulfilled" && catalog.value) {
    $("pf-reference-container").innerHTML = renderReferenceCatalogHtml(catalog.value);
  } else {
    $("pf-reference-container").innerHTML = `<p style="color:var(--accent-red);">Failed to load Copi reference catalog.</p>`;
  }

  updateActionButtons();
}

document.addEventListener("DOMContentLoaded", init);
