/**
 * PremiseFactory Hierarchical Concept-Block & Chain-of-Thought Visualizer
 * (ui/js/hierarchy_view.js)
 *
 * Interactive tiered DAG + collapsible Concept-Block LogicNode inspector with:
 * - Dynamic SVG Bezier dependency connectors color-coded by Copi relation type
 * - Hover lineage tracing (highlights upstream ancestors + downstream dependents)
 * - Progressive disclosure (collapsed summary -> source provenance, internal premises,
 *   local truth table & Lemma-citing Copi proof with CP/IP scope bars)
 * - Global SAT Consistency & Minimal Core Audit banner
 * - Filter controls (All, Critical Path, Sub-Conclusions, Issues/Bridges/Conflicts)
 */

import {
  escapeHtml,
  renderSingleProofHtml,
  renderSingleTruthTableHtml,
} from "./renderers.js";

const ROLE_META = {
  foundation_premise: { label: "FOUNDATION", cls: "role-foundation" },
  evidence: { label: "EVIDENCE", cls: "role-foundation" },
  concept_block: { label: "CONCEPT BLOCK", cls: "role-concept" },
  sub_conclusion: { label: "SUB-CONCLUSION", cls: "role-subconc" },
  implicit_bridge: { label: "IMPLICIT BRIDGE", cls: "role-bridge" },
  counter_premise: { label: "COUNTER-PREMISE", cls: "role-conflict" },
  rebuttal: { label: "REBUTTAL", cls: "role-conflict" },
  final_conclusion: { label: "FINAL CONCLUSION", cls: "role-final" },
};

const EDGE_COLORS = {
  serial: "#22d3ee",
  linked: "#60a5fa",
  convergent: "#34d399",
  implicit_bridge: "#fbbf24",
  rebuts: "#f87171",
  contradicts: "#ef4444",
};

const PAPER_ROLE_META = {
  abstract: { label: "ABSTRACT", order: 0, cls: "pr-abstract" },
  introduction: { label: "INTRO", order: 1, cls: "pr-intro" },
  background: { label: "BACKGROUND", order: 2, cls: "pr-bg" },
  related_work: { label: "RELATED WORK", order: 3, cls: "pr-related" },
  methodology: { label: "METHODOLOGY", order: 4, cls: "pr-method" },
  theory: { label: "THEORY", order: 4, cls: "pr-method" },
  experiments: { label: "EXPERIMENTS", order: 5, cls: "pr-exp" },
  discussion: { label: "DISCUSSION", order: 6, cls: "pr-disc" },
  limitations: { label: "LIMITATIONS", order: 7, cls: "pr-limit" },
  conclusion: { label: "CONCLUSION", order: 8, cls: "pr-conc" },
  appendix: { label: "APPENDIX", order: 9, cls: "pr-bg" },
  other: { label: "BODY", order: 5, cls: "pr-bg" },
};

export class HierarchyVisualizer {
  constructor(containerEl, { onLoadNodeToEvaluator = null, onReformulate = null } = {}) {
    this.container = containerEl;
    this.onLoadNodeToEvaluator = onLoadNodeToEvaluator;
    this.onReformulate = onReformulate;
    this.analysis = null;
    this.data = null;
    this.filterMode = "all"; // all | critical | macro | issues
    this.chapterFilter = "all";
    this.groupBy = "depth"; // depth | chapter
    this.direction = "bottom_up"; // bottom_up (depth 0 -> max) | top_down (final -> foundation)
    this.searchQuery = "";
    this.expandedIds = new Set();
    this.excludedNodeIds = new Set();
    this.excludedPremiseIds = new Set();
    this.showExcluded = true;
    this.dirty = false;
    this.reformulating = false;
    this.showMacroProof = false;
    this._resizeObserver = null;
    this._rafDraw = null;
  }

  setAnalysisData(analysis, { preserveView = false } = {}) {
    this.analysis = analysis || null;
    this.data = analysis?.hierarchy || null;
    const cur = analysis?.curation || {};
    this.excludedNodeIds = new Set(cur.excluded_node_ids || []);
    this.excludedPremiseIds = new Set(cur.excluded_premise_ids || []);
    this.dirty = false;
    this.reformulating = false;

    if (!preserveView) {
      this.chapterFilter = "all";
      this.groupBy = this.data?.academic_profile?.is_academic ? "chapter" : "depth";
      this.expandedIds.clear();
      this.showMacroProof = false;
      const finals = this.data?.final_conclusion_ids || [];
      if (finals.length && (this.data?.nodes?.length || 0) <= 6) {
        this.expandedIds.add(finals[finals.length - 1]);
      }
    }
    this.render();
  }

  clear() {
    this.analysis = null;
    this.data = null;
    this.expandedIds.clear();
    this.excludedNodeIds.clear();
    this.excludedPremiseIds.clear();
    this.dirty = false;
    this.render();
  }

  _getDisplayNodes() {
    const activeNodes = this.data?.nodes || [];
    const activeById = new Map(activeNodes.map((n) => [n.node_id, n]));
    const origNodes = this.analysis?.curation?.original_nodes || activeNodes;
    const origById = new Map(origNodes.map((n) => [n.node_id, n]));

    const combined = [];
    for (const orig of origNodes) {
      const nid = orig.node_id;
      const isExcluded = this.excludedNodeIds.has(nid);
      if (isExcluded && !this.showExcluded) continue;
      const active = activeById.get(nid);
      const base = active || orig;
      // Merge original internal_premises so unchecked ones stay visible for re-checking
      const origIps = origById.get(nid)?.internal_premises || base.internal_premises || [];
      combined.push({
        ...base,
        _displayInternalPremises: origIps,
        _isExcluded: isExcluded,
      });
    }
    // Include any active node that wasn't in origNodes (defensive)
    for (const n of activeNodes) {
      if (!origById.has(n.node_id)) {
        combined.push({
          ...n,
          _displayInternalPremises: n.internal_premises || [],
          _isExcluded: this.excludedNodeIds.has(n.node_id),
        });
      }
    }
    return combined;
  }

  _getFilteredNodes() {
    const nodes = this._getDisplayNodes();
    const q = (this.searchQuery || "").trim().toLowerCase();

    return nodes.filter((n) => {
      if (this.filterMode === "critical" && !n.on_critical_path) return false;
      if (
        this.filterMode === "macro" &&
        !["sub_conclusion", "final_conclusion", "implicit_bridge"].includes(n.role)
      ) {
        return false;
      }
      if (this.filterMode === "issues") {
        const v = n.local_verification?.verdict || "";
        const isIssue =
          n.has_contradiction ||
          n.is_implicit_bridge ||
          Boolean(n.artifact_warning) ||
          n._isExcluded ||
          v === "GAP_OR_INVALID" ||
          v === "ERROR" ||
          (n._displayInternalPremises || []).some((ip) => ip.is_implicit || ip.artifact_warning);
        if (!isIssue) return false;
      }
      if (this.chapterFilter !== "all" && (n.paper_role || "other") !== this.chapterFilter) {
        return false;
      }
      if (q) {
        const hay = `${n.node_id} ${n.title || ""} ${n.label || ""} ${n.fragment_initials || ""} ${n.fragment_preview || ""} ${n.section || ""} ${n.paper_role_label || ""} ${n.summary_claim || ""} ${n.copi || ""} ${n.ast || ""}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }

  _verdictBadgeHtml(node) {
    if (node.has_contradiction) {
      return `<span class="pf-badge invalid">⚡ CONTRADICTION</span>`;
    }
    const v = node.local_verification?.verdict || "FOUNDATION";
    if (v === "VALID") return `<span class="pf-badge valid">✅ VALID LEMMA</span>`;
    if (v === "FOUNDATION") return `<span class="pf-badge">🧱 FOUNDATION</span>`;
    if (v === "IMPLICIT_BRIDGE") return `<span class="pf-badge amber">🌉 IMPLICIT BRIDGE</span>`;
    return `<span class="pf-badge amber">⚠️ GAP / UNVERIFIED</span>`;
  }

  _renderNodeCard(node, outgoingMap, nodeMap) {
    const rMeta = ROLE_META[node.role] || ROLE_META.concept_block;
    const isExpanded = this.expandedIds.has(node.node_id);
    const isExcluded = Boolean(node._isExcluded);
    const critCls = node.on_critical_path && !isExcluded ? "is-critical" : "";
    const conflictCls = node.has_contradiction && !isExcluded ? "is-conflict" : "";
    const implicitCls = node.is_implicit_bridge ? "is-implicit" : "";
    const excludedCls = isExcluded ? "is-excluded" : "";

    const supIds = node.support_ids || [];
    const outIds = outgoingMap.get(node.node_id) || [];
    const allIps = node._displayInternalPremises || node.internal_premises || [];
    const internalCount = allIps.length;

    const supChips = supIds.length
      ? supIds
          .map((sid) => {
            const rel = (node.edge_types || {})[sid] || "serial";
            const srcNode = nodeMap.get(sid);
            const chipText = srcNode?.short_label || sid;
            return `<button type="button" class="pf-node-ref-chip" data-jump-node="${escapeHtml(
              sid
            )}" title="${escapeHtml(srcNode?.summary_claim || sid)} • Relation: ${escapeHtml(
              rel
            )}">← ${escapeHtml(chipText)} <small>(${escapeHtml(rel)})</small></button>`;
          })
          .join("")
      : `<span class="pf-node-meta-dim">Leaf / Base Premise</span>`;

    const outChips = outIds.length
      ? outIds
          .map((tid) => {
            const tgtNode = nodeMap.get(tid);
            const chipText = tgtNode?.short_label || tid;
            return `<button type="button" class="pf-node-ref-chip out" data-jump-node="${escapeHtml(
              tid
            )}" title="${escapeHtml(tgtNode?.summary_claim || tid)}">→ ${escapeHtml(chipText)}</button>`;
          })
          .join("")
      : "";

    const displayTitle = node.title || node.summary_claim || node.node_id;
    const showSeparateClaim =
      node.summary_claim &&
      node.summary_claim.trim().toLowerCase().replace(/[.…]+$/, "") !==
        displayTitle.trim().toLowerCase().replace(/[.…]+$/, "");
    const fragPreview = node.fragment_preview || "";
    const showFragment =
      fragPreview &&
      fragPreview.trim().toLowerCase().replace(/[.…]+$/, "") !==
        (node.summary_claim || "").trim().toLowerCase().replace(/[.…]+$/, "");

    let detailHtml = "";
    if (isExpanded) {
      const pagesStr = (node.source_pages || []).length
        ? ` • Page ${node.source_pages.join(", ")}`
        : "";
      const blocksStr = (node.source_blocks || []).length
        ? `Blocks [${node.source_blocks.join(", ")}]`
        : "Synthesized";

      const internalRows = allIps
        .map((ip) => {
          const ipExcluded = this.excludedPremiseIds.has(ip.id) || isExcluded;
          return `
          <div class="pf-node-ip-row ${ip.is_implicit ? "implicit" : ""} ${ipExcluded ? "excluded" : ""}">
            <div class="pf-node-ip-top">
              <label class="pf-check-wrap" title="Include or exclude this premise in logic reformulation">
                <input type="checkbox" class="pf-prem-check" data-check-prem="${escapeHtml(ip.id)}" ${
            !ipExcluded ? "checked" : ""
          } ${isExcluded ? "disabled" : ""} />
                <span class="pf-code-inline">${escapeHtml(ip.id)}</span>
              </label>
              ${ip.is_implicit ? `<span class="pf-badge amber">IMPLICIT BRIDGE</span>` : ""}
              ${
                ip.artifact_warning
                  ? `<span class="pf-badge amber" title="${escapeHtml(ip.artifact_warning)}">🏷️ Artifact?</span>`
                  : ""
              }
              <span class="pf-node-ip-copi">${escapeHtml(ip.copi)}</span>
              <span class="pf-node-ip-ast">${escapeHtml(ip.ast)}</span>
            </div>
            <div class="pf-node-ip-text">${escapeHtml(ip.simplified_text)}</div>
          </div>`;
        })
        .join("");

      const lv = node.local_verification;
      const localVerificationHtml =
        lv && (lv.truth_table || lv.proof)
          ? `
            <div class="pf-node-local-verif">
              ${lv.proof ? renderSingleProofHtml(`${node.node_id} Local Derivation`, lv.proof) : ""}
              ${lv.truth_table ? renderSingleTruthTableHtml(`${node.node_id} Local Truth Table`, lv.truth_table) : ""}
            </div>`
          : `<div class="pf-node-meta-dim" style="margin-top:8px;">${escapeHtml(
              lv?.explanation || ""
            )}</div>`;

      detailHtml = `
        <div class="pf-node-details">
          <div class="pf-node-provenance">
            <div class="pf-node-prov-meta">
              <span>📍 Section: <strong>${escapeHtml(node.section || "Main")}</strong> • Chunk #${
        node.chunk_index || 1
      } • ${escapeHtml(blocksStr)}${escapeHtml(pagesStr)}</span>
              ${
                supIds.length || internalCount
                  ? `<button type="button" class="btn btn-emerald btn-sm" data-eval-node="${escapeHtml(
                      node.node_id
                    )}">⚡ Load into Evaluator</button>`
                  : ""
              }
            </div>
            <div class="pf-node-excerpt-label">Recorded Concept Block Source:</div>
            <div class="pf-node-excerpt">${escapeHtml(node.source_excerpt || node.summary_claim)}</div>
          </div>

          ${
            internalCount
              ? `<div class="pf-node-ip-box">
                  <div class="pf-node-subhead">Internal Supporting Premises (${internalCount})</div>
                  ${internalRows}
                </div>`
              : ""
          }

          ${localVerificationHtml}
        </div>`;
    }

    return `
      <article class="pf-logic-node ${rMeta.cls} ${critCls} ${conflictCls} ${implicitCls} ${excludedCls} ${
      isExpanded ? "expanded" : ""
    }" data-node-id="${escapeHtml(node.node_id)}">
        <div class="pf-node-header" data-toggle-node="${escapeHtml(node.node_id)}">
          <div class="pf-node-id-group">
            <label class="pf-check-wrap" title="${
              isExcluded
                ? "Excluded from logic — check to include again"
                : "Included in logic — uncheck to exclude and reformulate"
            }">
              <input type="checkbox" class="pf-node-check" data-check-node="${escapeHtml(node.node_id)}" ${
      !isExcluded ? "checked" : ""
    } />
              <span class="pf-node-id-pill">${escapeHtml(node.node_id)}</span>
            </label>
            ${
              node.fragment_initials
                ? `<span class="pf-node-initials-pill" title="Paragraph lead initials">§${escapeHtml(
                    node.fragment_initials
                  )}</span>`
                : ""
            }
            ${
              node.paper_role_label
                ? `<span class="pf-paper-role-pill ${
                    (PAPER_ROLE_META[node.paper_role] || PAPER_ROLE_META.other).cls
                  }" title="Academic Chapter Role">${escapeHtml(
                    (PAPER_ROLE_META[node.paper_role] || { label: node.paper_role_label }).label
                  )}</span>`
                : ""
            }
            <span class="pf-node-role-tag">${rMeta.label}</span>
            ${
              node.artifact_warning
                ? `<span class="pf-badge amber" title="Possible non-proposition artifact: ${escapeHtml(
                    node.artifact_warning
                  )}">🏷️ Artifact?</span>`
                : ""
            }
            ${
              node.on_critical_path && !isExcluded
                ? `<span class="pf-node-crit-dot" title="On Critical Path to Final Conclusion">★ Spine</span>`
                : ""
            }
          </div>
          <div class="pf-node-badges">
            ${isExcluded ? `<span class="pf-badge">🚫 EXCLUDED</span>` : this._verdictBadgeHtml(node)}
            <button type="button" class="pf-node-expand-btn" aria-label="Toggle node details">
              ${isExpanded ? "▾ Collapse" : "▸ Inspect"}
            </button>
          </div>
        </div>

        <div class="pf-node-body" data-toggle-node="${escapeHtml(node.node_id)}">
          <div class="pf-node-section-crumb">📍 ${escapeHtml(node.section || "Main")} • Chunk #${
      node.chunk_index || 1
    } ${
      internalCount ? `• ${internalCount} internal premise${internalCount === 1 ? "" : "s"}` : ""
    }</div>
          <div class="pf-node-title">${escapeHtml(displayTitle)}</div>
          ${showSeparateClaim ? `<div class="pf-node-claim">${escapeHtml(node.summary_claim)}</div>` : ""}
          ${
            showFragment
              ? `<div class="pf-node-fragment" title="Leading fragment from recorded source block">¶ "${escapeHtml(
                  fragPreview
                )}"</div>`
              : ""
          }
          <div class="pf-node-formula-row">
            <span class="pf-node-copi" title="Copi Symbolic Form">${escapeHtml(node.copi)}</span>
            <span class="pf-node-ast" title="Canonical AST S-Expression">${escapeHtml(node.ast)}</span>
          </div>
        </div>

        <div class="pf-node-links">
          <div class="pf-node-link-group">${supChips}</div>
          ${outChips ? `<div class="pf-node-link-group">${outChips}</div>` : ""}
        </div>

        ${detailHtml}
      </article>`;
  }

  render() {
    if (!this.container) return;

    if (!this.data || !(this.data.nodes || []).length) {
      this.container.innerHTML = `
        <div style="padding: 18px; color: var(--text-muted); font-size: 0.88rem;">
          Extract a document above (try <strong>📚 Long Multi-Section Policy Brief</strong> or upload a large PDF/DOCX)
          to explore the interactive <strong>Hierarchical Concept-Block DAG</strong>, sub-conclusion lemmas,
          enthymeme bridges, and document-wide SAT consistency audit.
        </div>`;
      return;
    }

    const h = this.data;
    const m = h.metrics || {};
    const ch = h.chunking || {};
    const audit = h.global_audit || {};
    const filteredNodes = this._getFilteredNodes();

    // Build node lookup & outgoing adjacency for readable chips & hover tracing
    const nodeMap = new Map((h.nodes || []).map((n) => [n.node_id, n]));
    const outgoingMap = new Map();
    for (const e of h.edges || []) {
      if (!outgoingMap.has(e.source)) outgoingMap.set(e.source, []);
      outgoingMap.get(e.source).push(e.target);
    }

    // Group filtered nodes by topological reasoning depth
    const byDepth = new Map();
    for (const n of filteredNodes) {
      const d = Number(n.depth || 0);
      if (!byDepth.has(d)) byDepth.set(d, []);
      byDepth.get(d).push(n);
    }
    const sortedDepths = Array.from(byDepth.keys()).sort((a, b) =>
      this.direction === "bottom_up" ? a - b : b - a
    );
    const maxDepth = Math.max(0, ...Array.from(byDepth.keys()));

    const auditCls =
      audit.verdict === "VALID" || audit.verdict === "CONSISTENT"
        ? "valid"
        : audit.verdict === "INCONSISTENT"
        ? "invalid"
        : "amber";

    const conflictChips = (audit.conflict_core_ids || []).length
      ? `<div style="margin-top:6px;display:flex;gap:6px;flex-wrap:wrap;align-items:center;">
          <span style="font-size:0.75rem;color:#fca5a5;">Conflicting Core:</span>
          ${audit.conflict_core_ids
            .map(
              (cid) =>
                `<button type="button" class="pf-node-ref-chip conflict" data-jump-node="${escapeHtml(
                  cid.split(".")[0]
                )}">${escapeHtml(cid)}</button>`
            )
            .join("")}
        </div>`
      : "";

    const unusedChips = (audit.unused_premise_ids || []).length
      ? `<div style="margin-top:4px;font-size:0.76rem;color:var(--text-dim);">
          Non-essential / background premises: <code>${escapeHtml(
            audit.unused_premise_ids.join(", ")
          )}</code>
        </div>`
      : "";

    const macroVerif = h.macro_verification;
    const macroProofHtml =
      this.showMacroProof && macroVerif
        ? `<div class="pf-macro-proof-drawer">
            ${
              macroVerif.proof
                ? renderSingleProofHtml(
                    `Macro Chain Proof (Lemmas → ${macroVerif.final_node_id})`,
                    macroVerif.proof
                  )
                : ""
            }
            ${
              macroVerif.truth_table
                ? renderSingleTruthTableHtml(
                    `Macro Chain Truth Table (${macroVerif.final_node_id})`,
                    macroVerif.truth_table
                  )
                : ""
            }
          </div>`
        : "";

    const academic = h.academic_profile || {};
    const isAcademic = Boolean(academic.is_academic);

    let tiersHtml = "";
    if (isAcademic && this.groupBy === "chapter") {
      const byRole = new Map();
      for (const n of filteredNodes) {
        const pr = n.paper_role || "other";
        if (!byRole.has(pr)) byRole.set(pr, []);
        byRole.get(pr).push(n);
      }
      const sortedRoles = Array.from(byRole.keys()).sort((a, b) => {
        const oa = (PAPER_ROLE_META[a] || PAPER_ROLE_META.other).order;
        const ob = (PAPER_ROLE_META[b] || PAPER_ROLE_META.other).order;
        return this.direction === "bottom_up" ? oa - ob : ob - oa;
      });
      tiersHtml = sortedRoles
        .map((pr) => {
          const roleNodes = byRole.get(pr) || [];
          const meta = PAPER_ROLE_META[pr] || PAPER_ROLE_META.other;
          return `
            <div class="pf-dag-tier" data-tier-role="${escapeHtml(pr)}">
              <div class="pf-dag-tier-label">
                <span class="pf-paper-role-pill ${meta.cls}">${escapeHtml(meta.label)}</span>
                <span>Research Chapter: ${escapeHtml(meta.label)}</span>
                <span class="pf-badge">${roleNodes.length} node${roleNodes.length === 1 ? "" : "s"}</span>
              </div>
              <div class="pf-dag-tier-grid">
                ${roleNodes.map((n) => this._renderNodeCard(n, outgoingMap, nodeMap)).join("")}
              </div>
            </div>`;
        })
        .join("");
    } else {
      tiersHtml = sortedDepths
        .map((d) => {
          const tierNodes = byDepth.get(d) || [];
          let tierLabel = `Depth ${d}: Intermediate Sub-Conclusions`;
          if (d === 0) tierLabel = "Depth 0: Foundation & Concept-Block Premises";
          else if (d === maxDepth && tierNodes.some((n) => n.role === "final_conclusion")) {
            tierLabel = `Depth ${d}: Final Conclusion Tier`;
          }
          return `
            <div class="pf-dag-tier" data-tier-depth="${d}">
              <div class="pf-dag-tier-label">
                <span>${escapeHtml(tierLabel)}</span>
                <span class="pf-badge">${tierNodes.length} node${tierNodes.length === 1 ? "" : "s"}</span>
              </div>
              <div class="pf-dag-tier-grid">
                ${tierNodes.map((n) => this._renderNodeCard(n, outgoingMap, nodeMap)).join("")}
              </div>
            </div>`;
        })
        .join("");
    }

    let academicBarHtml = "";
    if (isAcademic) {
      const roleCounts = new Map();
      for (const n of h.nodes || []) {
        const pr = n.paper_role || "other";
        roleCounts.set(pr, (roleCounts.get(pr) || 0) + 1);
      }
      const presentRoles = Array.from(roleCounts.keys()).sort(
        (a, b) =>
          (PAPER_ROLE_META[a] || PAPER_ROLE_META.other).order -
          (PAPER_ROLE_META[b] || PAPER_ROLE_META.other).order
      );
      const roleButtons = presentRoles
        .map((pr) => {
          const meta = PAPER_ROLE_META[pr] || PAPER_ROLE_META.other;
          const active = this.chapterFilter === pr ? "active" : "";
          return `<button type="button" class="pf-mini-tab ${active}" data-chapter-filter="${escapeHtml(
            pr
          )}">${escapeHtml(meta.label)} (${roleCounts.get(pr)})</button>`;
        })
        .join("");
      const skipNote =
        academic.skipped_block_count > 0
          ? `<span class="pf-badge" title="${escapeHtml((academic.skipped_sections || []).join(", "))}">Skipped ${
              academic.skipped_block_count
            } aux blocks</span>`
          : "";
      academicBarHtml = `
        <div class="pf-academic-bar">
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
            <strong style="font-size:0.8rem;color:#fff;">🎓 ${
              academic.is_arxiv
                ? `ArXiv Paper${academic.arxiv_id ? " " + escapeHtml(academic.arxiv_id) : ""}`
                : "Academic Paper"
            } Arc</strong>
            ${skipNote}
            <div class="pf-mini-tabs">
              <button type="button" class="pf-mini-tab ${this.chapterFilter === "all" ? "active" : ""}" data-chapter-filter="all">All Chapters</button>
              ${roleButtons}
            </div>
          </div>
          <div class="pf-mini-tabs" title="Switch layout between Research Chapters and Reasoning Depth">
            <button type="button" class="pf-mini-tab ${this.groupBy === "chapter" ? "active" : ""}" data-hier-groupby="chapter">📚 By Chapter Arc</button>
            <button type="button" class="pf-mini-tab ${this.groupBy === "depth" ? "active" : ""}" data-hier-groupby="depth">🌳 By Proof Depth</button>
          </div>
        </div>`;
    }

    // Build Curation & Reformulation Bar
    const allOrigNodes = this.analysis?.curation?.original_nodes || h.nodes || [];
    const totalOrigCount = allOrigNodes.length;
    const includedCount = Math.max(0, totalOrigCount - this.excludedNodeIds.size);
    const artifactNodes = allOrigNodes.filter(
      (n) => n.artifact_warning && !this.excludedNodeIds.has(n.node_id)
    );
    const artifactPrems = [];
    for (const n of allOrigNodes) {
      if (this.excludedNodeIds.has(n.node_id)) continue;
      for (const ip of n.internal_premises || []) {
        if (ip.artifact_warning && !this.excludedPremiseIds.has(ip.id)) artifactPrems.push(ip.id);
      }
    }
    const totalArtifacts = artifactNodes.length + artifactPrems.length;

    const conflictNodeIds = new Set();
    for (const cid of audit.conflict_core_ids || []) {
      conflictNodeIds.add(cid.split(".")[0]);
    }
    for (const n of h.nodes || []) {
      if (n.has_contradiction) conflictNodeIds.add(n.node_id);
    }
    const activeConflictIds = Array.from(conflictNodeIds).filter((id) => !this.excludedNodeIds.has(id));

    const excludedTotal = this.excludedNodeIds.size + this.excludedPremiseIds.size;
    const curationBarHtml = `
      <div class="pf-curation-bar ${this.dirty ? "is-dirty" : ""}">
        <div class="pf-curation-status">
          <strong>🎛️ Premise Curation</strong>
          <span class="pf-badge">${includedCount}/${totalOrigCount} nodes checked</span>
          ${
            this.excludedPremiseIds.size > 0
              ? `<span class="pf-badge amber">${this.excludedPremiseIds.size} premise(s) unchecked</span>`
              : ""
          }
          ${
            this.dirty
              ? `<span class="pf-badge amber">● Pending changes — click Reformulate Logic</span>`
              : excludedTotal > 0
              ? `<span class="pf-badge valid">✓ Reformulated (${excludedTotal} excluded)</span>`
              : `<span style="font-size:0.75rem;color:var(--text-dim);">Uncheck swept-up headings, labels, or conflicting nodes then reformulate.</span>`
          }
        </div>
        <div class="pf-curation-actions">
          ${
            totalArtifacts > 0
              ? `<button type="button" class="btn btn-outline btn-sm" id="pf-btn-uncheck-artifacts" title="Uncheck nodes & premises flagged as likely section headings or labels">
                  🧹 Uncheck Artifacts (${totalArtifacts})
                </button>`
              : ""
          }
          ${
            activeConflictIds.length > 0
              ? `<button type="button" class="btn btn-danger-outline btn-sm" id="pf-btn-uncheck-conflicts" title="Uncheck contradicting nodes to resolve SAT conflicts">
                  ⚡ Uncheck Contradicting (${activeConflictIds.length > 1 ? activeConflictIds.length - 1 : activeConflictIds.length})
                </button>`
              : ""
          }
          ${
            this.excludedNodeIds.size > 0
              ? `<button type="button" class="btn btn-outline btn-sm" id="pf-btn-toggle-excluded">
                  ${this.showExcluded ? "🙈 Hide Excluded" : `👁️ Show Excluded (${this.excludedNodeIds.size})`}
                </button>`
              : ""
          }
          ${
            excludedTotal > 0
              ? `<button type="button" class="btn btn-outline btn-sm" id="pf-btn-recheck-all">↩️ Re-Check All</button>`
              : ""
          }
          <button type="button" class="btn ${this.dirty ? "btn-emerald" : "btn-primary"} btn-sm" id="pf-btn-reformulate" ${
      this.reformulating || (!this.dirty && excludedTotal === 0) ? "disabled" : ""
    }>
            ${this.reformulating ? "⏳ Reformulating..." : `🔄 Reformulate Logic${excludedTotal ? ` (${excludedTotal} removed)` : ""}`}
          </button>
        </div>
      </div>`;

    this.container.innerHTML = `
      <div class="pf-hier-shell">
        <!-- Metrics Summary Strip -->
        <div class="pf-hier-metrics">
          <div class="pf-metric-tile">
            <span class="pf-metric-val">${m.node_count || 0}</span>
            <span class="pf-metric-lbl">Logic Nodes</span>
          </div>
          <div class="pf-metric-tile">
            <span class="pf-metric-val">${m.sub_conclusion_count || 0}</span>
            <span class="pf-metric-lbl">Sub-Conclusions</span>
          </div>
          <div class="pf-metric-tile">
            <span class="pf-metric-val">${(m.max_chain_depth || 0) + 1}</span>
            <span class="pf-metric-lbl">Chain Depth</span>
          </div>
          <div class="pf-metric-tile">
            <span class="pf-metric-val" style="color:var(--accent-emerald);">${m.verified_nodes || 0}</span>
            <span class="pf-metric-lbl">Verified Lemmas</span>
          </div>
          <div class="pf-metric-tile">
            <span class="pf-metric-val" style="color:var(--accent-amber);">${m.implicit_bridges || 0}</span>
            <span class="pf-metric-lbl">Implicit Bridges</span>
          </div>
          <div class="pf-metric-tile">
            <span class="pf-metric-val" style="color:var(--accent-cyan);">${ch.chunk_count || 1}</span>
            <span class="pf-metric-lbl">Chunks (${ch.map_llm_calls || 0}M/${ch.reduce_llm_calls || 0}R)</span>
          </div>
        </div>

        <!-- Executive Chain-of-Thought + Global SAT Audit -->
        <div class="pf-hier-banners">
          <div class="pf-exec-chain-box">
            <div class="pf-exec-chain-head">
              <strong>🧠 Document Chain-of-Thought Spine</strong>
              ${
                macroVerif
                  ? `<button type="button" class="btn btn-outline btn-sm" id="pf-btn-toggle-macro-proof">
                      ${this.showMacroProof ? "Hide Macro Lemma Proof" : "⚖️ View Macro Lemma Proof"}
                    </button>`
                  : ""
              }
            </div>
            <p class="pf-exec-chain-text">${escapeHtml(h.executive_chain || "No chain narrative generated.")}</p>
            ${macroProofHtml}
          </div>

          <div class="pf-global-audit-box">
            <div class="pf-exec-chain-head">
              <strong>🛡️ Global Document SAT Audit</strong>
              <span class="pf-badge ${auditCls}">${escapeHtml(audit.verdict || "N/A")}</span>
            </div>
            <p class="pf-exec-chain-text">${escapeHtml(audit.explanation || "")}</p>
            ${conflictChips}
            ${unusedChips}
          </div>
        </div>

        <!-- Curation & Reformulation Bar -->
        ${curationBarHtml}

        <!-- Controls Toolbar -->
        ${academicBarHtml}
        <div class="pf-hier-toolbar">
          <div class="pf-mini-tabs" role="group" aria-label="Hierarchy node filter">
            <button type="button" class="pf-mini-tab ${this.filterMode === "all" ? "active" : ""}" data-hier-filter="all">All (${(h.nodes || []).length})</button>
            <button type="button" class="pf-mini-tab ${this.filterMode === "critical" ? "active" : ""}" data-hier-filter="critical">★ Critical Spine (${(h.critical_path_ids || []).length})</button>
            <button type="button" class="pf-mini-tab ${this.filterMode === "macro" ? "active" : ""}" data-hier-filter="macro">Sub-Conclusions</button>
            <button type="button" class="pf-mini-tab ${this.filterMode === "issues" ? "active" : ""}" data-hier-filter="issues">Bridges &amp; Issues</button>
          </div>

          <div class="pf-hier-right-controls">
            <input type="search" id="pf-hier-search" class="pf-hier-search" placeholder="Filter by symbol, section, claim..." value="${escapeHtml(
              this.searchQuery
            )}" />
            <button type="button" class="btn btn-outline btn-sm" id="pf-hier-dir-btn" title="Flip reasoning direction">
              ${this.direction === "bottom_up" ? "⬇️ Premises → Final" : "⬆️ Final ← Premises"}
            </button>
            <button type="button" class="btn btn-outline btn-sm" id="pf-hier-expand-all">Expand All</button>
            <button type="button" class="btn btn-outline btn-sm" id="pf-hier-collapse-all">Collapse All</button>
          </div>
        </div>

        <!-- Edge Legend -->
        <div class="pf-edge-legend">
          <span><i style="background:${EDGE_COLORS.serial};"></i> Serial Chain</span>
          <span><i style="background:${EDGE_COLORS.linked};"></i> Linked Support</span>
          <span><i style="background:${EDGE_COLORS.convergent};"></i> Convergent Support</span>
          <span><i style="background:${EDGE_COLORS.implicit_bridge};"></i> Implicit Bridge (Enthymeme)</span>
          <span><i style="background:${EDGE_COLORS.contradicts};"></i> Rebuts / Contradicts</span>
          <span style="margin-left:auto;color:var(--text-dim);">Hover any node to highlight its logical lineage • Click to inspect proof</span>
        </div>

        <!-- Tiered DAG Canvas with SVG Connector Overlay -->
        <div class="pf-dag-canvas" id="pf-dag-canvas">
          <svg class="pf-dag-svg" id="pf-dag-svg" aria-hidden="true"></svg>
          <div class="pf-dag-tiers">
            ${
              tiersHtml ||
              `<div style="padding:20px;color:var(--text-dim);text-align:center;">No logic nodes match the current filter.</div>`
            }
          </div>
        </div>
      </div>`;

    this._bindEvents();
    this._scheduleDrawEdges();
  }

  _bindEvents() {
    // Filter buttons
    this.container.querySelectorAll("[data-hier-filter]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.filterMode = btn.dataset.hierFilter;
        this.render();
      });
    });

    // Academic chapter filter & group-by buttons
    this.container.querySelectorAll("[data-chapter-filter]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.chapterFilter = btn.dataset.chapterFilter;
        this.render();
      });
    });
    this.container.querySelectorAll("[data-hier-groupby]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.groupBy = btn.dataset.hierGroupby;
        this.render();
      });
    });

    // Direction toggle
    this.container.querySelector("#pf-hier-dir-btn")?.addEventListener("click", () => {
      this.direction = this.direction === "bottom_up" ? "top_down" : "bottom_up";
      this.render();
    });

    // Expand / Collapse all
    this.container.querySelector("#pf-hier-expand-all")?.addEventListener("click", () => {
      for (const n of this._getFilteredNodes()) this.expandedIds.add(n.node_id);
      this.render();
    });
    this.container.querySelector("#pf-hier-collapse-all")?.addEventListener("click", () => {
      this.expandedIds.clear();
      this.render();
    });

    // Macro proof drawer toggle
    this.container.querySelector("#pf-btn-toggle-macro-proof")?.addEventListener("click", () => {
      this.showMacroProof = !this.showMacroProof;
      this.render();
    });

    // Search filter
    const searchEl = this.container.querySelector("#pf-hier-search");
    if (searchEl) {
      searchEl.addEventListener("input", (e) => {
        this.searchQuery = e.target.value;
        this.render();
        const fresh = this.container.querySelector("#pf-hier-search");
        if (fresh) {
          fresh.focus();
          fresh.setSelectionRange(fresh.value.length, fresh.value.length);
        }
      });
    }

    // Node toggle expand/collapse
    this.container.querySelectorAll("[data-toggle-node]").forEach((el) => {
      el.addEventListener("click", (e) => {
        if (
          e.target.closest("[data-jump-node]") ||
          e.target.closest("[data-eval-node]") ||
          e.target.closest(".pf-check-wrap") ||
          e.target.closest("input[type='checkbox']")
        ) {
          return;
        }
        const nid = el.dataset.toggleNode;
        if (this.expandedIds.has(nid)) this.expandedIds.delete(nid);
        else this.expandedIds.add(nid);
        this.render();
      });
    });

    // Node include/exclude checkboxes
    this.container.querySelectorAll("[data-check-node]").forEach((cb) => {
      cb.addEventListener("change", (e) => {
        e.stopPropagation();
        const nid = cb.dataset.checkNode;
        if (cb.checked) this.excludedNodeIds.delete(nid);
        else this.excludedNodeIds.add(nid);
        this.dirty = true;
        this.render();
      });
    });

    // Internal premise include/exclude checkboxes
    this.container.querySelectorAll("[data-check-prem]").forEach((cb) => {
      cb.addEventListener("change", (e) => {
        e.stopPropagation();
        const pid = cb.dataset.checkPrem;
        if (cb.checked) this.excludedPremiseIds.delete(pid);
        else this.excludedPremiseIds.add(pid);
        this.dirty = true;
        this.render();
      });
    });

    // Bulk curation actions
    this.container.querySelector("#pf-btn-uncheck-artifacts")?.addEventListener("click", () => {
      const origNodes = this.analysis?.curation?.original_nodes || this.data?.nodes || [];
      for (const n of origNodes) {
        if (n.artifact_warning) this.excludedNodeIds.add(n.node_id);
        for (const ip of n.internal_premises || []) {
          if (ip.artifact_warning) this.excludedPremiseIds.add(ip.id);
        }
      }
      this.dirty = true;
      this.render();
    });

    this.container.querySelector("#pf-btn-uncheck-conflicts")?.addEventListener("click", () => {
      const audit = this.data?.global_audit || {};
      const conflictIds = [];
      for (const cid of audit.conflict_core_ids || []) {
        const root = cid.split(".")[0];
        if (!conflictIds.includes(root)) conflictIds.push(root);
      }
      for (const n of this.data?.nodes || []) {
        if (n.has_contradiction && !conflictIds.includes(n.node_id)) conflictIds.push(n.node_id);
      }
      const activeConflicts = conflictIds.filter((id) => !this.excludedNodeIds.has(id));
      // Keep the earliest anchor node in a multi-node conflict, uncheck the contradicting later ones
      const toUncheck = activeConflicts.length > 1 ? activeConflicts.slice(1) : activeConflicts;
      for (const nid of toUncheck) this.excludedNodeIds.add(nid);
      this.dirty = true;
      this.render();
    });

    this.container.querySelector("#pf-btn-toggle-excluded")?.addEventListener("click", () => {
      this.showExcluded = !this.showExcluded;
      this.render();
    });

    this.container.querySelector("#pf-btn-recheck-all")?.addEventListener("click", () => {
      this.excludedNodeIds.clear();
      this.excludedPremiseIds.clear();
      this.dirty = true;
      this.render();
    });

    this.container.querySelector("#pf-btn-reformulate")?.addEventListener("click", async () => {
      if (this.reformulating || typeof this.onReformulate !== "function") return;
      this.reformulating = true;
      this.render();
      try {
        await this.onReformulate({
          excludedNodeIds: Array.from(this.excludedNodeIds),
          excludedPremiseIds: Array.from(this.excludedPremiseIds),
        });
      } finally {
        this.reformulating = false;
        this.render();
      }
    });

    // Jump to referenced node
    this.container.querySelectorAll("[data-jump-node]").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        const targetId = btn.dataset.jumpNode;
        const targetCard = this.container.querySelector(`[data-node-id="${CSS.escape(targetId)}"]`);
        if (targetCard) {
          targetCard.scrollIntoView({ behavior: "smooth", block: "center" });
          targetCard.classList.add("flash-highlight");
          setTimeout(() => targetCard.classList.remove("flash-highlight"), 1200);
        }
      });
    });

    // Load node into Direct Symbolic Evaluator
    this.container.querySelectorAll("[data-eval-node]").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        const nid = btn.dataset.evalNode;
        const node = (this.data?.nodes || []).find((n) => n.node_id === nid);
        if (node && typeof this.onLoadNodeToEvaluator === "function") {
          this.onLoadNodeToEvaluator(node, this.data);
        }
      });
    });

    // Hover lineage tracing (ancestors + descendants)
    const cards = this.container.querySelectorAll(".pf-logic-node");
    cards.forEach((card) => {
      card.addEventListener("mouseenter", () => this._highlightLineage(card.dataset.nodeId));
      card.addEventListener("mouseleave", () => this._clearLineageHighlight());
    });

    // Redraw SVG arrows on container resize
    const canvas = this.container.querySelector("#pf-dag-canvas");
    if (this._resizeObserver) this._resizeObserver.disconnect();
    if (canvas && typeof ResizeObserver !== "undefined") {
      this._resizeObserver = new ResizeObserver(() => this._scheduleDrawEdges());
      this._resizeObserver.observe(canvas);
    }
  }

  _collectLineage(rootId) {
    const edges = this.data?.edges || [];
    const related = new Set([rootId]);

    // Ancestors
    const upQueue = [rootId];
    while (upQueue.length) {
      const cur = upQueue.shift();
      for (const e of edges) {
        if (e.target === cur && !related.has(e.source)) {
          related.add(e.source);
          upQueue.push(e.source);
        }
      }
    }
    // Descendants
    const downQueue = [rootId];
    while (downQueue.length) {
      const cur = downQueue.shift();
      for (const e of edges) {
        if (e.source === cur && !related.has(e.target)) {
          related.add(e.target);
          downQueue.push(e.target);
        }
      }
    }
    return related;
  }

  _highlightLineage(rootId) {
    const related = this._collectLineage(rootId);
    this.container.querySelectorAll(".pf-logic-node").forEach((el) => {
      const inLineage = related.has(el.dataset.nodeId);
      el.classList.toggle("lineage-focus", inLineage);
      el.classList.toggle("lineage-dim", !inLineage);
    });
    this.container.querySelectorAll(".pf-dag-edge-path").forEach((path) => {
      const hit = related.has(path.dataset.source) && related.has(path.dataset.target);
      path.classList.toggle("edge-focus", hit);
      path.classList.toggle("edge-dim", !hit);
    });
  }

  _clearLineageHighlight() {
    this.container.querySelectorAll(".pf-logic-node").forEach((el) => {
      el.classList.remove("lineage-focus", "lineage-dim");
    });
    this.container.querySelectorAll(".pf-dag-edge-path").forEach((path) => {
      path.classList.remove("edge-focus", "edge-dim");
    });
  }

  _scheduleDrawEdges() {
    if (this._rafDraw) cancelAnimationFrame(this._rafDraw);
    this._rafDraw = requestAnimationFrame(() => this.drawEdges());
  }

  drawEdges() {
    const canvas = this.container?.querySelector("#pf-dag-canvas");
    const svg = this.container?.querySelector("#pf-dag-svg");
    if (!canvas || !svg || !this.data) return;

    const canvasRect = canvas.getBoundingClientRect();
    if (!canvasRect.width || !canvasRect.height) return;

    svg.setAttribute("width", String(Math.ceil(canvasRect.width)));
    svg.setAttribute("height", String(Math.ceil(canvasRect.height)));
    svg.setAttribute("viewBox", `0 0 ${Math.ceil(canvasRect.width)} ${Math.ceil(canvasRect.height)}`);

    const cardMap = new Map();
    canvas.querySelectorAll(".pf-logic-node").forEach((el) => {
      cardMap.set(el.dataset.nodeId, el.getBoundingClientRect());
    });

    const defs = Object.entries(EDGE_COLORS)
      .map(
        ([rel, color]) => `
        <marker id="pf-arrow-${rel}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="${color}"></path>
        </marker>`
      )
      .join("");

    const paths = [];
    for (const e of this.data.edges || []) {
      const srcR = cardMap.get(e.source);
      const tgtR = cardMap.get(e.target);
      if (!srcR || !tgtR) continue;

      const x1 = srcR.left - canvasRect.left + srcR.width / 2;
      const x2 = tgtR.left - canvasRect.left + tgtR.width / 2;

      let y1, y2;
      if (srcR.bottom <= tgtR.top + 8) {
        y1 = srcR.bottom - canvasRect.top;
        y2 = tgtR.top - canvasRect.top;
      } else if (tgtR.bottom <= srcR.top + 8) {
        y1 = srcR.top - canvasRect.top;
        y2 = tgtR.bottom - canvasRect.top;
      } else {
        // Same-tier edge: connect via top arc
        y1 = srcR.top - canvasRect.top + 12;
        y2 = tgtR.top - canvasRect.top + 12;
      }

      const dy = Math.max(28, Math.abs(y2 - y1) * 0.45);
      const c1y = y1 <= y2 ? y1 + dy : y1 - dy;
      const c2y = y1 <= y2 ? y2 - dy : y2 + dy;
      const d = `M ${x1.toFixed(1)} ${y1.toFixed(1)} C ${x1.toFixed(1)} ${c1y.toFixed(
        1
      )}, ${x2.toFixed(1)} ${c2y.toFixed(1)}, ${x2.toFixed(1)} ${y2.toFixed(1)}`;

      const color = EDGE_COLORS[e.relation] || EDGE_COLORS.serial;
      const dashed =
        e.relation === "implicit_bridge" || e.relation === "rebuts" || e.relation === "contradicts"
          ? `stroke-dasharray="6 4"`
          : "";
      const width = e.on_critical_path ? "2.4" : "1.6";
      const opacity = e.on_critical_path ? "0.9" : "0.55";

      paths.push(
        `<path class="pf-dag-edge-path" data-source="${escapeHtml(
          e.source
        )}" data-target="${escapeHtml(e.target)}" d="${d}" fill="none" stroke="${color}" stroke-width="${width}" stroke-opacity="${opacity}" ${dashed} marker-end="url(#pf-arrow-${
          EDGE_COLORS[e.relation] ? e.relation : "serial"
        })"></path>`
      );
    }

    svg.innerHTML = `<defs>${defs}</defs><g>${paths.join("")}</g>`;
  }
}
