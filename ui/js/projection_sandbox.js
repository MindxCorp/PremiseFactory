/**
 * PremiseFactory Conclusion Projection Sandbox (ui/js/projection_sandbox.js)
 *
 * Interactive "What-If" & Alternate-View Sandbox where users can:
 * - Sync propositions & premises from the current extracted document (or start fresh)
 * - Add, edit, toggle, negate (~ Flip), or remove propositions & premises
 * - Project multiple formal Primary Conclusions, Intermediate Sub-Conclusions,
 *   Alternate Logical Views (Contrapositives/DeM/Impl), Hypothetical Unlockable
 *   Conclusions (with 1-click "Add Assumption"), Counterfactual Flips, and
 *   optional SAT-verified LLM Alternate-Perspective conclusions!
 */

import { api } from "./api.js";
import { escapeHtml, renderSingleProofHtml } from "./renderers.js";

const SAMPLE_SCENARIO = {
  propositions: [
    { symbol: "S", kind: "proposition", meaning: "Symbol graph indexing is enabled" },
    { symbol: "T", kind: "proposition", meaning: "Exploration token cost drops sharply" },
    { symbol: "L", kind: "proposition", meaning: "Target repository has LSP support" },
    { symbol: "F", kind: "proposition", meaning: "Lexical grep fallback is triggered" },
    { symbol: "A", kind: "proposition", meaning: "Agent stays within latency budget" },
    { symbol: "D", kind: "proposition", meaning: "Automated deployment is approved" },
  ],
  premises: [
    { id: "P1", included: true, simplified_text: "If symbol graph indexing is enabled, then exploration token cost drops sharply.", copi: "S ⊃ T", ast: "(IMP S T)" },
    { id: "P2", included: true, simplified_text: "If exploration token cost drops sharply, then the agent stays within latency budget.", copi: "T ⊃ A", ast: "(IMP T A)" },
    { id: "P3", included: true, simplified_text: "Either target repository has LSP support or lexical grep fallback is triggered.", copi: "L ∨ F", ast: "(OR L F)" },
    { id: "P4", included: true, simplified_text: "If target repository has LSP support, then symbol graph indexing is enabled.", copi: "L ⊃ S", ast: "(IMP L S)" },
    { id: "P5", included: true, simplified_text: "Target repository has LSP support.", copi: "L", ast: "L" },
    { id: "P6", included: false, simplified_text: "If the agent stays within latency budget, then automated deployment is approved.", copi: "A ⊃ D", ast: "(IMP A D)" },
  ],
};

export class ConclusionProjectionSandbox {
  constructor(containerEl, { onStateChange = null, getLastAnalysis = null } = {}) {
    this.container = containerEl;
    this.onStateChange = onStateChange;
    this.getLastAnalysis = getLastAnalysis;

    this.propositions = [];
    this.premises = [];
    this.perspective = "deductive";
    this.customAngle = "";
    this.useLlm = false;
    this.lastProjection = null;
    this.expandedProofIds = new Set();
    this.loading = false;
    this.errorMsg = "";
    this.draftPremise = "";
    this.draftSym = "";
    this.draftMeaning = "";
  }

  exportState() {
    return {
      propositions: this.propositions,
      premises: this.premises,
      perspective: this.perspective,
      customAngle: this.customAngle,
      useLlm: this.useLlm,
      lastProjection: this.lastProjection,
    };
  }

  hydrateState(saved) {
    if (!saved || typeof saved !== "object") return;
    if (Array.isArray(saved.propositions)) this.propositions = saved.propositions;
    if (Array.isArray(saved.premises)) this.premises = saved.premises;
    if (saved.perspective) this.perspective = saved.perspective;
    if (typeof saved.customAngle === "string") this.customAngle = saved.customAngle;
    if (typeof saved.useLlm === "boolean") this.useLlm = saved.useLlm;
    if (saved.lastProjection) this.lastProjection = saved.lastProjection;
    this.render();
  }

  clear() {
    this.propositions = [];
    this.premises = [];
    this.lastProjection = null;
    this.expandedProofIds.clear();
    this.errorMsg = "";
    this._notifyChange();
    this.render();
  }

  syncFromAnalysis(analysis, { autoProject = true } = {}) {
    if (!analysis) return;
    const registry = analysis.entity_registry || [];
    const nodes = analysis.hierarchy?.nodes || [];
    const args = analysis.arguments || [];

    this.propositions = registry.map((e) => ({
      symbol: e.symbol,
      kind: e.kind || "proposition",
      meaning: e.meaning || e.symbol,
    }));

    // Collect deduplicated base & non-final premises (or all foundation/concept assertions + internal premises)
    const prems = [];
    const seenAst = new Set();
    const finalIds = new Set(analysis.hierarchy?.final_conclusion_ids || []);

    const pushPrem = (simplified_text, copi, ast, source_node_id = null) => {
      if (!ast || seenAst.has(ast)) return;
      seenAst.add(ast);
      prems.push({
        id: `P${prems.length + 1}`,
        included: true,
        simplified_text: simplified_text || copi,
        copi: copi || ast,
        ast,
        source_node_id,
      });
    };

    if (nodes.length) {
      for (const n of nodes) {
        const isFinal = n.role === "final_conclusion" || finalIds.has(n.node_id);
        const lv = n.local_verification?.verdict;
        // Include internal supporting premises of every node
        for (const ip of n.internal_premises || []) {
          pushPrem(ip.simplified_text, ip.copi, ip.ast, n.node_id);
        }
        // Include foundation / un-derived concept blocks (and non-final rules) as premises
        if (!isFinal && lv !== "VALID") {
          pushPrem(n.summary_claim, n.copi, n.ast, n.node_id);
        }
      }
      // Fallback if all non-final nodes were locally valid (e.g. single syllogism)
      if (!prems.length) {
        for (const arg of args) {
          for (const p of arg.premises || []) {
            pushPrem(p.simplified_text, p.copi, p.ast, arg.node_id || null);
          }
        }
      }
    } else {
      for (const arg of args) {
        for (const p of arg.premises || []) {
          pushPrem(p.simplified_text, p.copi, p.ast, null);
        }
      }
    }

    this.premises = prems;
    this.expandedProofIds.clear();
    this.errorMsg = "";
    this._notifyChange();
    this.render();
    if (autoProject && this.premises.length) {
      this.runProjection({ useLlmOverride: false });
    }
  }

  _notifyChange() {
    if (typeof this.onStateChange === "function") {
      this.onStateChange(this.exportState());
    }
  }

  _nextPremiseId() {
    let n = this.premises.length + 1;
    const used = new Set(this.premises.map((p) => p.id));
    while (used.has(`P${n}`)) n++;
    return `P${n}`;
  }

  async addPremiseFromText(text) {
    const clean = (text || "").trim();
    if (!clean) return;
    this.errorMsg = "";
    try {
      const parsed = await api.parseSandboxPremise({
        text: clean,
        propositions: this.propositions,
      });
      // Merge newly discovered propositions cleanly
      const existingSyms = new Set(this.propositions.map((p) => p.symbol));
      for (const prop of parsed.propositions || []) {
        if (!existingSyms.has(prop.symbol)) {
          this.propositions.push(prop);
          existingSyms.add(prop.symbol);
        }
      }
      this.premises.push({
        id: this._nextPremiseId(),
        included: true,
        simplified_text: parsed.simplified_text,
        copi: parsed.copi,
        ast: parsed.ast,
      });
      this.draftPremise = "";
      this._notifyChange();
      await this.runProjection({ useLlmOverride: false });
    } catch (err) {
      this.errorMsg = err.message || "Could not parse premise.";
      this.render();
    }
  }

  async addPremiseDirect({ simplified_text, copi, ast }) {
    if (!ast) return;
    if (this.premises.some((p) => p.ast === ast && p.included)) return;
    this.premises.push({
      id: this._nextPremiseId(),
      included: true,
      simplified_text: simplified_text || copi || ast,
      copi: copi || ast,
      ast,
    });
    this._notifyChange();
    await this.runProjection({ useLlmOverride: false });
  }

  async flipPremise(premiseId) {
    const p = this.premises.find((x) => x.id === premiseId);
    if (!p) return;
    const isNeg = p.ast.startsWith("(NOT ") && p.ast.endsWith(")");
    const flippedAst = isNeg ? p.ast.slice(5, -1).trim() : `(NOT ${p.ast})`;
    try {
      const parsed = await api.parseSandboxPremise({
        text: flippedAst,
        propositions: this.propositions,
      });
      p.ast = parsed.ast;
      p.copi = parsed.copi;
      p.simplified_text = parsed.simplified_text;
      p.included = true;
      this._notifyChange();
      await this.runProjection({ useLlmOverride: false });
    } catch (err) {
      this.errorMsg = err.message;
      this.render();
    }
  }

  async runProjection({ useLlmOverride = null } = {}) {
    const useLlm = useLlmOverride !== null ? useLlmOverride : this.useLlm;
    this.loading = true;
    this.errorMsg = "";
    this.render();

    try {
      const res = await api.projectConclusions({
        propositions: this.propositions,
        premises: this.premises,
        perspective: this.perspective,
        customAngle: this.customAngle,
        useLlm,
      });
      this.lastProjection = res;
    } catch (err) {
      this.errorMsg = err.message || "Projection failed.";
    } finally {
      this.loading = false;
      this._notifyChange();
      this.render();
    }
  }

  _renderConclusionCard(item, badgeLabel, badgeCls = "valid") {
    const isProofOpen = this.expandedProofIds.has(item.id);
    const hasProof = Boolean(item.proof?.steps?.length);
    return `
      <div class="pf-proj-card">
        <div class="pf-proj-card-head">
          <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
            <span class="pf-node-id-pill">${escapeHtml(item.id)}</span>
            <span class="pf-badge ${badgeCls}">${escapeHtml(badgeLabel)}</span>
            ${item.rule ? `<span class="pf-badge">Rule: ${escapeHtml(item.rule)}</span>` : ""}
            ${item.depth ? `<span class="pf-badge">Depth ${item.depth}</span>` : ""}
          </div>
          <div style="display:flex;gap:6px;flex-wrap:wrap;">
            ${
              hasProof
                ? `<button type="button" class="btn btn-outline btn-sm" data-toggle-proof="${escapeHtml(item.id)}">
                    ${isProofOpen ? "▾ Hide Proof" : "⚖️ Proof"}
                  </button>`
                : ""
            }
            <button type="button" class="btn btn-outline btn-sm" data-promote-ast="${escapeHtml(
              item.ast
            )}" data-promote-copi="${escapeHtml(item.copi)}" data-promote-text="${escapeHtml(
              item.english
            )}" title="Add this derived conclusion as a sandbox premise to chain further">
              ➕ Add as Premise
            </button>
          </div>
        </div>
        <div class="pf-proj-english">${escapeHtml(item.english)}</div>
        <div class="pf-node-formula-row">
          <span class="pf-node-copi">${escapeHtml(item.copi)}</span>
          <span class="pf-node-ast">${escapeHtml(item.ast)}</span>
        </div>
        ${
          isProofOpen && hasProof
            ? `<div style="margin-top:8px;">${renderSingleProofHtml(`${item.id} Derivation`, item.proof)}</div>`
            : ""
        }
      </div>`;
  }

  _renderResultsColumn() {
    if (this.loading) {
      return `<div class="pf-status-banner info">⏳ Projecting formal conclusions${
        this.useLlm ? " & LLM alternate perspectives" : ""
      }...</div>`;
    }
    if (!this.lastProjection) {
      return `
        <div class="pf-arg-section" style="text-align:center;padding:28px 18px;">
          <div style="font-size:1.6rem;margin-bottom:6px;">🔮</div>
          <strong style="color:#fff;">Ready to Project Possible Conclusions</strong>
          <p style="color:var(--text-muted);font-size:0.84rem;margin-top:6px;">
            Sync premises from your extracted document, load the sample scenario, or add your own propositions &amp; premises on the left, then click <strong>🔮 Project Possible Conclusions</strong>.
          </p>
        </div>`;
    }

    const r = this.lastProjection;
    const audit = r.audit || {};
    const auditCls =
      audit.consistent === false ? "invalid" : audit.verdict === "NO_PREMISES" ? "amber" : "valid";

    const primaryHtml = (r.primary_conclusions || []).length
      ? r.primary_conclusions.map((c) => this._renderConclusionCard(c, "✅ ENTAILED CONCLUSION", "valid")).join("")
      : `<div class="pf-node-meta-dim">No multi-step terminal conclusions derived yet. Try adding a premise or checking the Hypotheticals below to see what unlocks!</div>`;

    const subHtml = (r.sub_conclusions || []).length
      ? r.sub_conclusions.map((c) => this._renderConclusionCard(c, "🧩 SUB-CONCLUSION", "")).join("")
      : `<div class="pf-node-meta-dim">No additional intermediate sub-conclusions.</div>`;

    const altHtml = (r.alternate_views || []).length
      ? r.alternate_views
          .map(
            (a) => `
          <div class="pf-proj-card alt">
            <div class="pf-proj-card-head">
              <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
                <span class="pf-badge">${escapeHtml(a.view_label)}</span>
                <span class="pf-node-meta-dim">from ${escapeHtml(a.source_label)} (<code>${escapeHtml(
                  a.source_copi
                )}</code>)</span>
              </div>
              <button type="button" class="btn btn-outline btn-sm" data-promote-ast="${escapeHtml(
                a.ast
              )}" data-promote-copi="${escapeHtml(a.copi)}" data-promote-text="${escapeHtml(
                a.english
              )}">➕ Add</button>
            </div>
            <div class="pf-proj-english">${escapeHtml(a.english)}</div>
            <div class="pf-node-formula-row">
              <span class="pf-node-copi">${escapeHtml(a.copi)}</span>
              <span class="pf-node-ast">${escapeHtml(a.ast)}</span>
            </div>
          </div>`
          )
          .join("")
      : `<div class="pf-node-meta-dim">No equivalent alternate reframings generated for current premises.</div>`;

    const hypHtml = (r.hypothetical_conclusions || []).length
      ? r.hypothetical_conclusions
          .map(
            (h) => `
          <div class="pf-proj-card hyp">
            <div class="pf-proj-card-head">
              <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
                <span class="pf-badge amber">🌉 IF YOU ASSUME</span>
                <code style="color:#fde68a;font-size:0.82rem;">${escapeHtml(h.assumption_copi)}</code>
                <span class="pf-node-meta-dim">${escapeHtml(h.trigger_reason)}</span>
              </div>
              <button type="button" class="btn btn-emerald btn-sm" data-promote-ast="${escapeHtml(
                h.assumption_ast
              )}" data-promote-copi="${escapeHtml(h.assumption_copi)}" data-promote-text="${escapeHtml(
                h.assumption_english
              )}">➕ Add Assumption</button>
            </div>
            <div style="font-size:0.82rem;color:#fde68a;margin-bottom:6px;">
              Suppose: <em>${escapeHtml(h.assumption_english)}</em>
            </div>
            <div class="pf-hyp-unlocks">
              ${(h.unlocked_conclusions || [])
                .map(
                  (u) => `
                <div class="pf-hyp-unlock-row">
                  <span class="pf-badge valid">Unlocks (${escapeHtml(u.rule)})</span>
                  <strong style="color:#fff;">${escapeHtml(u.english)}</strong>
                  <code style="color:var(--accent-cyan);">${escapeHtml(u.copi)}</code>
                </div>`
                )
                .join("")}
            </div>
          </div>`
          )
          .join("")
      : `<div class="pf-node-meta-dim">No single-assumption unlockable chains remaining (all active conditionals are already triggered or resolved).</div>`;

    const cfHtml = (r.counterfactuals || []).length
      ? r.counterfactuals
          .map(
            (cf) => `
          <div class="pf-proj-card cf">
            <div class="pf-proj-card-head">
              <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
                <span class="pf-badge">🔀 WHAT IF ${escapeHtml(cf.premise_id)} FLIPS?</span>
                <code>${escapeHtml(cf.original_copi)}</code> → <code style="color:#f472b6;">${escapeHtml(
                  cf.flipped_copi
                )}</code>
                ${cf.lost_count ? `<span class="pf-node-meta-dim">(${cf.lost_count} current conclusion(s) lost)</span>` : ""}
              </div>
              <button type="button" class="btn btn-outline btn-sm" data-apply-flip="${escapeHtml(cf.premise_id)}">
                🔀 Apply Flip
              </button>
            </div>
            <div style="font-size:0.8rem;color:var(--text-muted);margin-bottom:5px;">
              Alternate premise: ${escapeHtml(cf.flipped_english)}
            </div>
            ${
              (cf.emergent_conclusions || []).length
                ? `<div class="pf-hyp-unlocks">
                    ${cf.emergent_conclusions
                      .map(
                        (u) => `
                      <div class="pf-hyp-unlock-row">
                        <span class="pf-badge amber">Emerges (${escapeHtml(u.rule)})</span>
                        <strong style="color:#fff;">${escapeHtml(u.english)}</strong>
                        <code style="color:#f472b6;">${escapeHtml(u.copi)}</code>
                      </div>`
                      )
                      .join("")}
                  </div>`
                : `<div class="pf-node-meta-dim">Flipping ${escapeHtml(cf.premise_id)} invalidates ${cf.lost_count} downstream conclusion(s) without deriving a new atomic opposite.</div>`
            }
          </div>`
          )
          .join("")
      : `<div class="pf-node-meta-dim">No consistent single-premise counterfactual flips available.</div>`;

    let llmHtml = "";
    if ((r.llm_perspectives || []).length || r.llm_note) {
      const llmCards = (r.llm_perspectives || [])
        .map((lp) => {
          const sCls =
            lp.sat_status === "STRICTLY_ENTAILED"
              ? "valid"
              : lp.sat_status === "CONFLICTS_WITH_PREMISES"
              ? "invalid"
              : "amber";
          return `
            <div class="pf-proj-card llm">
              <div class="pf-proj-card-head">
                <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
                  <strong style="color:#fff;">${escapeHtml(lp.title)}</strong>
                  <span class="pf-badge ${sCls}">${escapeHtml(lp.sat_status.replace(/_/g, " "))}</span>
                  <span class="pf-badge">${escapeHtml(lp.perspective_tag)}</span>
                </div>
                ${
                  lp.required_bridge_ast
                    ? `<button type="button" class="btn btn-emerald btn-sm" data-promote-ast="${escapeHtml(
                        lp.required_bridge_ast
                      )}" data-promote-copi="${escapeHtml(
                        lp.required_bridge_copi || lp.required_bridge_ast
                      )}" data-promote-text="${escapeHtml(
                        lp.required_bridge_english || lp.required_bridge_ast
                      )}">➕ Add Bridge Premise</button>`
                    : ""
                }
              </div>
              <div class="pf-proj-english">${escapeHtml(lp.english)}</div>
              ${lp.rationale ? `<div style="font-size:0.79rem;color:var(--text-muted);">${escapeHtml(lp.rationale)}</div>` : ""}
              ${
                lp.copi
                  ? `<div class="pf-node-formula-row">
                      <span class="pf-node-copi">${escapeHtml(lp.copi)}</span>
                      <span class="pf-node-ast">${escapeHtml(lp.ast)}</span>
                    </div>`
                  : ""
              }
              ${
                lp.required_bridge_english
                  ? `<div style="font-size:0.77rem;color:#fde68a;margin-top:4px;">🌉 Bridge needed: ${escapeHtml(
                      lp.required_bridge_english
                    )} (<code>${escapeHtml(lp.required_bridge_copi || lp.required_bridge_ast)}</code>)</div>`
                  : ""
              }
            </div>`;
        })
        .join("");

      llmHtml = `
        <div class="pf-proj-section">
          <div class="pf-proj-section-head">🧠 LLM Alternate-Perspective Synthesis (SAT-Classified)</div>
          ${r.llm_note ? `<div class="pf-status-banner warn" style="margin-bottom:8px;">⚠️ ${escapeHtml(r.llm_note)}</div>` : ""}
          ${llmCards}
        </div>`;
    }

    return `
      <div class="pf-proj-audit-banner ${auditCls}">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
          <strong>🛡️ Sandbox Premise Consistency (${r.active_premise_count} active premise${
      r.active_premise_count === 1 ? "" : "s"
    })</strong>
          <span class="pf-badge ${auditCls}">${escapeHtml(audit.verdict || "N/A")}</span>
        </div>
        <div style="font-size:0.81rem;margin-top:4px;">${escapeHtml(audit.explanation || "")}</div>
      </div>

      ${llmHtml}

      <div class="pf-proj-section">
        <div class="pf-proj-section-head">🎯 Primary Projected Conclusions (${(r.primary_conclusions || []).length})</div>
        ${primaryHtml}
      </div>

      <div class="pf-proj-section">
        <div class="pf-proj-section-head">🧩 Intermediate Sub-Conclusions (${(r.sub_conclusions || []).length})</div>
        ${subHtml}
      </div>

      <div class="pf-proj-section">
        <div class="pf-proj-section-head">🌉 Hypothetical / Unlockable Conclusions (${(r.hypothetical_conclusions || []).length})</div>
        ${hypHtml}
      </div>

      <div class="pf-proj-section">
        <div class="pf-proj-section-head">🔄 Alternate Logical Views (${(r.alternate_views || []).length})</div>
        ${altHtml}
      </div>

      <div class="pf-proj-section">
        <div class="pf-proj-section-head">🔀 Counterfactual What-If Projections (${(r.counterfactuals || []).length})</div>
        ${cfHtml}
      </div>`;
  }

  render() {
    if (!this.container) return;

    const hasExtraction = Boolean(this.getLastAnalysis && this.getLastAnalysis());

    const propChips = this.propositions.length
      ? this.propositions
          .map(
            (p, idx) => `
          <span class="pf-entity-chip pf-sb-prop-chip">
            <button type="button" class="pf-sb-sym-insert" data-insert-sym="${escapeHtml(
              p.symbol
            )}" title="Insert symbol into premise input">${escapeHtml(p.symbol)}</button>
            <span style="color:var(--text-muted);">${escapeHtml(p.meaning)}</span>
            <button type="button" class="pf-sb-del-chip" data-del-prop="${idx}" title="Remove proposition">✕</button>
          </span>`
          )
          .join("")
      : `<span class="pf-node-meta-dim">No propositions yet — sync from extraction, load sample, or add below.</span>`;

    const premRows = this.premises.length
      ? this.premises
          .map(
            (p) => `
          <div class="pf-sb-prem-row ${p.included ? "" : "excluded"}">
            <div class="pf-sb-prem-top">
              <label class="pf-check-wrap">
                <input type="checkbox" class="pf-prem-check" data-sb-toggle-prem="${escapeHtml(p.id)}" ${
              p.included ? "checked" : ""
            } />
                <span class="pf-node-id-pill">${escapeHtml(p.id)}</span>
              </label>
              <span class="pf-node-copi">${escapeHtml(p.copi)}</span>
              <span class="pf-node-ast">${escapeHtml(p.ast)}</span>
              <div style="margin-left:auto;display:flex;gap:5px;">
                <button type="button" class="btn btn-outline btn-sm" data-sb-flip-prem="${escapeHtml(
                  p.id
                )}" title="Negate / flip this premise for a counterfactual test">~ Flip</button>
                <button type="button" class="btn btn-danger-outline btn-sm" data-sb-del-prem="${escapeHtml(
                  p.id
                )}" title="Remove premise">✕</button>
              </div>
            </div>
            <div class="pf-sb-prem-text">${escapeHtml(p.simplified_text)}</div>
          </div>`
          )
          .join("")
      : `<div class="pf-node-meta-dim" style="padding:10px 0;">No premises in sandbox yet.</div>`;

    this.container.innerHTML = `
      <div class="pf-proj-layout">
        <!-- LEFT: Mutable Propositions & Premises Workbench -->
        <div class="pf-proj-left">
          <div class="pf-arg-section" style="margin-bottom:12px;">
            <div class="pf-arg-header">
              <strong style="color:#fff;">🧱 Sandbox Propositions &amp; Premises</strong>
              <div style="display:flex;gap:6px;flex-wrap:wrap;">
                <button type="button" class="btn btn-emerald btn-sm" id="pf-sb-sync-btn" ${
                  hasExtraction ? "" : "disabled"
                } title="Import curated propositions & premises from your current extraction">
                  📥 Sync from Extraction
                </button>
                <button type="button" class="btn btn-outline btn-sm" id="pf-sb-sample-btn">✨ Load Sample</button>
                <button type="button" class="btn btn-danger-outline btn-sm" id="pf-sb-clear-btn">🗑️ Clear</button>
              </div>
            </div>

            <!-- Propositions / Symbol Palette -->
            <div class="pf-node-subhead" style="margin-bottom:6px;">Propositions / Symbol Legend (${this.propositions.length})</div>
            <div class="pf-legend-chips" style="margin-bottom:10px;">${propChips}</div>

            <div class="pf-sb-add-prop-row">
              <input id="pf-sb-new-sym" class="form-input" style="width:74px;font-family:var(--font-mono);" placeholder="Sym (R)" value="${escapeHtml(
                this.draftSym
              )}" />
              <input id="pf-sb-new-meaning" class="form-input" style="flex:1;" placeholder="Meaning (e.g. Memory footprint shrinks)" value="${escapeHtml(
                this.draftMeaning
              )}" />
              <button type="button" class="btn btn-outline btn-sm" id="pf-sb-add-prop-btn">+ Proposition</button>
            </div>
          </div>

          <!-- Active Premises List & Add Premise Form -->
          <div class="pf-arg-section" style="margin-bottom:0;">
            <div class="pf-arg-header">
              <strong style="color:#fff;">📜 Active Premises (${this.premises.filter((p) => p.included).length}/${this.premises.length})</strong>
              <span class="pf-node-meta-dim">Toggle ☑ or click ~ Flip to test alternate conclusions</span>
            </div>

            <div class="pf-sb-prem-list">${premRows}</div>

            <div class="pf-sb-add-prem-box">
              <div class="pf-sb-conn-bar">
                <span style="font-size:0.72rem;color:var(--text-dim);">Insert connective:</span>
                ${["~", "•", "∨", "⊃", "≡"]
                  .map(
                    (op) =>
                      `<button type="button" class="pf-preset-chip" data-insert-op="${op}">${op}</button>`
                  )
                  .join("")}
              </div>
              <div style="display:flex;gap:8px;">
                <input id="pf-sb-new-prem" class="form-input" style="flex:1;" placeholder="Add premise in English ('If A, then D') or Copi/AST ('A ⊃ D' / '(IMP A D)')" value="${escapeHtml(
                  this.draftPremise
                )}" />
                <button type="button" class="btn btn-primary btn-sm" id="pf-sb-add-prem-btn">+ Add Premise</button>
              </div>
              ${
                this.errorMsg
                  ? `<div class="pf-status-banner error" style="margin-top:8px;">❌ ${escapeHtml(this.errorMsg)}</div>`
                  : ""
              }
            </div>
          </div>
        </div>

        <!-- RIGHT: Alternate-View Projected Conclusions -->
        <div class="pf-proj-right">
          <div class="pf-arg-section" style="margin-bottom:12px;">
            <div class="pf-arg-header">
              <strong style="color:#fff;">🔮 Alternate-View Conclusion Projector</strong>
              <button type="button" class="btn btn-emerald btn-sm" id="pf-sb-project-btn" ${
                this.loading ? "disabled" : ""
              }>
                ${this.loading ? "⏳ Projecting..." : "🔮 Project Possible Conclusions"}
              </button>
            </div>
            <div class="pf-proj-controls">
              <label style="font-size:0.78rem;color:var(--text-muted);display:flex;flex-direction:column;gap:4px;">
                Perspective / Framing:
                <select id="pf-sb-perspective" class="form-select">
                  <option value="deductive" ${this.perspective === "deductive" ? "selected" : ""}>📐 Strict Deductive Closure</option>
                  <option value="strategic" ${this.perspective === "strategic" ? "selected" : ""}>🎯 Strategic / Practical Implications</option>
                  <option value="skeptical" ${this.perspective === "skeptical" ? "selected" : ""}>🕵️ Skeptical / Failure Modes</option>
                  <option value="contrarian" ${this.perspective === "contrarian" ? "selected" : ""}>🔀 Contrarian / Counterfactual View</option>
                </select>
              </label>
              <label style="font-size:0.78rem;color:var(--text-muted);display:flex;flex-direction:column;gap:4px;">
                Optional Custom Angle:
                <input id="pf-sb-custom-angle" class="form-input" placeholder="e.g. Economic risk, safety tradeoffs, policy impact..." value="${escapeHtml(
                  this.customAngle
                )}" />
              </label>
            </div>
            <label class="pf-check-wrap" style="margin-top:8px;font-size:0.8rem;color:var(--text-secondary);">
              <input type="checkbox" id="pf-sb-use-llm" class="pf-prem-check" ${this.useLlm ? "checked" : ""} />
              <span>🧠 Also synthesize alternate perspective conclusions with configured LLM (every LLM claim is SAT-verified!)</span>
            </label>
          </div>

          <div class="pf-proj-results">
            ${this._renderResultsColumn()}
          </div>
        </div>
      </div>`;

    this._bindEvents();
  }

  _bindEvents() {
    this.container.querySelector("#pf-sb-sync-btn")?.addEventListener("click", () => {
      const la = this.getLastAnalysis ? this.getLastAnalysis() : null;
      if (la) this.syncFromAnalysis(la, { autoProject: true });
    });

    this.container.querySelector("#pf-sb-sample-btn")?.addEventListener("click", () => {
      this.propositions = SAMPLE_SCENARIO.propositions.map((x) => ({ ...x }));
      this.premises = SAMPLE_SCENARIO.premises.map((x) => ({ ...x }));
      this.expandedProofIds.clear();
      this._notifyChange();
      this.runProjection({ useLlmOverride: false });
    });

    this.container.querySelector("#pf-sb-clear-btn")?.addEventListener("click", () => this.clear());

    // Add Proposition
    const addProp = () => {
      const symEl = this.container.querySelector("#pf-sb-new-sym");
      const mEl = this.container.querySelector("#pf-sb-new-meaning");
      const sym = (symEl?.value || "").trim().toUpperCase().replace(/[^A-Z0-9_]/g, "");
      const meaning = (mEl?.value || "").trim();
      if (!sym || !meaning) {
        this.errorMsg = "Enter both a short uppercase Symbol (e.g. R) and its Meaning.";
        this.render();
        return;
      }
      const existing = this.propositions.find((p) => p.symbol === sym);
      if (existing) existing.meaning = meaning;
      else this.propositions.push({ symbol: sym, kind: "proposition", meaning });
      this.draftSym = "";
      this.draftMeaning = "";
      this.errorMsg = "";
      this._notifyChange();
      this.render();
    };
    this.container.querySelector("#pf-sb-add-prop-btn")?.addEventListener("click", addProp);
    this.container.querySelector("#pf-sb-new-sym")?.addEventListener("input", (e) => {
      this.draftSym = e.target.value;
    });
    this.container.querySelector("#pf-sb-new-meaning")?.addEventListener("input", (e) => {
      this.draftMeaning = e.target.value;
    });
    this.container.querySelector("#pf-sb-new-meaning")?.addEventListener("keydown", (e) => {
      if (e.key === "Enter") addProp();
    });

    // Delete Proposition
    this.container.querySelectorAll("[data-del-prop]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const idx = parseInt(btn.dataset.delProp, 10);
        if (!Number.isNaN(idx)) {
          this.propositions.splice(idx, 1);
          this._notifyChange();
          this.render();
        }
      });
    });

    // Insert symbol or connective into premise input
    const insertToken = (tok) => {
      const inp = this.container.querySelector("#pf-sb-new-prem");
      if (!inp) return;
      const start = inp.selectionStart ?? inp.value.length;
      const end = inp.selectionEnd ?? inp.value.length;
      const spacer = tok === "~" ? "" : " ";
      const insert = `${spacer}${tok}${spacer}`;
      inp.value = inp.value.slice(0, start) + insert + inp.value.slice(end);
      this.draftPremise = inp.value;
      inp.focus();
    };
    this.container.querySelectorAll("[data-insert-sym]").forEach((btn) => {
      btn.addEventListener("click", () => insertToken(btn.dataset.insertSym));
    });
    this.container.querySelectorAll("[data-insert-op]").forEach((btn) => {
      btn.addEventListener("click", () => insertToken(btn.dataset.insertOp));
    });

    // Add Premise
    const premInput = this.container.querySelector("#pf-sb-new-prem");
    premInput?.addEventListener("input", (e) => {
      this.draftPremise = e.target.value;
    });
    premInput?.addEventListener("keydown", (e) => {
      if (e.key === "Enter") this.addPremiseFromText(premInput.value);
    });
    this.container.querySelector("#pf-sb-add-prem-btn")?.addEventListener("click", () => {
      if (premInput) this.addPremiseFromText(premInput.value);
    });

    // Toggle / Flip / Delete Premise
    this.container.querySelectorAll("[data-sb-toggle-prem]").forEach((cb) => {
      cb.addEventListener("change", () => {
        const p = this.premises.find((x) => x.id === cb.dataset.sbTogglePrem);
        if (p) {
          p.included = cb.checked;
          this._notifyChange();
          this.runProjection({ useLlmOverride: false });
        }
      });
    });
    this.container.querySelectorAll("[data-sb-flip-prem]").forEach((btn) => {
      btn.addEventListener("click", () => this.flipPremise(btn.dataset.sbFlipPrem));
    });
    this.container.querySelectorAll("[data-sb-del-prem]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.premises = this.premises.filter((x) => x.id !== btn.dataset.sbDelPrem);
        this._notifyChange();
        this.runProjection({ useLlmOverride: false });
      });
    });

    // Perspective / Angle / LLM toggle / Project button
    this.container.querySelector("#pf-sb-perspective")?.addEventListener("change", (e) => {
      this.perspective = e.target.value;
      this._notifyChange();
    });
    this.container.querySelector("#pf-sb-custom-angle")?.addEventListener("input", (e) => {
      this.customAngle = e.target.value;
      this._notifyChange();
    });
    this.container.querySelector("#pf-sb-use-llm")?.addEventListener("change", (e) => {
      this.useLlm = e.target.checked;
      this._notifyChange();
    });
    this.container.querySelector("#pf-sb-project-btn")?.addEventListener("click", () => {
      this.runProjection();
    });

    // Result card actions (Toggle Proof, Promote Conclusion/Assumption/Bridge to Premise, Apply Flip)
    this.container.querySelectorAll("[data-toggle-proof]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const id = btn.dataset.toggleProof;
        if (this.expandedProofIds.has(id)) this.expandedProofIds.delete(id);
        else this.expandedProofIds.add(id);
        this.render();
      });
    });
    this.container.querySelectorAll("[data-promote-ast]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.addPremiseDirect({
          ast: btn.dataset.promoteAst,
          copi: btn.dataset.promoteCopi,
          simplified_text: btn.dataset.promoteText,
        });
      });
    });
    this.container.querySelectorAll("[data-apply-flip]").forEach((btn) => {
      btn.addEventListener("click", () => this.flipPremise(btn.dataset.applyFlip));
    });
  }
}
