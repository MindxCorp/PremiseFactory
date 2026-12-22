/**
 * PremiseFactory Modular Renderers (ui/js/renderers.js)
 * Pure HTML rendering functions for entity registries, truth tables, Copi proofs,
 * multi-layer pipeline views, reference catalogs, and Markdown exports.
 */

export function escapeHtml(text) {
  if (text === null || text === undefined) return "";
  const div = document.createElement("div");
  div.textContent = String(text);
  return div.innerHTML;
}

export function renderEntityChipsHtml(registry) {
  if (!registry || !registry.length) {
    return `<span style="font-size: 0.78rem; color: var(--text-dim);">No symbols registered.</span>`;
  }
  return registry
    .map(
      (e) => `
      <span class="pf-entity-chip" title="${escapeHtml(e.kind)}: ${escapeHtml(e.meaning)}">
        <span class="pf-entity-sym">${escapeHtml(e.symbol)}</span>
        <span class="pf-entity-kind">${escapeHtml(e.kind)}</span>
        <span style="color: var(--text-muted);">${escapeHtml(e.meaning)}</span>
      </span>`
    )
    .join("");
}

export function renderSingleTruthTableHtml(title, tt, subtitleHtml = "") {
  if (!tt) {
    return `
      <div class="pf-arg-section">
        <strong>${escapeHtml(title)}</strong>
        <p style="color:var(--text-dim);margin-top:6px;">No conclusion detected for truth-table testing.</p>
      </div>`;
  }

  const badgeClass =
    tt.verdict === "VALID" ? "valid" : tt.verdict === "INVALID" ? "invalid" : "amber";
  const instNotes = (tt.instantiation_notes || []).length
    ? `<div style="font-size:0.78rem;color:var(--accent-cyan);margin-bottom:6px;">🔎 ${escapeHtml(
        tt.instantiation_notes.join(" ")
      )}</div>`
    : "";

  let tableHtml = "";
  if (tt.truncated) {
    tableHtml = `
      <div style="font-size:0.84rem;color:var(--text-muted);padding:10px;background:#0d1424;border-radius:6px;">
        Full table has <strong>2<sup>${tt.variable_count}</sup></strong> rows (display capped at 2<sup>7</sup> = 128 rows).
        Exact validity was verified via SymPy SAT solver.
      </div>`;
  } else if (tt.rows && tt.rows.length > 0) {
    const varHeaders = (tt.variables || []).map((v) => `<th>${escapeHtml(v)}</th>`).join("");
    const premHeaders = (tt.premises_headers || [])
      .map(
        (p, i) =>
          `<th class="col-prem" title="${escapeHtml((tt.premises_ast || [])[i] || "")}">P${
            i + 1
          }: ${escapeHtml(p)}</th>`
      )
      .join("");
    const concHeader = `<th class="col-conc" title="${escapeHtml(
      tt.conclusion_ast || ""
    )}">∴ ${escapeHtml(tt.conclusion_header || "")}</th>`;

    const rowsHtml = tt.rows
      .map((r) => {
        const cls = r.is_counterexample
          ? "row-counterexample"
          : r.is_critical
          ? "row-critical"
          : "";
        const statusCell = r.is_counterexample
          ? `<span style="color:#f87171;font-weight:700;">❌ Counterexample</span>`
          : r.is_critical
          ? `<span style="color:#34d399;font-weight:700;">★ Critical Row (Valid)</span>`
          : `<span style="color:var(--text-dim);">—</span>`;
        const varCells = r.vars
          .map((v) => `<td class="${v ? "tv-true" : "tv-false"}">${v ? "T" : "F"}</td>`)
          .join("");
        const premCells = r.premises
          .map((v) => `<td class="${v ? "tv-true" : "tv-false"}">${v ? "T" : "F"}</td>`)
          .join("");
        const concCell = `<td class="${r.conclusion ? "tv-true" : "tv-false"}">${
          r.conclusion ? "T" : "F"
        }</td>`;
        return `<tr class="${cls}"><td style="color:var(--text-dim);">${r.row}</td>${varCells}${premCells}${concCell}<td>${statusCell}</td></tr>`;
      })
      .join("");

    tableHtml = `
      <div class="pf-table-wrap">
        <table class="pf-truth-table">
          <thead>
            <tr>
              <th>#</th>
              ${varHeaders}
              ${premHeaders}
              ${concHeader}
              <th>Row Status</th>
            </tr>
          </thead>
          <tbody>${rowsHtml}</tbody>
        </table>
      </div>`;
  }

  return `
    <div class="pf-arg-section">
      <div class="pf-arg-header">
        <div>
          <strong style="color:#fff;font-size:0.96rem;">${escapeHtml(title)}</strong>
          ${subtitleHtml}
        </div>
        <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
          <span class="pf-badge">${tt.variable_count || 0} vars • ${
    tt.total_rows > 0 ? tt.total_rows : "2^" + tt.variable_count
  } rows • ${tt.critical_row_count || 0} critical</span>
          <span class="pf-badge ${badgeClass}">${escapeHtml(tt.verdict || "N/A")}</span>
        </div>
      </div>
      ${instNotes}
      <div style="font-size:0.84rem;color:var(--text-secondary);margin-bottom:8px;">${escapeHtml(
        tt.explanation || ""
      )}</div>
      ${tableHtml}
    </div>`;
}

export function renderTruthTablesHtml(args, chainedSummary) {
  if (!args || !args.length) {
    return `<p style="color:var(--text-muted);">No arguments extracted yet.</p>`;
  }

  let html = "";
  if (chainedSummary && chainedSummary.truth_table) {
    const interList = (chainedSummary.intermediate_conclusions || [])
      .map((c) => `<code>${escapeHtml(c.copi)}</code>`)
      .join(" → ");
    html += renderSingleTruthTableHtml(
      "🔗 End-to-End Chained Document Argument (Base Premises → Final Conclusion)",
      chainedSummary.truth_table,
      `<div style="font-size:0.78rem;color:var(--text-muted);margin-top:2px;">Intermediate conclusions: ${
        interList || "none"
      } → Final: <code>${escapeHtml(chainedSummary.final_conclusion?.copi || "")}</code></div>`
    );
  }

  for (const arg of args) {
    const initTag = arg.fragment_initials
      ? `<span class="pf-node-initials-pill" style="margin-left:6px;" title="Paragraph lead initials">§${escapeHtml(
          arg.fragment_initials
        )}</span>`
      : "";
    const secTag =
      arg.section && arg.section !== "Main"
        ? `<span class="pf-badge" style="margin-left:6px;">📍 ${escapeHtml(arg.section)}</span>`
        : "";
    const chainTag = (arg.chained_from_arguments || []).length
      ? `<span class="pf-badge amber" style="margin-left:6px;">Chains from Arg ${arg.chained_from_arguments.join(
          ", "
        )}</span>`
      : "";
    const finalTag = arg.is_final_conclusion
      ? `<span class="pf-badge valid" style="margin-left:6px;">FINAL CONCLUSION</span>`
      : "";
    const fragHtml = arg.fragment_preview
      ? `<div class="pf-arg-fragment">¶ "${escapeHtml(arg.fragment_preview)}"</div>`
      : "";
    html += renderSingleTruthTableHtml(
      arg.concept_label || arg.title,
      arg.truth_table,
      `${initTag}${secTag}${chainTag}${finalTag}${fragHtml}`
    );
  }
  return html;
}

export function renderSingleProofHtml(title, proof, subtitleHtml = "") {
  if (!proof) return "";
  const methodTag =
    proof.method && proof.method !== "direct" && proof.method !== "none"
      ? ` <span class="pf-badge" style="margin-left:4px;">${escapeHtml(proof.method)}</span>`
      : "";
  const badge = proof.proved
    ? `<span class="pf-badge valid">✅ PROVED</span>${methodTag}`
    : `<span class="pf-badge amber">⚠️ NO DIRECT PROOF</span>`;

  const rows = (proof.steps || [])
    .map((s) => {
      const indentLevel = Number(s.indent || 0);
      const indentPrefix =
        indentLevel > 0
          ? `<span class="pf-subproof-bar" style="margin-left:${(indentLevel - 1) * 14}px;">│</span> `
          : "";
      const rowCls = indentLevel > 0 ? "pf-proof-subrow" : "";
      return `
      <tr class="${rowCls}">
        <td style="color:var(--text-dim);width:48px;">${s.line}.</td>
        <td style="color:#fff;font-weight:600;">${indentPrefix}${escapeHtml(s.copi)}</td>
        <td style="color:#93c5fd;">${escapeHtml(s.ast)}</td>
        <td style="color:var(--accent-cyan);">${escapeHtml(s.justification || s.rule)}</td>
      </tr>`;
    })
    .join("");

  return `
    <div class="pf-arg-section">
      <div class="pf-arg-header">
        <div>
          <strong style="color:#fff;">${escapeHtml(title)} — Formal Copi Proof</strong>
          ${subtitleHtml}
        </div>
        <div>${badge}</div>
      </div>
      <div style="font-size:0.82rem;color:var(--text-muted);margin-bottom:6px;">${escapeHtml(
        proof.message || ""
      )}</div>
      <div class="pf-table-wrap">
        <table class="pf-proof-table">
          <thead>
            <tr>
              <th>Line</th>
              <th>Copi Symbolic Form</th>
              <th>AST Node Format</th>
              <th>Rule / Justification</th>
            </tr>
          </thead>
          <tbody>${rows}</tbody>
        </table>
      </div>
    </div>`;
}

export function renderProofsHtml(args, chainedSummary) {
  let html = "";
  if (chainedSummary && chainedSummary.proof) {
    html += renderSingleProofHtml("🔗 End-to-End Chained Document Argument", chainedSummary.proof);
  }
  for (const arg of args || []) {
    if (arg.proof) {
      const initTag = arg.fragment_initials
        ? `<span class="pf-node-initials-pill" style="margin-left:6px;">§${escapeHtml(
            arg.fragment_initials
          )}</span>`
        : "";
      const secTag =
        arg.section && arg.section !== "Main"
          ? `<span class="pf-badge" style="margin-left:6px;">📍 ${escapeHtml(arg.section)}</span>`
          : "";
      const fragHtml = arg.fragment_preview
        ? `<div class="pf-arg-fragment">¶ "${escapeHtml(arg.fragment_preview)}"</div>`
        : "";
      html += renderSingleProofHtml(
        arg.concept_label || arg.title,
        arg.proof,
        `${initTag}${secTag}${fragHtml}`
      );
    }
  }
  return html || `<p style="color:var(--text-muted);">No formal proof generated yet.</p>`;
}

export function renderLayersInspectorHtml(data) {
  const blocks = data.document?.blocks || [];
  const stmts = data.layers?.layer2_statements || [];
  const args = data.arguments || [];

  const blocksHtml = blocks
    .map(
      (b) => `
      <div class="pf-layer-item">
        <div class="pf-layer-meta">
          <span>Block #${b.index} • Section: ${escapeHtml(b.section)} • Kind: ${escapeHtml(b.kind)}</span>
          <span>${b.page ? "Page " + b.page : ""}</span>
        </div>
        <div style="color:var(--text-primary);white-space:pre-wrap;">${escapeHtml(b.text)}</div>
      </div>`
    )
    .join("");

  const stmtsHtml = stmts
    .map(
      (s) => `
      <div class="pf-layer-item ${s.role === "conclusion" ? "conclusion" : ""}">
        <div class="pf-layer-meta">
          <span>Statement #${s.id} • Role: <strong>${escapeHtml((s.role || "").toUpperCase())}</strong></span>
          <span>Stripped: ${escapeHtml((s.stripped_markers || []).join(", ") || "none")}</span>
        </div>
        <div style="font-size:0.8rem;color:var(--text-dim);margin-bottom:4px;">Raw: "${escapeHtml(s.raw_text)}"</div>
        <div style="color:#fff;font-weight:600;">Simplified: ${escapeHtml(s.simplified_text)}</div>
        <div style="font-family:var(--font-mono);font-size:0.8rem;color:#93c5fd;margin-top:4px;">
          Copi: ${escapeHtml(s.copi)} &nbsp;|&nbsp; AST: ${escapeHtml(s.ast)}
        </div>
      </div>`
    )
    .join("");

  const chainHtml = args
    .map(
      (a) => `
      <div class="pf-layer-item ${a.is_final_conclusion ? "conclusion" : ""}">
        <div class="pf-layer-meta">
          <span>
            <strong>${escapeHtml(a.concept_label || a.title)}</strong>
            ${a.fragment_initials ? `<span class="pf-node-initials-pill" style="margin-left:5px;">§${escapeHtml(a.fragment_initials)}</span>` : ""}
          </span>
          <span>${
            a.chained_from_arguments?.length
              ? "Depends on Arg " + a.chained_from_arguments.join(", ")
              : "Independent Base Argument"
          }</span>
        </div>
        ${a.fragment_preview ? `<div class="pf-arg-fragment" style="margin-bottom:4px;">¶ "${escapeHtml(a.fragment_preview)}"</div>` : ""}
        <div style="font-family:var(--font-mono);font-size:0.8rem;color:var(--text-primary);">
          Premises: ${a.premises.map((p) => escapeHtml(p.copi)).join(" , ") || "—"}
          &nbsp; ∴ &nbsp;
          <strong style="color:#c084fc;">${a.conclusion ? escapeHtml(a.conclusion.copi) : "—"}</strong>
        </div>
      </div>`
    )
    .join("");

  return `
    <div class="pf-layers-grid">
      <div>
        <h3 style="font-size:0.88rem;color:var(--accent-cyan);margin-bottom:8px;">Layer 1: Context-Preserving Document Blocks (${blocks.length})</h3>
        ${blocksHtml || "<p style='color:var(--text-dim);'>None</p>"}
        <h3 style="font-size:0.88rem;color:var(--accent-purple);margin:14px 0 8px;">Layer 3: Argument Graph &amp; Chained Conclusions (${args.length})</h3>
        ${chainHtml || "<p style='color:var(--text-dim);'>None</p>"}
      </div>
      <div>
        <h3 style="font-size:0.88rem;color:var(--accent-emerald);margin-bottom:8px;">Layer 2: Statement Simplification &amp; Entity Symbol Binding (${stmts.length})</h3>
        ${stmtsHtml || "<p style='color:var(--text-dim);'>None</p>"}
      </div>
    </div>`;
}

export function renderReferenceCatalogHtml(data) {
  const symRows = (data.symbols || [])
    .map(
      (s) => `
      <tr>
        <td style="font-family:var(--font-mono);font-weight:700;color:var(--accent-cyan);font-size:0.95rem;">${escapeHtml(s.copi)}</td>
        <td>${escapeHtml(s.meaning)}</td>
        <td><span class="pf-code-inline">${escapeHtml(s.ascii)}</span></td>
        <td><span class="pf-code-inline">${escapeHtml(s.ast)}</span></td>
      </tr>`
    )
    .join("");

  const infRows = (data.rules_of_inference || [])
    .map(
      (r) => `
      <tr>
        <td style="font-weight:700;color:#fff;">${r.num}. ${escapeHtml(r.name)} (${escapeHtml(r.code)})</td>
        <td style="font-family:var(--font-mono);color:var(--accent-cyan);">${escapeHtml(r.copi)}</td>
        <td><span class="pf-code-inline">${escapeHtml(r.match)}</span></td>
        <td><span class="pf-code-inline">${escapeHtml(r.emit)}</span></td>
      </tr>`
    )
    .join("");

  const repRows = (data.rules_of_replacement || [])
    .map(
      (r) => `
      <tr>
        <td style="font-weight:700;color:#fff;">${r.num}. ${escapeHtml(r.name)} (${escapeHtml(r.code)})</td>
        <td style="font-family:var(--font-mono);color:var(--accent-cyan);">${escapeHtml(r.copi)}</td>
        <td><span class="pf-code-inline">${escapeHtml(r.ast)}</span></td>
      </tr>`
    )
    .join("");

  return `
    <div class="pf-arg-section">
      <div class="pf-arg-header">
        <strong style="color:#fff;">Copi Symbol Table &amp; AST Node Format</strong>
      </div>
      <div class="pf-table-wrap">
        <table class="pf-rule-table">
          <thead><tr><th>Copi Symbol</th><th>Logical Meaning</th><th>Normalized ASCII Token</th><th>AST Node Format</th></tr></thead>
          <tbody>${symRows}</tbody>
        </table>
      </div>
    </div>

    <div class="pf-arg-section">
      <div class="pf-arg-header">
        <strong style="color:#fff;">Part A: Rules of Inference (Forward-Chaining Top-Level State Transitions)</strong>
      </div>
      <div class="pf-table-wrap">
        <table class="pf-rule-table">
          <thead><tr><th>Rule</th><th>Copi Form</th><th>AST Match</th><th>Emit</th></tr></thead>
          <tbody>${infRows}</tbody>
        </table>
      </div>
    </div>

    <div class="pf-arg-section" style="margin-bottom:0;">
      <div class="pf-arg-header">
        <strong style="color:#fff;">Part B: Rules of Replacement (Bidirectional Context-Free AST Sub-Tree Rewrites)</strong>
      </div>
      <div class="pf-table-wrap">
        <table class="pf-rule-table">
          <thead><tr><th>Rule</th><th>Copi Equivalence</th><th>AST Bidirectional Rewrite (LHS &lt;-&gt; RHS)</th></tr></thead>
          <tbody>${repRows}</tbody>
        </table>
      </div>
    </div>`;
}

export function buildMarkdownReport(analysis, editedPremises, editedSymbolic) {
  const title = analysis?.document?.title || "PremiseFactory Analysis Report";
  const lines = [
    `# ${title}`,
    "",
    `- **Engine**: \`${analysis?.engine || "deterministic_copi_extractor"}\``,
    `- **Source**: \`${analysis?.document?.source_name || "Direct Input"}\` (${analysis?.document?.extractor_used || "text"})`,
    `- **Arguments Extracted**: ${(analysis?.arguments || []).length}`,
    "",
    "## Simplified Logical Premises",
    "",
    "```text",
    (editedPremises || analysis?.premises_text || "").trim(),
    "```",
    "",
    "## Algebraic Symbols (Copi & AST)",
    "",
    "```text",
    (editedSymbolic || analysis?.symbolic_output?.combined || "").trim(),
    "```",
    "",
  ];

  if (analysis?.hierarchy?.nodes?.length) {
    const h = analysis.hierarchy;
    lines.push("## Hierarchical Chain of Thought (Concept-Block Logic Nodes)", "");
    if (h.executive_chain) {
      lines.push(`> ${h.executive_chain}`, "");
    }
    if (h.global_audit?.explanation) {
      lines.push(`- **Global SAT Audit**: **${h.global_audit.verdict}** — ${h.global_audit.explanation}`);
    }
    if (h.chunking?.chunk_count) {
      lines.push(
        `- **Chunking Strategy**: \`${h.chunking.strategy}\` (${h.chunking.chunk_count} chunk(s), ${h.chunking.map_llm_calls || 0} map / ${h.chunking.reduce_llm_calls || 0} reduce LLM calls)`
      );
    }
    lines.push("");
    for (const n of h.nodes) {
      const sup = (n.support_ids || []).length ? ` ← from \`${n.support_ids.join(", ")}\`` : "";
      const verdict = n.local_verification?.verdict || "";
      lines.push(
        `- **${n.node_id}** \`[${n.role}]\` (${n.section || "Main"})${sup}: ${n.summary_claim} — \`${n.copi}\` (${verdict})`
      );
    }
    lines.push("");
  }

  lines.push("## Validity & Formal Copi Proofs", "");

  for (const arg of analysis?.arguments || []) {
    const verdict = arg.truth_table?.verdict || "N/A";
    lines.push(`### ${arg.title} — Verdict: **${verdict}**`);
    if (arg.truth_table?.explanation) {
      lines.push("", arg.truth_table.explanation);
    }
    if (arg.proof?.steps?.length) {
      lines.push("", "| Line | Copi | AST | Justification |", "|---:|---|---|---|");
      for (const s of arg.proof.steps) {
        lines.push(`| ${s.line} | \`${s.copi}\` | \`${s.ast}\` | ${s.justification || s.rule} |`);
      }
    }
    lines.push("");
  }

  return lines.join("\n");
}
