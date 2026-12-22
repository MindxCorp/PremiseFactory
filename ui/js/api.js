/**
 * PremiseFactory Frontend API Client (ui/js/api.js)
 * Centralized HTTP client for all standalone PremiseFactory REST endpoints.
 */

async function requestJson(url, options = {}) {
  const resp = await fetch(url, options);
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok || data.status === "error") {
    const err = new Error(data.error || `Request failed with HTTP ${resp.status}`);
    err.status = resp.status;
    err.payload = data;
    throw err;
  }
  return data;
}

async function streamSseJson(url, options = {}, { onEvent = null } = {}) {
  const resp = await fetch(url, options);
  const ctype = (resp.headers.get("content-type") || "").toLowerCase();
  if (!resp.ok || !ctype.includes("text/event-stream") || !resp.body) {
    const data = await resp.json().catch(() => ({}));
    const err = new Error(data.error || `Request failed with HTTP ${resp.status}`);
    err.status = resp.status;
    err.payload = data;
    throw err;
  }

  const reader = resp.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let finalResult = null;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    let sepIdx;
    while ((sepIdx = buffer.indexOf("\n\n")) !== -1) {
      const rawBlock = buffer.slice(0, sepIdx);
      buffer = buffer.slice(sepIdx + 2);
      const dataLines = rawBlock
        .split("\n")
        .filter((ln) => ln.startsWith("data:"))
        .map((ln) => ln.slice(5).trim());
      if (!dataLines.length) continue;

      let evt;
      try {
        evt = JSON.parse(dataLines.join("\n"));
      } catch (_) {
        continue;
      }

      if (evt.type === "error") {
        const err = new Error(evt.error || "Extraction failed.");
        err.payload = evt;
        throw err;
      }
      if (evt.type === "result") {
        finalResult = evt.data;
      } else if (typeof onEvent === "function") {
        onEvent(evt);
      }
    }
  }

  if (!finalResult) {
    throw new Error("Stream ended before analysis result was received.");
  }
  return finalResult;
}

export const api = {
  getHealth() {
    return requestJson("/api/health", { cache: "no-store" });
  },

  getRulesCatalog() {
    return requestJson("/api/rules", { cache: "no-store" });
  },

  analyzeTextOrUrl({
    text = "",
    url = "",
    extractionMode = "deterministic",
    includeTruthTable = true,
    includeProof = true,
    maxChunkChars = 5500,
  }) {
    return requestJson("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text,
        url,
        extraction_mode: extractionMode,
        include_truth_table: includeTruthTable,
        include_proof: includeProof,
        max_chunk_chars: maxChunkChars,
      }),
    });
  },

  analyzeTextOrUrlStream(
    {
      text = "",
      url = "",
      extractionMode = "auto",
      includeTruthTable = true,
      includeProof = true,
      maxChunkChars = 5500,
    },
    { onEvent = null, signal = undefined } = {}
  ) {
    return streamSseJson(
      "/api/analyze/stream",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text,
          url,
          extraction_mode: extractionMode,
          include_truth_table: includeTruthTable,
          include_proof: includeProof,
          max_chunk_chars: maxChunkChars,
        }),
        signal,
      },
      { onEvent }
    );
  },

  analyzeFile(
    file,
    { extractionMode = "deterministic", includeTruthTable = true, includeProof = true, maxChunkChars = 5500 } = {}
  ) {
    const formData = new FormData();
    formData.append("file", file);
    formData.append("extraction_mode", extractionMode);
    formData.append("include_truth_table", String(includeTruthTable));
    formData.append("include_proof", String(includeProof));
    formData.append("max_chunk_chars", String(maxChunkChars));

    return requestJson("/api/analyze-file", {
      method: "POST",
      body: formData,
    });
  },

  analyzeFileStream(
    file,
    { extractionMode = "auto", includeTruthTable = true, includeProof = true, maxChunkChars = 5500 } = {},
    { onEvent = null, signal = undefined } = {}
  ) {
    const formData = new FormData();
    formData.append("file", file);
    formData.append("extraction_mode", extractionMode);
    formData.append("include_truth_table", String(includeTruthTable));
    formData.append("include_proof", String(includeProof));
    formData.append("max_chunk_chars", String(maxChunkChars));

    return streamSseJson(
      "/api/analyze-file/stream",
      {
        method: "POST",
        body: formData,
        signal,
      },
      { onEvent }
    );
  },

  evaluateSymbolic({ premises, conclusion }) {
    return requestJson("/api/evaluate-symbolic", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ premises, conclusion }),
    });
  },

  reformulate({ analysis, excludedNodeIds = [], excludedPremiseIds = [], includeTruthTable = true, includeProof = true }) {
    return requestJson("/api/reformulate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        analysis,
        excluded_node_ids: excludedNodeIds,
        excluded_premise_ids: excludedPremiseIds,
        include_truth_table: includeTruthTable,
        include_proof: includeProof,
      }),
    });
  },

  parseSandboxPremise({ text, propositions = [] }) {
    return requestJson("/api/parse-premise", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, propositions }),
    });
  },

  projectConclusions({ propositions = [], premises = [], perspective = "deductive", customAngle = "", useLlm = false }) {
    return requestJson("/api/project-conclusions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        propositions,
        premises,
        perspective,
        custom_angle: customAngle,
        use_llm: useLlm,
      }),
    });
  },

  applyRule(payload) {
    return requestJson("/api/apply-rule", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  },

  async getState(namespace = "workbench") {
    const resp = await fetch(`/api/state?namespace=${encodeURIComponent(namespace)}`, { cache: "no-store" });
    if (!resp.ok) return null;
    const data = await resp.json().catch(() => null);
    return data ? data.state : null;
  },

  saveState(snapshot, namespace = "workbench") {
    return fetch(`/api/state?namespace=${encodeURIComponent(namespace)}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(snapshot),
      keepalive: true,
    }).catch(() => {});
  },

  clearState(namespace = "workbench") {
    return fetch(`/api/state?namespace=${encodeURIComponent(namespace)}`, {
      method: "DELETE",
      keepalive: true,
    }).catch(() => {});
  },

  getLlmConfig() {
    return requestJson("/api/llm/config", { cache: "no-store" });
  },

  saveLlmConfig(payload) {
    return requestJson("/api/llm/config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  },

  listOllamaModels(baseUrl) {
    const query = baseUrl ? `?base_url=${encodeURIComponent(baseUrl)}` : "";
    return requestJson(`/api/llm/ollama/models${query}`, { cache: "no-store" });
  },
};
