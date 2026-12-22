/**
 * PremiseFactory Workspace State Store (ui/js/state.js)
 * Handles debounced synchronization between browser localStorage and server-side state.
 */

import { api } from "./api.js";

const STORAGE_KEY = "premise_factory_standalone_v1";

export class WorkspaceStateManager {
  constructor(namespace = "workbench") {
    this.namespace = namespace;
    this.syncTimer = null;
  }

  _slimSnapshot(snapshot) {
    if (!snapshot || !snapshot.lastAnalysis) return snapshot;
    const la = snapshot.lastAnalysis;
    return {
      ...snapshot,
      lastAnalysis: {
        ...la,
        document: la.document
          ? {
              ...la.document,
              full_text: "",
              blocks: (la.document.blocks || []).slice(0, 20),
            }
          : null,
      },
    };
  }

  save(snapshot, immediateServerSync = false) {
    let persisted = snapshot;
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(snapshot));
    } catch (_) {
      try {
        persisted = this._slimSnapshot(snapshot);
        localStorage.setItem(STORAGE_KEY, JSON.stringify(persisted));
      } catch (_) {
        // Storage unavailable
      }
    }

    if (immediateServerSync) {
      if (this.syncTimer) {
        clearTimeout(this.syncTimer);
        this.syncTimer = null;
      }
      api.saveState(persisted, this.namespace);
    } else {
      if (this.syncTimer) clearTimeout(this.syncTimer);
      this.syncTimer = setTimeout(() => {
        api.saveState(persisted, this.namespace);
        this.syncTimer = null;
      }, 280);
    }
  }

  async hydrate() {
    let localSaved = null;
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (raw) localSaved = JSON.parse(raw);
    } catch (_) {}

    let serverSaved = null;
    try {
      serverSaved = await api.getState(this.namespace);
    } catch (_) {}

    if (serverSaved && typeof serverSaved === "object") {
      const localTs = (localSaved && localSaved.savedAt) || 0;
      const serverTs = serverSaved.savedAt || 0;
      const localEmpty =
        !localSaved ||
        (!localSaved.lastAnalysis && !localSaved.textInput && !localSaved.outputPremises);
      if (localEmpty || serverTs > localTs) {
        try {
          localStorage.setItem(STORAGE_KEY, JSON.stringify(serverSaved));
        } catch (_) {}
        return serverSaved;
      }
    }

    return localSaved;
  }

  clear() {
    if (this.syncTimer) {
      clearTimeout(this.syncTimer);
      this.syncTimer = null;
    }
    try {
      localStorage.removeItem(STORAGE_KEY);
    } catch (_) {}
    api.clearState(this.namespace);
  }
}
