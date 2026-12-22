"""
Lightweight file-backed workspace state store for PremiseFactory.

Persists UI state in `data/workspace_state.json` using atomic writes so user
inputs, edits, and analysis results survive page reloads and restarts.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Dict, Optional

from premise_factory.config import DATA_DIR

_LOCK = threading.Lock()
STATE_FILE = DATA_DIR / "workspace_state.json"


def _read_store(path: Path = STATE_FILE) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _write_store(data: Dict[str, Any], path: Path = STATE_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(path)


def get_workspace_state(namespace: str = "workbench") -> Optional[Dict[str, Any]]:
    with _LOCK:
        store = _read_store()
        val = store.get(namespace)
        return val if isinstance(val, dict) else None


def save_workspace_state(payload: Dict[str, Any], namespace: str = "workbench") -> None:
    with _LOCK:
        store = _read_store()
        store[namespace] = payload
        _write_store(store)


def delete_workspace_state(namespace: str = "workbench") -> None:
    with _LOCK:
        store = _read_store()
        store.pop(namespace, None)
        _write_store(store)
