"""
CLI entry point to launch the standalone PremiseFactory local server.
"""

from __future__ import annotations

import argparse
import threading
import time
import webbrowser

import uvicorn

from premise_factory.config import APP_NAME, APP_VERSION, DEFAULT_HOST, DEFAULT_PORT


def _open_browser_later(url: str, delay_seconds: float = 1.2) -> None:
    def _worker():
        time.sleep(delay_seconds)
        try:
            webbrowser.open(url)
        except Exception:
            pass

    threading.Thread(target=_worker, daemon=True).start()


def main() -> None:
    parser = argparse.ArgumentParser(description=f"Run {APP_NAME} v{APP_VERSION} local web workbench.")
    parser.add_argument("--host", default=DEFAULT_HOST, help=f"Bind host (default: {DEFAULT_HOST})")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"Bind port (default: {DEFAULT_PORT})")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload for development")
    parser.add_argument("--no-browser", action="store_true", help="Do not automatically open the browser")
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}"
    print("=" * 60)
    print(f"  {APP_NAME} v{APP_VERSION} — Copi Symbolic Logic Workbench")
    print(f"  Local UI : {url}")
    print(f"  API Docs : {url}/docs")
    print("=" * 60)

    if not args.no_browser:
        _open_browser_later(url)

    uvicorn.run(
        "premise_factory.server:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )


if __name__ == "__main__":
    main()
