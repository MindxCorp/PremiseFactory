"""
Standalone configuration and path management for PremiseFactory.

Loads optional environment variables from `.env` in the project root.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PACKAGE_DIR = Path(__file__).resolve().parent
UI_DIR = PROJECT_ROOT / "ui"
DATA_DIR = PROJECT_ROOT / "data"
ENV_FILE = PROJECT_ROOT / ".env"

if ENV_FILE.exists():
    try:
        load_dotenv(ENV_FILE)
    except Exception:
        pass

APP_NAME = "PremiseFactory"
APP_VERSION = "0.2.0"
APP_DESCRIPTION = (
    "Standalone Multi-Layer Context Extraction, Logical Premise Simplification, "
    "and Copi Symbolic Logic Workbench."
)

DEFAULT_HOST = os.getenv("PREMISE_FACTORY_HOST", os.getenv("HOST", "127.0.0.1"))
DEFAULT_PORT = int(os.getenv("PREMISE_FACTORY_PORT", os.getenv("PORT", "8090")))
MAX_UPLOAD_BYTES = int(os.getenv("PREMISE_FACTORY_MAX_UPLOAD_MB", "12")) * 1024 * 1024
