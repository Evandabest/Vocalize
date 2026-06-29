"""Runtime paths and directories for the vocalize service.

The inference code in ``rvc/`` resolves its model files relative to the current
working directory (``rvc/models/...``, ``rvc/configs/...``), so the service
``chdir``s to ``PROJECT_ROOT`` at startup (see ``vocalize.main``). These paths
are derived from ``__file__`` so they stay correct regardless of cwd.
"""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Directory holding user voice models, referenced by name: ``<name>.pth`` and an
# optional sibling ``<name>.index``. Override with the VOICES_DIR env var.
VOICES_DIR = Path(os.getenv("VOICES_DIR", PROJECT_ROOT / "voices"))

# Scratch space for per-request intermediate audio. Override with TMP_DIR.
TMP_DIR = Path(os.getenv("TMP_DIR", PROJECT_ROOT / "tmp"))
TMP_DIR.mkdir(parents=True, exist_ok=True)
