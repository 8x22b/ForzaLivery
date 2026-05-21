from __future__ import annotations

import sys
from pathlib import Path

from fd6.build_fastcore import build_fastcore


ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def pytest_sessionstart(session) -> None:  # pragma: no cover - pytest hook
    build_fastcore(release=True, if_missing=True)
