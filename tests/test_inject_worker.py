from __future__ import annotations

from pathlib import Path

from fd6.gui.inject_worker import InjectionWorker


def test_injection_worker_stores_fast_scan_flag() -> None:
    worker = InjectionWorker(Path("shapes.json"), profile_key="fh6", fast_scan=False)

    assert worker.profile_key == "fh6"
    assert worker.fast_scan is False
