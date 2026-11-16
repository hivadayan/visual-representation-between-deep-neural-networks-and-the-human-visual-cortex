"""Validation checks and the machine-readable report.

Every check is recorded with one of three states: ``pass``, ``fail`` or
``skip``. A skipped check means the evidence was not gathered - for example a
network-dependent cross-check that was not run - and must never be reported as
a pass.
"""

from __future__ import annotations

import json
import platform
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Check:
    name: str
    status: str  # "pass" | "fail" | "skip"
    detail: str = ""


@dataclass
class Report:
    checks: list[Check] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    def add(self, name: str, status: str, detail: str = "") -> Check:
        check = Check(name=name, status=status, detail=detail)
        self.checks.append(check)
        return check


def run_check(report: Report, name: str, fn, *, skip: str | None = None) -> Check:
    """Run ``fn`` and record pass/fail (or skip with a reason)."""
    if skip:
        return report.add(name, "skip", skip)
    try:
        detail = fn()
        return report.add(name, "pass", str(detail) if detail is not None else "")
    except Exception as exc:  # a failed check must not abort the run
        return report.add(name, "fail", f"{type(exc).__name__}: {exc}")


def summary(report: Report) -> dict:
    counts = {"pass": 0, "fail": 0, "skip": 0}
    for check in report.checks:
        counts[check.status] = counts.get(check.status, 0) + 1
    return counts


def build_report(
    report: Report,
    *,
    config: dict,
    outputs: dict,
    extra: dict | None = None,
) -> dict:
    counts = summary(report)
    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "software": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
        "config": config,
        "summary": counts,
        "scientifically_validated": counts["fail"] == 0 and counts["skip"] == 0,
        "checks": [asdict(c) for c in report.checks],
        "outputs": outputs,
    }
    if extra:
        payload["details"] = extra
    return payload


def write_report(path: Path, payload: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path
