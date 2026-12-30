#!/usr/bin/env python3
"""Report NSD beta-extraction progress from local caches.

The pipeline caches a resumable compressed prefix per session and a small
``.npz`` once a session has been decoded. Both live under
``data/raw/cache/subjNN/``, so progress can be measured without touching the
network or the running process.

A small state file per subject keeps the previous timestamp and byte count so
each report can show the interval delta and an ETA. The script never starts,
stops or modifies an extraction.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from datetime import datetime
from pathlib import Path


SESSION_RE = re.compile(r"session(\d+)")
TARGET_RE = re.compile(
    r"session (\d+): need volumes up to (\d+), prefix target (\d+) MB")
TOTAL_SESSIONS_RE = re.compile(r"extracting \d+ trials from (\d+) session")


def human_bytes(count: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(count) < 1000 or unit == "TB":
            return f"{count:.1f} {unit}"
        count /= 1000
    return f"{count:.1f} TB"


def read_log(path: Path) -> str:
    if not path.exists():
        return ""
    raw = path.read_bytes()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16", errors="replace")   # PowerShell redirection
    if b"\x00" in raw[:200]:
        return raw.decode("utf-16-le", errors="replace")
    return raw.decode("utf-8", errors="replace")


def report(root: Path, subject: int, state_path: Path | None) -> list[str] | None:
    tag = f"subj{subject:02d}"
    cache = root / "raw" / "cache" / tag
    processed = root / "processed" / f"{tag}_special100_v1"
    if not cache.is_dir():
        return None

    files = [p for p in cache.iterdir() if p.is_file()]
    total_bytes = sum(p.stat().st_size for p in files)

    def session_of(path: Path) -> int | None:
        match = SESSION_RE.search(path.name)
        return int(match.group(1)) if match else None

    npz_sessions = {session_of(p) for p in cache.glob("*.npz")}
    npz_sessions.discard(None)
    parts: dict[int, Path] = {}
    for path in cache.glob("*.nii.gz.part"):
        number = session_of(path)
        if number is not None:
            parts[number] = path
    unfinished = sorted(s for s in parts if s not in npz_sessions)
    current_session = unfinished[0] if unfinished else None

    text = read_log(root / f"{tag}_extract.log")
    total_match = TOTAL_SESSIONS_RE.search(text)
    total_sessions = int(total_match.group(1)) if total_match else None
    targets = {int(session): int(mb) for session, _, mb in TARGET_RE.findall(text)}

    completed = sorted(npz_sessions)
    completed_parts = [parts[s] for s in completed if s in parts]
    mean_session_bytes = (
        sum(p.stat().st_size for p in completed_parts) / len(completed_parts)
        if completed_parts else None
    )

    current_bytes = (parts[current_session].stat().st_size
                     if current_session is not None else 0)
    current_target = targets.get(current_session)
    part_age = (time.time() - parts[current_session].stat().st_mtime
                if current_session is not None else None)
    running = part_age is not None and part_age < 900

    published = False
    report_path = processed / "validation_report.json"
    if report_path.exists():
        try:
            published = bool(json.loads(report_path.read_text()).get("published"))
        except (OSError, ValueError):
            published = False

    if state_path is None:
        state_path = root / f"{tag}_progress_state.json"
    previous = None
    if state_path.exists():
        try:
            previous = json.loads(state_path.read_text())
        except (OSError, ValueError):
            previous = None
    now = time.time()
    delta_bytes = None
    rate = None
    if previous and previous.get("bytes") is not None:
        delta_bytes = total_bytes - float(previous["bytes"])
        elapsed = now - float(previous.get("timestamp", now))
        rate = delta_bytes / elapsed if elapsed > 0 else None
    state_path.write_text(json.dumps({
        "timestamp": now, "bytes": total_bytes,
        "completed_sessions": len(completed),
    }), encoding="utf-8")

    remaining = None
    if mean_session_bytes and total_sessions:
        future = max(0, total_sessions - len(completed)
                     - (1 if current_session is not None else 0))
        current_remaining = (max(0.0, current_target * 1_000_000 - current_bytes)
                             if current_target else 0.0)
        remaining = current_remaining + future * mean_session_bytes

    lines = [
        f"### {tag} extraction - {datetime.now().astimezone():%Y-%m-%d %H:%M %Z}",
        "",
        f"- Downloaded: **{human_bytes(total_bytes)}** "
        f"({len(parts)} session part(s), {len(completed)}"
        f"{'/' + str(total_sessions) if total_sessions else ''} sessions decoded)",
    ]
    if current_session is not None:
        if current_target:
            pct = 100 * current_bytes / (current_target * 1_000_000)
            lines.append(
                f"- Current: session {current_session:02d}, "
                f"{human_bytes(current_bytes)}/{current_target} MB ({pct:.0f}%)")
        else:
            lines.append(
                f"- Current: session {current_session:02d}, "
                f"{human_bytes(current_bytes)} (target not logged yet)")
    if delta_bytes is not None:
        sign = "+" if delta_bytes >= 0 else ""
        rate_text = f" ({human_bytes(rate)}/s)" if rate else ""
        lines.append(
            f"- Since previous report: **{sign}{human_bytes(delta_bytes)}**{rate_text}")
    else:
        lines.append("- Since previous report: first baseline recorded")
    if remaining is not None and rate and rate > 0:
        hours = remaining / rate / 3600
        lines.append(
            f"- Rough remaining: {human_bytes(remaining)} "
            f"~ {hours:.1f} h at the current rate")
    if published:
        lines.append("- Status: **finished and published**")
    elif "Traceback" in text.split("Traceback")[-1][-2000:]:
        tail = [line for line in text.splitlines() if line.strip()]
        lines.append(f"- Status: **failed** - last line: `{tail[-1][:160]}`")
    elif not running:
        lines.append("- Status: no recent write detected (process may be waiting or stopped)")
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subject", type=int, default=None,
                        help="single participant (default 2 when --subjects is absent)")
    parser.add_argument("--subjects", type=int, nargs="+", default=None,
                        help="several participants, e.g. --subjects 3 4 5")
    parser.add_argument("--data-root", default=os.environ.get("NSD_DATA_ROOT"),
                        help="data directory (default: $NSD_DATA_ROOT)")
    parser.add_argument("--state-dir", default=None,
                        help="state directory (default: <data-root>)")
    args = parser.parse_args()
    if not args.data_root:
        parser.error("set NSD_DATA_ROOT or pass --data-root")

    subjects = args.subjects or ([args.subject] if args.subject else [2])
    root = Path(args.data_root)
    state_dir = Path(args.state_dir) if args.state_dir else root
    state_dir.mkdir(parents=True, exist_ok=True)
    blocks = []
    for subject in subjects:
        lines = report(root, subject, state_dir / f"subj{subject:02d}_progress_state.json")
        if lines:
            blocks.append("\n".join(lines))
    if not blocks:
        print("No extraction caches found for: " + ", ".join(
            f"subj{s:02d}" for s in subjects))
    else:
        print("\n\n".join(blocks))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
