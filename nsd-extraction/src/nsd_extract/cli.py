"""Command line interface.

Examples
--------
    python -m nsd_extract.cli fetch
    python -m nsd_extract.cli extract --only-session 9
    python -m nsd_extract.cli extract            # full special100 run
"""

from __future__ import annotations

import argparse
from dataclasses import replace

from .config import Config
from .pipeline import fetch_inputs, run


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nsd-extract",
        description="Extract subject-level NSD fMRI betas for one ROI and subset.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    fetch = sub.add_parser("fetch", help="download metadata and ROI files only")
    fetch.add_argument("--force", action="store_true", help="re-download")

    for name, helptext in (("extract", "run the extraction"),
                           ("all", "fetch then run the extraction")):
        cmd = sub.add_parser(name, help=helptext)
        cmd.add_argument("--only-session", type=int, default=None,
                         help="restrict to one session (writes a _sessionNN run dir)")
        cmd.add_argument("--method", choices=("mean", "median", "none"),
                         default="mean", help="repetition combination (default: mean)")
        cmd.add_argument("--force", action="store_true",
                         help="ignore cached session extracts")
        cmd.add_argument("--offline", action="store_true",
                         help="skip the network-dependent HDF5 cross-check")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = Config()

    if args.command == "fetch":
        print(f"fetching inputs for {cfg.subject_tag} into {cfg.raw_dir}")
        entries = fetch_inputs(cfg, force=args.force)
        print(f"done: {len(entries)} files, manifest at {cfg.manifest_json}")
        return 0

    if args.command == "all":
        fetch_inputs(cfg, force=args.force)

    if args.only_session is not None:
        cfg = replace(cfg, run_suffix=f"_session{int(args.only_session):02d}")

    payload = run(
        cfg,
        only_session=args.only_session,
        method=args.method,
        force=args.force,
        network_check=not args.offline,
    )
    return 0 if payload["summary"]["fail"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
