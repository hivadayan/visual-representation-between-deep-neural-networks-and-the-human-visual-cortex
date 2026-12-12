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
    rsa = sub.add_parser("rsa-vgg16", help="fetch special100 images and compare VGG16 layers with V1")
    rsa.add_argument("--fetch-only", action="store_true",
                     help="retrieve and verify stimuli without loading PyTorch")
    rsa.add_argument("--source", default=None,
                     help="NSD HDF5 source URL (or local file for offline use)")
    rsa.add_argument("--batch-size", type=int, default=4)
    rsa.add_argument("--device", default="cpu", help="PyTorch device (default: cpu)")
    rsa.add_argument("--pool-size", type=int, default=7)
    rsa.add_argument("--weights-path", default=None,
                     help="local torchvision VGG16 state_dict when online weights are unavailable")
    rsa.add_argument("--fetch-weights", action="store_true",
                     help="retrieve official VGG16 weights from PyTorch's S3 mirror using verified ranges")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = Config()

    if args.command == "rsa-vgg16":
        from .rsa import run_vgg16_rsa
        from .stimuli import STIMULI_URL

        if args.fetch_weights and args.weights_path:
            parser.error("--fetch-weights and --weights-path are mutually exclusive")
        weights_path = args.weights_path
        if args.fetch_weights:
            from .model_weights import fetch_vgg16_weights

            weights_path = fetch_vgg16_weights(
                cfg.raw_dir / "models" / "vgg16-397923af.pth")
        result = run_vgg16_rsa(
            cfg.processed_dir, cfg.raw_dir / "stimuli" / "nsd",
            source=args.source or STIMULI_URL, batch_size=args.batch_size,
            device=args.device, pool_size=args.pool_size,
            fetch_only=args.fetch_only, weights_path=weights_path,
        )
        print(result)
        return 0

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
