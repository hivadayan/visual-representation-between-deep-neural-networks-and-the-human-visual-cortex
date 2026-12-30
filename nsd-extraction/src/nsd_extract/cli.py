"""Command line interface.

Examples
--------
    nsd-extract fetch
    nsd-extract extract --only-session 9
    nsd-extract extract            # full special100 run
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from .config import (
    Config,
    HOLDOUT_SUBSETS,
    SUBSETS,
)
from .pipeline import fetch_inputs, run


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nsd-extract",
        description="Extract subject-level NSD fMRI betas for one ROI and subset.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    fetch = sub.add_parser("fetch", help="download metadata and ROI files only")
    fetch.add_argument("--force", action="store_true", help="re-download")
    fetch.add_argument("--subject", type=int, choices=range(1, 9), default=1,
                       metavar="{1..8}", help="NSD participant (default: 1)")

    for name, helptext in (("extract", "run the extraction"),
                           ("all", "fetch then run the extraction")):
        cmd = sub.add_parser(name, help=helptext)
        cmd.add_argument("--only-session", type=int, default=None,
                         help="restrict to one session (writes a _sessionNN run dir)")
        cmd.add_argument("--subset", choices=SUBSETS,
                         default="special100",
                         help="development special100 or frozen holdout set")
        cmd.add_argument("--subject", type=int, choices=range(1, 9), default=1,
                         metavar="{1..8}", help="NSD participant (default: 1)")
        cmd.add_argument("--method", choices=("mean", "median", "none"),
                         default="mean", help="repetition combination (default: mean)")
        cmd.add_argument("--force", action="store_true",
                         help="ignore cached session extracts")
        cmd.add_argument("--offline", action="store_true",
                         help="skip the network-dependent HDF5 cross-check")
    rsa = sub.add_parser("rsa-vgg16", help="fetch selected images and compare VGG16 layers with V1")
    rsa.add_argument("--subset", choices=SUBSETS,
                     default="special100")
    rsa.add_argument("--subject", type=int, choices=range(1, 9), default=1,
                     metavar="{1..8}")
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
    rsa.add_argument("--controls", action="store_true",
                     help=("also run untrained-weight, pixel and Gabor controls plus "
                           "V1 label-permutation tests; writes baselines.csv"))
    generalize = sub.add_parser(
        "rsa-generalize",
        help="select the best layer on special100 and score it on holdout25",
    )
    generalize.add_argument("--development-dir", default=None,
                            help="published special100 processed directory")
    generalize.add_argument("--holdout-dir", default=None,
                            help="published holdout processed directory")
    generalize.add_argument("--holdout-subset", choices=HOLDOUT_SUBSETS,
                            default=None,
                            help="holdout subset name when --holdout-dir is omitted")
    generalize.add_argument("--source", default=None)
    generalize.add_argument("--batch-size", type=int, default=4)
    generalize.add_argument("--device", default="cpu")
    generalize.add_argument("--pool-size", type=int, default=7)
    generalize.add_argument("--weights-path", default=None)
    generalize.add_argument("--fetch-weights", action="store_true")
    cross = sub.add_parser(
        "rsa-cross-subject",
        help="leave-one-subject-out layer selection across validated subjects",
    )
    cross.add_argument("--subjects", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6, 7, 8],
                       metavar="N", help="NSD participants with extracted data")
    cross.add_argument("--subset", choices=SUBSETS,
                       default="special100")
    cross.add_argument("--holdout", action="store_true",
                       help="select on shared special100, score on each subject's holdout set")
    cross.add_argument("--holdout-subset", choices=HOLDOUT_SUBSETS, default=None,
                       help="holdout subset for --holdout (default: holdout25)")
    cross.add_argument("--output-dir", default=None)
    cross.add_argument("--n-bootstrap", type=int, default=2000)
    cross.add_argument("--seed", type=int, default=20261212)
    figures = sub.add_parser("figures", help="plot saved VGG16/V1 RSA results")
    figures.add_argument("out", type=Path, help="RSA output directory")
    figures.add_argument("--fig-dir", type=Path, default=None)
    figures.add_argument("--order", choices=("clustered", "native"), default="clustered")
    figures.add_argument("--export-pdf-dir", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "figures":
        from .figures import export_annotated_pdfs, make_figures, _read_layer_scores, _read_summary

        manifest = make_figures(args.out, args.fig_dir, order_mode=args.order)
        if args.export_pdf_dir is not None:
            fig_dir = args.fig_dir or args.out / "figures"
            pdfs = export_annotated_pdfs(
                fig_dir, args.export_pdf_dir,
                summary=_read_summary(args.out),
                layer_scores=_read_layer_scores(args.out),
            )
            manifest["annotated_pdfs"] = [str(p) for p in pdfs]
        print(json.dumps(manifest["figures"], indent=2))
        return 0
    cfg = Config(
        subject=getattr(args, "subject", 1),
        subset=getattr(args, "subset", "special100"),
    )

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
            controls=args.controls,
        )
        print(result)
        return 0

    if args.command == "rsa-generalize":
        from pathlib import Path
        from .rsa import run_vgg16_generalization
        from .stimuli import STIMULI_URL
        if args.fetch_weights and args.weights_path:
            parser.error("--fetch-weights and --weights-path are mutually exclusive")
        if args.holdout_dir and args.holdout_subset:
            parser.error("--holdout-dir and --holdout-subset are mutually exclusive")
        weights_path = args.weights_path
        if args.fetch_weights:
            from .model_weights import fetch_vgg16_weights
            weights_path = fetch_vgg16_weights(
                cfg.raw_dir / "models" / "vgg16-397923af.pth"
            )
        development = Path(args.development_dir) if args.development_dir else (
            cfg.data_root / "processed" / "subj01_special100_v1"
        )
        holdout_subset = args.holdout_subset or "holdout25"
        holdout = Path(args.holdout_dir) if args.holdout_dir else (
            cfg.data_root / "processed" / f"subj01_{holdout_subset}_v1"
        )
        result = run_vgg16_generalization(
            development, holdout, cfg.raw_dir / "stimuli" / "generalization",
            source=args.source or STIMULI_URL, batch_size=args.batch_size,
            device=args.device, pool_size=args.pool_size,
            weights_path=weights_path,
        )
        print(result)
        return 0

    if args.command == "rsa-cross-subject":
        from pathlib import Path
        from .rsa import run_cross_subject_holdout_rsa, run_cross_subject_rsa

        if args.holdout and args.subset != "special100":
            parser.error("--holdout selects on special100; do not combine with --subset")
        if args.holdout_subset and not args.holdout:
            parser.error("--holdout-subset requires --holdout")
        development = [
            cfg.data_root / "processed" / f"subj{subject:02d}_special100_v1"
            for subject in args.subjects
        ]
        if args.holdout:
            holdout_subset = args.holdout_subset or "holdout25"
            holdout = [
                cfg.data_root / "processed" / f"subj{subject:02d}_{holdout_subset}_v1"
                for subject in args.subjects
            ]
            missing = [str(p) for p in development + holdout if not p.is_dir()]
            if missing:
                parser.error("missing processed subject directories: " + ", ".join(missing))
            output_dir = (Path(args.output_dir) if args.output_dir else
                          cfg.data_root / "processed" / f"cross_subject_{holdout_subset}_v1")
            result = run_cross_subject_holdout_rsa(
                development, holdout, output_dir=output_dir,
                n_bootstrap=args.n_bootstrap, seed=args.seed,
                holdout_subset=holdout_subset,
            )
        else:
            processed = [
                cfg.data_root / "processed" / f"subj{subject:02d}_{args.subset}_v1"
                for subject in args.subjects
            ]
            missing = [str(p) for p in processed if not p.is_dir()]
            if missing:
                parser.error("missing processed subject directories: " + ", ".join(missing))
            output_dir = (Path(args.output_dir) if args.output_dir else
                          cfg.data_root / "processed" / f"cross_subject_{args.subset}_v1")
            result = run_cross_subject_rsa(
                processed, output_dir=output_dir,
                n_bootstrap=args.n_bootstrap, seed=args.seed,
            )
        print(json.dumps(result, indent=2))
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
