"""Reproducible NSD extraction pipeline (subject 01, special100, V1).

Stages:
    0. Remote access + configuration (io_remote, config)
    1. Metadata + trial/image ID mapping (metadata, design)
    2. ROI loading + coordinate-space checks (roi)
    3. Beta reading + scaling (betas)
    4. Per-session extraction + caching (extract)
    5. Repetition combination (aggregate)
    6. Output writing + validation (validate, cli)
"""

__version__ = "0.2.0"
