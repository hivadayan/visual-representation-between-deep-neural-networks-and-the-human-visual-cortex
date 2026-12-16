"""Selective, lossless retrieval of NSD stimulus pixels (not COCO substitutes).

The public 39 GB HDF5 file contains a contiguous, uncompressed imgBrick. Read
only the byte intervals for the requested 1-based nsdIds via HTTP ranges.
"""

from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from PIL import Image

from .config import S3_BASE
from .io_remote import HTTPRangeFile, sha256_file

STIMULI_URL = f"{S3_BASE}/nsddata_stimuli/stimuli/nsd/nsd_stimuli.hdf5"


def aligned_ids(processed_dir: Path) -> np.ndarray:
    """Require a published, image-level fMRI matrix and matching 1-based ids."""
    processed_dir = Path(processed_dir)
    report = json.loads((processed_dir / "validation_report.json").read_text())
    if not report.get("published") or report.get("outputs", {}).get("aggregation") == "none":
        raise ValueError("RSA needs a published, image-level fMRI run")
    ids = np.load(processed_dir / "image_ids.npy", allow_pickle=False)
    brain = np.load(processed_dir / "fmri_v1.npy", mmap_mode="r", allow_pickle=False)
    meta = pd.read_csv(processed_dir / "image_metadata.csv")
    if (ids.ndim != 1 or ids.dtype.kind not in "iu" or len(ids) < 3
            or len(np.unique(ids)) != len(ids) or np.any(ids < 1)
            or brain.ndim != 2 or brain.shape[0] != len(ids)
            or not np.isfinite(brain).all()
            or len(meta) != len(ids)
            or not np.array_equal(meta["nsd_id"].to_numpy(), ids)
            or not np.array_equal(meta["nsd_index0"].to_numpy(), ids - 1)):
        raise ValueError("fMRI, image IDs and metadata are not aligned special100 outputs")
    return ids


@contextmanager
def _source_file(source: str | Path):
    if str(source).startswith(("https://", "http://")):
        with HTTPRangeFile(str(source), block_size=1 << 20) as fh:
            yield fh
    else:
        with open(source, "rb") as fh:
            yield fh


def _save_manifest(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(".json.part")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def fetch_stimuli(
    ids: np.ndarray,
    cache_dir: Path,
    *,
    source: str | Path = STIMULI_URL,
    expected_shape: tuple[int, int, int] = (425, 425, 3),
) -> list[Path]:
    """Fetch only requested images in row order, resuming from verified PNGs.

    All pixel bytes are read from the HDF5 dataset's actual file offset, not
    inferred from COCO IDs. A manifest records source identity and PNG hashes.
    """
    ids = np.asarray(ids)
    if (ids.ndim != 1 or ids.dtype.kind not in "iu" or not len(ids)
            or np.any(ids < 1) or len(np.unique(ids)) != len(ids)):
        raise ValueError("expected unique, positive 1-based integer nsdIds")
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = cache_dir / "stimulus_manifest.json"
    source_name = str(source)
    expected = int(np.prod(expected_shape))

    def cached_paths() -> list[Path] | None:
        """Return verified local images without contacting the source, if possible."""
        if not manifest_path.exists():
            return None
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (payload.get("source") != source_name
                or payload.get("dataset_shape", [None])[1:] != list(expected_shape)
                or payload.get("dataset_offset") is None):
            return None
        paths, offset = [], int(payload["dataset_offset"])
        for nsd_id in ids:
            nsd_id = int(nsd_id)
            dest = cache_dir / f"nsd_{nsd_id:05d}.png"
            entry = payload.get("images", {}).get(str(nsd_id))
            if (not dest.is_file() or not entry
                    or entry.get("source_byte_offset") != offset + (nsd_id - 1) * expected
                    or entry.get("sha256") != sha256_file(dest)):
                return None
            paths.append(dest)
        return paths

    complete = cached_paths()
    if complete is not None:
        print(f"stimuli: {len(complete)} cached images verified", flush=True)
        return complete

    with _source_file(source) as fh:
        with h5py.File(fh, "r") as h5:
            brick = h5["imgBrick"]
            if (brick.dtype != np.dtype("uint8") or brick.ndim != 4
                    or tuple(brick.shape[1:]) != expected_shape
                    or brick.chunks is not None or brick.compression is not None):
                raise ValueError("imgBrick layout changed; safe direct reads unavailable")
            offset = brick.id.get_offset()
            if offset is None or offset < 0 or int(ids.max()) > brick.shape[0]:
                raise ValueError("invalid imgBrick offset or nsdId outside its bounds")
            image_bytes = expected
            size = fh.seek(0, 2)
            if offset + brick.shape[0] * image_bytes > size:
                raise ValueError("imgBrick extends beyond source file")
            identity = {"source": source_name, "source_size": size,
                        "dataset": "imgBrick", "dataset_offset": offset,
                        "dataset_shape": list(brick.shape)}
            if manifest_path.exists():
                payload = json.loads(manifest_path.read_text(encoding="utf-8"))
                if any(payload.get(k) != v for k, v in identity.items()):
                    raise ValueError("stimulus cache belongs to a different source/layout")
            else:
                payload = {**identity, "images": {}}

            paths = []
            for row, nsd_id in enumerate(ids):
                nsd_id = int(nsd_id)
                key = str(nsd_id)
                dest = cache_dir / f"nsd_{nsd_id:05d}.png"
                entry = payload["images"].get(key)
                if not (entry and dest.is_file() and entry.get("sha256") == sha256_file(dest)):
                    fh.seek(offset + (nsd_id - 1) * image_bytes)
                    pixels = fh.read(image_bytes)
                    if len(pixels) != image_bytes:
                        raise IOError(f"short NSD image read for nsdId {nsd_id}")
                    image = np.frombuffer(pixels, dtype=np.uint8).reshape(expected_shape)
                    tmp = dest.with_suffix(".png.part")
                    Image.fromarray(image, mode="RGB").save(tmp, format="PNG")
                    tmp.replace(dest)
                    payload["images"][key] = {
                        "nsd_id": nsd_id, "nsd_index0": nsd_id - 1,
                        "source_byte_offset": offset + (nsd_id - 1) * image_bytes,
                        "pixel_sha256": hashlib.sha256(pixels).hexdigest(),
                        "sha256": sha256_file(dest),
                    }
                    _save_manifest(manifest_path, payload)
                paths.append(dest)
                print(f"stimulus {row + 1}/{len(ids)}: nsdId {nsd_id}", flush=True)
    return paths
