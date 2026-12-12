"""Resumable range download of the official pretrained torchvision VGG16 file.

The legacy PyTorch S3 endpoint is useful when download.pytorch.org cannot be
reached. Fixed-size parts make interrupted large downloads safely resumable.
"""

from __future__ import annotations

import hashlib
import math
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

from .io_remote import RangeRequestError, _parse_content_range, new_session, sha256_file

VGG16_URL = "https://pytorch.s3.amazonaws.com/models/vgg16-397923af.pth"
VGG16_BYTES = 553_433_881
VGG16_SHA256_PREFIX = "397923af"  # Hash published in the torchvision filename.


def fetch_vgg16_weights(dest: Path, *, workers: int = 8,
                        chunk_size: int = 8 << 20) -> Path:
    """Download authenticated-by-hash-prefix official ImageNet VGG16 weights."""
    dest = Path(dest)
    if workers < 1 or chunk_size < 1:
        raise ValueError("workers and chunk_size must be positive")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size == VGG16_BYTES:
        digest = sha256_file(dest)
        if digest.startswith(VGG16_SHA256_PREFIX):
            return dest
        raise ValueError(f"existing checkpoint has wrong SHA-256: {dest}")
    if dest.exists():
        raise ValueError(f"existing checkpoint has wrong size: {dest}")

    part_dir = dest.with_name(dest.name + ".chunks")
    part_dir.mkdir(exist_ok=True)
    count = math.ceil(VGG16_BYTES / chunk_size)

    def get_chunk(i: int) -> Path:
        start = i * chunk_size
        end = min(start + chunk_size, VGG16_BYTES) - 1
        expected = end - start + 1
        path = part_dir / f"{i:04d}-{start}-{end}.bin"
        checksum_path = path.with_suffix(".sha256")
        if (path.exists() and path.stat().st_size == expected
                and checksum_path.exists()):
            if sha256_file(path) == checksum_path.read_text():
                return path
        last_error = None
        with new_session() as session:
            for attempt in range(5):
                try:
                    with session.get(VGG16_URL, headers={"Range": f"bytes={start}-{end}"},
                                     stream=True, timeout=(30, 180)) as response:
                        if response.status_code != 206:
                            raise RangeRequestError(f"range {i}: HTTP {response.status_code}")
                        first, last, total = _parse_content_range(
                            response.headers.get("Content-Range"))
                        if (first, last, total) != (start, end, VGG16_BYTES):
                            raise RangeRequestError(f"range {i}: unexpected Content-Range")
                        data = response.content
                        if len(data) != expected:
                            raise RangeRequestError(f"range {i}: short body {len(data)}")
                    tmp = path.with_suffix(".part")
                    tmp.write_bytes(data)
                    tmp.replace(path)
                    checksum_path.write_text(hashlib.sha256(data).hexdigest())
                    return path
                except (requests.RequestException, OSError) as exc:
                    last_error = exc
                    if attempt < 4:
                        time.sleep(attempt + 1)
        raise OSError(f"cannot retrieve VGG16 range {i}: {last_error}")

    parts = [None] * count
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(get_chunk, i): i for i in range(count)}
        for future in as_completed(futures):
            i = futures[future]
            parts[i] = future.result()
            print(f"VGG16 checkpoint chunks {sum(p is not None for p in parts)}/{count}",
                  flush=True)

    tmp = dest.with_suffix(dest.suffix + ".assembling")
    digest = hashlib.sha256()
    with tmp.open("wb") as out:
        for path in parts:
            with path.open("rb") as src:
                for block in iter(lambda: src.read(1 << 20), b""):
                    out.write(block)
                    digest.update(block)
    if tmp.stat().st_size != VGG16_BYTES or not digest.hexdigest().startswith(VGG16_SHA256_PREFIX):
        tmp.unlink()
        raise ValueError("VGG16 checkpoint size or published SHA-256 prefix differs")
    tmp.replace(dest)
    for path in parts:
        path.unlink()
        path.with_suffix(".sha256").unlink()
    part_dir.rmdir()
    print(f"VGG16 checkpoint SHA-256 {digest.hexdigest()}", flush=True)
    return dest
