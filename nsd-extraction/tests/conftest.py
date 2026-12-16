"""Shared synthetic fixtures: fake NSD design, fake beta files, fake HTTP server.

Nothing here touches the network, so the whole suite runs offline in seconds.
"""

from __future__ import annotations

import gzip
import struct
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pandas as pd
import pytest

from nsd_extract.config import TRIALS_PER_SESSION
from nsd_extract.metadata import ExpDesign

SPATIAL = (81, 104, 83)


@pytest.fixture(scope="session")
def design() -> ExpDesign:
    """A full-size design where every subject sees the same 10,000 images 3x."""
    rng = np.random.default_rng(0)
    subjectim = np.tile(np.arange(1, 10_001, dtype=np.int64), (8, 1))
    master = np.tile(np.arange(1, 10_001, dtype=np.int64), 3)
    rng.shuffle(master)
    return ExpDesign(subjectim=subjectim, masterordering=master,
                     sharedix=np.arange(1, 1001, dtype=np.int64))


@pytest.fixture(scope="session")
def stim_info(design: ExpDesign) -> pd.DataFrame:
    """Synthetic stand-in for nsd_stim_info_merged.csv (1-based rep trials)."""
    ids = design.image_ids_for_subject(1)
    rows = []
    for nsd_id in range(1, 10_001):
        trials = np.where(ids == nsd_id)[0]
        rows.append({
            "nsdId": nsd_id - 1,          # the CSV column is 0-based, like its index
            "cocoId": 1000 + nsd_id,
            "cocoSplit": "train2017",
            "shared1000": nsd_id <= 1000,
            "subject1_rep0": int(trials[0]) + 1,
            "subject1_rep1": int(trials[1]) + 1,
            "subject1_rep2": int(trials[2]) + 1,
        })
    return pd.DataFrame(rows).set_index("nsdId", drop=False)


def make_nifti_gz(volumes: np.ndarray, shape: tuple[int, int, int] | None = None) -> bytes:
    """Build a minimal gzipped int16 NIfTI-1 4-D file from ``(T, *shape)``.

    ``shape`` defaults to the subject-01 grid; pass a different per-subject
    grid to exercise participants whose func1pt8mm volume differs.
    """
    t = volumes.shape[0]
    spatial = tuple(int(v) for v in (shape or SPATIAL))
    if tuple(volumes.shape[1:]) != spatial:
        raise ValueError("volumes must match the requested spatial shape")
    header = bytearray(352)
    struct.pack_into("<i", header, 0, 348)
    struct.pack_into("<8h", header, 40, 4, *spatial, t, 1, 1, 1)
    struct.pack_into("<2h", header, 70, 4, 16)          # int16
    struct.pack_into("<8f", header, 76, 1.0, 1.8, 1.8, 1.8, 1, 1, 1, 1)
    struct.pack_into("<f", header, 108, 352.0)
    struct.pack_into("<2h", header, 252, 0, 1)          # qform, sform
    struct.pack_into("<12f", header, 280,
                     1.8, 0, 0, -72.0,
                     0, 1.8, 0, -92.7,
                     0, 0, 1.8, -73.8)
    body = volumes.astype("<i2").transpose(0, 3, 2, 1).tobytes()
    return gzip.compress(bytes(header) + body, compresslevel=1)


@pytest.fixture(scope="session")
def nifti_gz():
    """Expose the synthetic NIfTI builder as a fixture (no cross-imports)."""
    return make_nifti_gz


class RangeHandler(BaseHTTPRequestHandler):
    """Serves an in-memory payload with Range support and switchable faults."""

    payload = b""
    mode = "ok"

    def log_message(self, *args):  # keep pytest output clean
        pass

    def do_HEAD(self):
        self.send_response(200)
        self.send_header("Content-Length", str(len(self.payload)))
        self.end_headers()

    def do_GET(self):
        header = self.headers.get("Range")
        if self.mode == "not_found":
            self.send_response(404)
            self.end_headers()
            return
        if self.mode == "forbidden_416":
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{len(self.payload)}")
            self.end_headers()
            return
        if self.mode == "bare_416":
            self.send_response(416)
            self.end_headers()
            return
        if self.mode == "eof_416":
            if header:
                first, _, _ = header.split("=")[1].partition("-")
            else:
                first = "0"
            if int(first) >= len(self.payload):
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{len(self.payload)}")
                self.end_headers()
                return
        if not header or self.mode == "ignore_range":
            self.send_response(200)
            self.send_header("Content-Length", str(len(self.payload)))
            self.end_headers()
            self.wfile.write(self.payload)
            return

        first, _, last = header.split("=")[1].partition("-")
        start = int(first)
        if start >= len(self.payload):
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{len(self.payload)}")
            self.end_headers()
            return
        if last == "":
            end = len(self.payload) - 1
        else:
            end = min(int(last), len(self.payload) - 1)
        if self.mode == "fail_second_block" and start >= 512:
            # First block (start 0) is served, later blocks fail: used to prove
            # a mid-read failure does not advance the logical file position.
            self.send_response(500)
            self.end_headers()
            return
        body = self.payload[start:end + 1]

        if self.mode == "bad_content_range":
            self.send_response(206)
            self.send_header("Content-Range", f"bytes 0-{len(body) - 1}/{len(self.payload)}")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if self.mode == "wrong_resume_offset":
            # Claims the range starts at 0 regardless of what was requested.
            self.send_response(206)
            self.send_header("Content-Range", f"bytes 0-{len(body) - 1}/{len(self.payload)}")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        total = len(self.payload)
        if self.mode == "wrong_total":
            total += 1024
        if self.mode == "shrink_total":
            total = max(0, len(self.payload) - 50)

        if self.mode == "truncate":
            body = body[:-5]

        if self.mode == "short_with_matching_range":
            # A server that truncates the body *and* rewrites Content-Range to
            # match. The old code accepted this silently, mid-file.
            body = body[:-5]
            end = start + len(body) - 1

        self.send_response(206)
        self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def range_server():
    """Yield ``(url, payload_setter, mode_setter)`` backed by a local server."""
    handler = RangeHandler
    handler.payload = b""
    handler.mode = "ok"
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_address[1]}/blob"

    def set_payload(data: bytes):
        handler.payload = data

    def set_mode(mode: str):
        handler.mode = mode

    try:
        yield url, set_payload, set_mode
    finally:
        server.shutdown()
        server.server_close()
