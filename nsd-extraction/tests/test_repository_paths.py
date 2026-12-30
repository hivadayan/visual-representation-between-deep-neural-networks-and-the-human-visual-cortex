"""Prevent machine-specific user directories from entering repository files."""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
USER_PATH = re.compile(
    rb"[A-Za-z]:[\\/]+Users[\\/]|/[U]sers/|/[h]ome/", re.IGNORECASE
)
SKIP_DIRS = {
    ".git", "data", ".venv", "venv", "__pycache__", ".pytest_cache",
    "build", "dist", "notes",
}
RESULTS_JSON_PRIVATE = re.compile(
    rb"Dropbox|OneDrive|Default Project|\.\.[\\/]", re.IGNORECASE,
)


def repository_files():
    if (REPO_ROOT / ".git").exists():
        names = subprocess.check_output(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
            cwd=REPO_ROOT,
        )
        for name in names.split(b"\0"):
            if name:
                yield REPO_ROOT / name.decode("utf-8", errors="surrogateescape")
    else:
        for directory, subdirs, filenames in os.walk(REPO_ROOT):
            subdirs[:] = [name for name in subdirs if name not in SKIP_DIRS]
            for name in filenames:
                yield Path(directory) / name


def test_user_path_pattern_catches_plain_and_json_escaped_paths():
    windows_path = b"C:" + bytes([92]) + b"Users" + bytes([92]) + b"example"
    for path in (
        windows_path,
        windows_path.replace(bytes([92]), bytes([92, 92])),
        b"C:" + b"/" + b"Users/example",
        b"/" + b"Users/example",
        b"/" + b"home/example",
    ):
        assert USER_PATH.search(path)


def test_repository_has_no_absolute_user_paths():
    violations = []
    for path in repository_files():
        if not path.is_file():  # An existing tracked file may be deleted locally.
            continue
        if USER_PATH.search(path.read_bytes()):
            violations.append(path.relative_to(REPO_ROOT).as_posix())
    assert not violations, "Machine-specific user paths in: " + ", ".join(violations)


def test_exported_json_has_no_private_paths():
    violations = [
        path.relative_to(REPO_ROOT).as_posix()
        for path in (REPO_ROOT / "results").rglob("*.json")
        if RESULTS_JSON_PRIVATE.search(path.read_bytes())
    ]
    assert not violations, "Private paths in exported JSON: " + ", ".join(violations)


@pytest.mark.parametrize("secret", [
    b"Dropbox", b"OneDrive", b"Default Project", b"../",
])
def test_exported_json_path_guard_detects_private_paths(tmp_path, monkeypatch, secret):
    monkeypatch.setattr(sys.modules[__name__], "REPO_ROOT", tmp_path)
    report = tmp_path / "results" / "case" / "validation_report.json"
    report.parent.mkdir(parents=True)
    report.write_bytes(b'{"path": "' + secret + b'"}')
    with pytest.raises(AssertionError, match="case/validation_report.json"):
        test_exported_json_has_no_private_paths()


def test_repository_path_scan_without_git(tmp_path, monkeypatch):
    monkeypatch.setattr(sys.modules[__name__], "REPO_ROOT", tmp_path)
    monkeypatch.setattr(subprocess, "check_output",
                        lambda *args, **kwargs: pytest.fail("git was called"))
    private_path = b"/" + b"Users/example"
    for name in SKIP_DIRS - {".git"}:
        directory = tmp_path / name
        directory.mkdir()
        (directory / "ignored.txt").write_bytes(private_path)
    nested = tmp_path / "source"
    nested.mkdir()
    (nested / "safe.txt").write_text("relative path")
    test_repository_has_no_absolute_user_paths()
    (nested / "bad.txt").write_bytes(private_path)
    with pytest.raises(AssertionError, match="source/bad.txt"):
        test_repository_has_no_absolute_user_paths()
