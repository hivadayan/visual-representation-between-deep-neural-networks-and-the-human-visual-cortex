"""CLI wiring: the command must reach the pipeline with the right options."""

from __future__ import annotations

import sys
from importlib.metadata import entry_points

import pytest

from nsd_extract import cli


@pytest.fixture
def calls(monkeypatch):
    """Record pipeline calls instead of touching the network or disk."""
    recorded = {"fetch": [], "run": []}

    def fake_fetch(cfg, **kwargs):
        recorded["fetch"].append((cfg, kwargs))
        return [{"file": "metadata"}]

    def fake_run(cfg, **kwargs):
        recorded["run"].append((cfg, kwargs))
        return {"summary": {"fail": 0}}

    monkeypatch.setattr(cli, "fetch_inputs", fake_fetch)
    monkeypatch.setattr(cli, "run", fake_run)
    return recorded


def test_parser_requires_a_command():
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args([])


def test_installed_console_script_targets_main():
    scripts = entry_points(group="console_scripts")
    entry = next((script for script in scripts if script.name == "nsd-extract"), None)
    if entry is None:
        pytest.skip("nsd-extraction is not installed in this Python environment")
    assert entry.value == "nsd_extract.cli:main"
    assert entry.load() is cli.main


def test_console_script_test_skips_when_not_installed(monkeypatch):
    monkeypatch.setattr(sys.modules[__name__], "entry_points", lambda **kwargs: [])
    with pytest.raises(pytest.skip.Exception, match="not installed"):
        test_installed_console_script_targets_main()


def test_figures_command_forwards_options(tmp_path, monkeypatch):
    from nsd_extract import figures

    calls = []
    monkeypatch.setattr(figures, "make_figures", lambda *args, **kwargs: (
        calls.append((args, kwargs)) or {"figures": []}
    ))
    assert cli.main(["figures", str(tmp_path), "--order", "native"]) == 0
    assert calls == [((tmp_path, None), {"order_mode": "native"})]


def test_fetch_command_only_downloads_inputs(calls, capsys):
    assert cli.main(["fetch", "--force"]) == 0
    assert len(calls["fetch"]) == 1
    assert calls["fetch"][0][1] == {"force": True}
    assert calls["run"] == []
    assert "fetching inputs" in capsys.readouterr().out


def test_extract_passes_session_method_and_offline(calls):
    assert cli.main(["extract", "--only-session", "9", "--method", "median",
                     "--offline", "--force"]) == 0
    assert calls["fetch"] == []
    cfg, kwargs = calls["run"][0]
    assert cfg.run_suffix == "_session09"
    assert kwargs == {
        "only_session": 9,
        "method": "median",
        "force": True,
        "network_check": False,
    }


def test_all_command_fetches_then_runs(calls):
    assert cli.main(["all"]) == 0
    assert len(calls["fetch"]) == 1
    assert calls["run"][0][1] == {
        "only_session": None,
        "method": "mean",
        "force": False,
        "network_check": True,
    }
    assert calls["run"][0][0].run_suffix == ""


def test_failed_checks_return_nonzero(monkeypatch):
    monkeypatch.setattr(cli, "run", lambda cfg, **kwargs: {"summary": {"fail": 2}})
    assert cli.main(["extract"]) == 1


def test_holdout_subject_uses_isolated_paths(calls):
    assert cli.main(["extract", "--subject", "2", "--subset", "holdout25"]) == 0
    cfg, _ = calls["run"][0]
    assert cfg.run_tag == "subj02_holdout25_v1"
    assert cfg.roi_dir.name == "subj02"
    assert cfg.atlas_path != type(cfg)(project_root=cfg.project_root).atlas_path


def test_rsa_vgg16_controls_flag_is_forwarded(tmp_path, monkeypatch):
    from nsd_extract import rsa

    monkeypatch.setenv("NSD_DATA_ROOT", str(tmp_path))
    seen = {}

    def fake(processed_dir, cache_dir, **kwargs):
        seen["processed_dir"] = processed_dir
        seen["cache_dir"] = cache_dir
        seen["kwargs"] = kwargs
        return {"ok": True}

    monkeypatch.setattr(rsa, "run_vgg16_rsa", fake)
    assert cli.main(["rsa-vgg16", "--controls"]) == 0
    assert seen["kwargs"]["controls"] is True
    assert seen["processed_dir"].name == "subj01_special100_v1"
    assert seen["cache_dir"].name == "nsd"
    assert seen["kwargs"]["fetch_only"] is False


def test_cross_subject_command_builds_subject_paths(tmp_path, monkeypatch):
    from nsd_extract import rsa

    monkeypatch.setenv("NSD_DATA_ROOT", str(tmp_path))
    for subject in (1, 2, 3, 4):
        (tmp_path / "processed" / f"subj{subject:02d}_special100_v1").mkdir(
            parents=True)
    seen = {}

    def fake(directories, **kwargs):
        seen["directories"] = directories
        seen["kwargs"] = kwargs
        return {"n_subjects": len(directories)}

    monkeypatch.setattr(rsa, "run_cross_subject_rsa", fake)
    assert cli.main(["rsa-cross-subject", "--subjects", "1", "2", "3", "4"]) == 0
    assert [p.name for p in seen["directories"]] == [
        "subj01_special100_v1", "subj02_special100_v1",
        "subj03_special100_v1", "subj04_special100_v1",
    ]
    assert seen["kwargs"]["output_dir"].name == "cross_subject_special100_v1"
    assert seen["kwargs"]["n_bootstrap"] == 2000


def test_cross_subject_command_requires_existing_subject_data(tmp_path, monkeypatch):
    monkeypatch.setenv("NSD_DATA_ROOT", str(tmp_path))
    (tmp_path / "processed" / "subj01_special100_v1").mkdir(parents=True)
    with pytest.raises(SystemExit):
        cli.main(["rsa-cross-subject", "--subjects", "1", "2"])


def test_cross_subject_holdout_builds_both_path_sets(tmp_path, monkeypatch):
    from nsd_extract import rsa

    monkeypatch.setenv("NSD_DATA_ROOT", str(tmp_path))
    for subject in (1, 2):
        (tmp_path / "processed" / f"subj{subject:02d}_special100_v1").mkdir(
            parents=True)
        (tmp_path / "processed" / f"subj{subject:02d}_holdout25_v1").mkdir(
            parents=True)
    seen = {}

    def fake(development, holdout, **kwargs):
        seen["development"] = development
        seen["holdout"] = holdout
        seen["kwargs"] = kwargs
        return {"n_subjects": len(development)}

    monkeypatch.setattr(rsa, "run_cross_subject_holdout_rsa", fake)
    assert cli.main(["rsa-cross-subject", "--subjects", "1", "2", "--holdout"]) == 0
    assert [p.name for p in seen["development"]] == [
        "subj01_special100_v1", "subj02_special100_v1",
    ]
    assert [p.name for p in seen["holdout"]] == [
        "subj01_holdout25_v1", "subj02_holdout25_v1",
    ]
    assert seen["kwargs"]["output_dir"].name == "cross_subject_holdout25_v1"

    with pytest.raises(SystemExit):
        cli.main(["rsa-cross-subject", "--subjects", "1", "2", "--holdout",
                  "--subset", "holdout25"])


def test_cross_subject_holdout_requires_holdout_dirs(tmp_path, monkeypatch):
    monkeypatch.setenv("NSD_DATA_ROOT", str(tmp_path))
    for subject in (1, 2):
        (tmp_path / "processed" / f"subj{subject:02d}_special100_v1").mkdir(
            parents=True)
    with pytest.raises(SystemExit):
        cli.main(["rsa-cross-subject", "--subjects", "1", "2", "--holdout"])


def test_extract_first30_holdout_uses_isolated_paths(calls):
    assert cli.main([
        "extract", "--subject", "3", "--subset", "holdout25_first30",
    ]) == 0
    cfg, _ = calls["run"][0]
    assert cfg.run_tag == "subj03_holdout25_first30_v1"
    assert cfg.holdout25_first30_tsv.name == "holdout25_first30.tsv"
    assert cfg.holdout14_first30_tsv.name == "holdout14_first30.tsv"


def test_rsa_generalize_selects_holdout_subset_path(tmp_path, monkeypatch):
    from nsd_extract import rsa

    monkeypatch.setenv("NSD_DATA_ROOT", str(tmp_path))
    seen = {}

    def fake(development, holdout, cache, **kwargs):
        seen["development"] = development
        seen["holdout"] = holdout
        return {"holdout_images": 25}

    monkeypatch.setattr(rsa, "run_vgg16_generalization", fake)
    assert cli.main([
        "rsa-generalize", "--holdout-subset", "holdout25_first30",
    ]) == 0
    assert seen["development"].name == "subj01_special100_v1"
    assert seen["holdout"].name == "subj01_holdout25_first30_v1"

    assert cli.main([
        "rsa-generalize", "--holdout-subset", "holdout14_first30",
    ]) == 0
    assert seen["holdout"].name == "subj01_holdout14_first30_v1"

    with pytest.raises(SystemExit):
        cli.main([
            "rsa-generalize", "--holdout-subset", "holdout25_first30",
            "--holdout-dir", str(tmp_path / "custom"),
        ])


def test_cross_subject_holdout_supports_first30_subsets(tmp_path, monkeypatch):
    from nsd_extract import rsa

    monkeypatch.setenv("NSD_DATA_ROOT", str(tmp_path))
    for subject in (1, 2):
        (tmp_path / "processed" / f"subj{subject:02d}_special100_v1").mkdir(
            parents=True)
        (tmp_path / "processed" / f"subj{subject:02d}_holdout25_first30_v1").mkdir(
            parents=True)
    seen = {}

    def fake(development, holdout, **kwargs):
        seen["development"] = development
        seen["holdout"] = holdout
        seen["kwargs"] = kwargs
        return {"n_subjects": len(development)}

    monkeypatch.setattr(rsa, "run_cross_subject_holdout_rsa", fake)
    assert cli.main([
        "rsa-cross-subject", "--subjects", "1", "2", "--holdout",
        "--holdout-subset", "holdout25_first30",
    ]) == 0
    assert [p.name for p in seen["holdout"]] == [
        "subj01_holdout25_first30_v1", "subj02_holdout25_first30_v1",
    ]
    assert seen["kwargs"]["holdout_subset"] == "holdout25_first30"
    assert seen["kwargs"]["output_dir"].name == "cross_subject_holdout25_first30_v1"

    with pytest.raises(SystemExit):
        cli.main([
            "rsa-cross-subject", "--subjects", "1", "2",
            "--holdout-subset", "holdout25_first30",
        ])
    with pytest.raises(SystemExit):
        cli.main([
            "rsa-cross-subject", "--subjects", "1", "2", "--holdout",
            "--holdout-subset", "holdout14_first30",
        ])  # directories do not exist
