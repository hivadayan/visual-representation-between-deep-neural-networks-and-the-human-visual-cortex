"""CLI wiring: the command must reach the pipeline with the right options."""

from __future__ import annotations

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
