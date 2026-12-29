"""Unit tests for FilterBench project workspace serialization (.fbench.json)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from filterbench.project import (
    SCHEMA_VERSION,
    FilterProject,
    ProjectFileError,
    default_project,
    load_project,
    save_project,
)


def test_default_project_round_trip(tmp_path: Path):
    proj = default_project("RF Bench Baseline")
    proj.notes = "7th-order harmonic filter test"
    proj.params.update(
        {
            "approx": "elliptic",
            "order": 7,
            "cutoff_hz": 58e6,
            "rp_db": 0.08,
            "rs_db": 50.0,
            "use_ql": True,
            "ql": 130.0,
            "use_qc": True,
            "qc": 300.0,
            "eseries_l": "E24",
            "eseries_c": "E12",
        }
    )
    proj.ui_state.update(
        {
            "theme": "light_gray",
            "layout": "stacked",
            "bode_view": "mag",
            "time_view": "impulse",
            "left_pane_visible": False,
            "context_help_visible": True,
        }
    )

    dest = tmp_path / "ellip7.fbench.json"
    written = save_project(proj, dest)
    assert written == dest
    assert dest.exists()

    loaded = load_project(dest)
    assert loaded.schema_version == SCHEMA_VERSION
    assert loaded.name == "RF Bench Baseline"
    assert loaded.notes == "7th-order harmonic filter test"
    assert loaded.params["approx"] == "elliptic"
    assert loaded.params["cutoff_hz"] == 58e6
    assert loaded.params["use_ql"] is True and loaded.params["ql"] == 130.0
    assert loaded.params["eseries_l"] == "E24"
    assert loaded.params["eseries_c"] == "E12"
    assert loaded.ui_state["theme"] == "light_gray"
    assert loaded.ui_state["layout"] == "stacked"
    assert loaded.ui_state["bode_view"] == "mag"
    assert loaded.ui_state["time_view"] == "impulse"
    assert loaded.ui_state["left_pane_visible"] is False
    assert loaded.ui_state["context_help_visible"] is True


def test_load_project_rejects_invalid_files(tmp_path: Path):
    bad_json = tmp_path / "broken.fbench.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ProjectFileError, match="Invalid JSON"):
        load_project(bad_json)

    wrong_ver = tmp_path / "ver99.fbench.json"
    wrong_ver.write_text(json.dumps({"schema_version": 99, "params": {}}), encoding="utf-8")
    with pytest.raises(ProjectFileError, match="schema_version"):
        load_project(wrong_ver)

    bad_domain = tmp_path / "bad_domain.fbench.json"
    data = default_project().to_dict()
    data["params"]["domain"] = "quantum"
    bad_domain.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ProjectFileError, match="params.domain"):
        load_project(bad_domain)

    bad_cutoff = tmp_path / "bad_cutoff.fbench.json"
    data2 = default_project().to_dict()
    data2["params"]["cutoff_hz"] = -10.0
    bad_cutoff.write_text(json.dumps(data2), encoding="utf-8")
    with pytest.raises(ProjectFileError, match="params.cutoff_hz"):
        load_project(bad_cutoff)

    with pytest.raises(ProjectFileError, match="Could not read"):
        load_project(tmp_path / "nonexistent.fbench.json")
