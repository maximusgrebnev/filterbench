"""Tests for persistent FilterBench application settings (~/.filterbench/settings.json)."""
from __future__ import annotations

from pathlib import Path

from filterbench.settings import AppSettings, default_settings, load_settings, save_settings


def test_settings_round_trip_and_atomic_save(tmp_path: Path):
    p = tmp_path / "sub" / "settings.json"
    s = AppSettings(
        theme="light_gray",
        default_layout="stacked",
        show_left_pane=False,
        show_right_pane=True,
        default_r0=75.0,
        constant_q_default=False,
        auto_synthesize=True,
        default_bode_view="mag",
        show_derived_points=False,
        show_base_overlay=False,
        ringing_settle_band=0.05,
        auto_save_project=True,
        timestamp_filenames=False,
        spice_verify_points=1001,
    )
    saved = save_settings(s, p)
    assert saved == p and p.exists()
    loaded = load_settings(p)
    assert loaded == s


def test_settings_missing_and_corrupt_files_fall_back_safely(tmp_path: Path):
    assert load_settings(tmp_path / "does_not_exist.json") == default_settings()

    bad = tmp_path / "corrupt.json"
    bad.write_text("{not-json", encoding="utf-8")
    assert load_settings(bad) == default_settings()


def test_settings_normalization_clamps_invalid_values():
    s = AppSettings.from_dict({
        "theme": "neon_purple",
        "default_layout": "diagonal",
        "default_bode_view": "invalid",
        "default_r0": -50.0,
        "ringing_settle_band": 0.33,
        "spice_verify_points": 999999,
    })
    d = default_settings()
    assert s.theme == d.theme
    assert s.default_layout == d.default_layout
    assert s.default_bode_view == d.default_bode_view
    assert s.default_r0 == d.default_r0
    assert s.ringing_settle_band == d.ringing_settle_band
    assert s.spice_verify_points == d.spice_verify_points
