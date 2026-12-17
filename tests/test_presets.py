"""Unit tests for grouped built-in and custom user presets."""
from __future__ import annotations

from pathlib import Path

import pytest

from filterbench.presets import (
    BUILTIN_PRESETS,
    BUILTIN_PRESETS_RU,
    PRESET_GROUPS,
    all_presets,
    delete_user_preset,
    grouped_presets,
    load_user_presets,
    save_user_preset,
)
from filterbench.project import default_params


def test_builtin_presets_cover_all_technical_groups():
    assert len(BUILTIN_PRESETS) >= 34
    groups = {p["group"] for p in BUILTIN_PRESETS}
    for req in PRESET_GROUPS[:-1]:
        assert req in groups, f"Missing built-in presets for group {req!r}"
    keys = [p["key"] for p in BUILTIN_PRESETS]
    assert len(keys) == len(set(keys)), "Duplicate preset keys found"
    for key in keys:
        ru = BUILTIN_PRESETS_RU.get(key)
        assert ru is not None, f"Missing RU translation for built-in preset {key!r}"
        for field in ("preset_label", "title", "badge", "summary", "specs"):
            assert ru.get(field, "").strip(), f"Empty RU {field!r} for preset {key!r}"


def test_user_preset_save_load_dedup_and_delete(tmp_path: Path):
    store = tmp_path / "presets.json"
    assert load_user_presets(store) == []

    p1 = save_user_preset(
        "My 144 MHz BPF",
        "Analog · Passive LC (BP / BS)",
        {**default_params(), "ftype": "bandpass", "cutoff_hz": 144e6, "cutoff2_hz": 148e6},
        summary="2m amateur band filter",
        path=store,
    )
    assert p1["key"] == "user_my_144_mhz_bpf"
    assert p1["is_user"] is True

    # Saving with same name generates a unique suffixed key
    p2 = save_user_preset(
        "My 144 MHz BPF",
        "Custom User Presets",
        default_params(),
        path=store,
    )
    assert p2["key"] == "user_my_144_mhz_bpf_2"

    loaded = load_user_presets(store)
    assert [x["key"] for x in loaded] == [p1["key"], p2["key"]]
    assert len(all_presets(store)) == len(BUILTIN_PRESETS) + 2

    grouped = dict(grouped_presets(store))
    assert any(x["key"] == p1["key"] for x in grouped["Analog · Passive LC (BP / BS)"])
    assert any(x["key"] == p2["key"] for x in grouped["Custom User Presets"])

    assert delete_user_preset(p1["key"], path=store) is True
    assert delete_user_preset("nonexistent", path=store) is False
    assert [x["key"] for x in load_user_presets(store)] == [p2["key"]]

    # Built-in presets are strictly protected and can never be deleted
    for bp in BUILTIN_PRESETS[:3]:
        assert delete_user_preset(bp["key"], path=store) is False
    assert len(all_presets(store)) == len(BUILTIN_PRESETS) + 1

    with pytest.raises(ValueError, match="empty"):
        save_user_preset("   ", "Custom User Presets", default_params(), path=store)
