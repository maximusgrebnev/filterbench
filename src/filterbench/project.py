"""FilterBench workspace project persistence (.fbench.json).

Pure-Python schema and atomic JSON serializer/validator for saving,
loading, and resetting complete FilterBench GUI workbench sessions.
"""
from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .active_cascade import ACTIVE_TOPOLOGIES
from .core import Approximation, FilterType
from .digital import DIGITAL_METHODS, WINDOWS

SCHEMA_VERSION = 1
PROJECT_EXTENSION = ".fbench.json"

VALID_DOMAINS = ("analog", "iir", "fir")
VALID_ANALOG_MODES = (
    "lc_pi",
    "lc_t",
    "lc_coupled_shunt_c",
    "lc_coupled_series_c",
    "lc_equal_l",
    "st_load",
    "st_source",
    "st_current",
    "active",
)
VALID_ESERIES = (None, "E6", "E12", "E24", "E48", "E96")
VALID_THEMES = ("dark", "dark_gray", "sodium_amber", "light", "light_gray")
VALID_LAYOUTS = ("side_by_side", "stacked", "circuit_only", "charts_only")
VALID_BODE_VIEWS = ("all", "mag", "phase", "gd")
VALID_TIME_VIEWS = ("all", "step", "impulse")


class ProjectFileError(ValueError):
    """Raised when a FilterBench project file is malformed or invalid."""


def default_params() -> dict[str, Any]:
    """Return the default filter synthesis parameter dictionary."""
    return {
        "domain": "analog",
        "approx": Approximation.BUTTERWORTH.value,
        "ftype": FilterType.LOWPASS.value,
        "order": 4,
        "auto_order": False,
        "asymmetric": False,
        "order_hi": 4,
        "cutoff_hz": 1000.0,
        "cutoff2_hz": 3000.0,
        "rp_db": 0.5,
        "rs_db": 40.0,
        "fstop_hz": 2500.0,
        "analog_mode": "lc_pi",
        "r0": 50.0,
        "r_load": 50.0,
        "r_load_linked": True,
        "use_ql": False,
        "ql": 130.0,
        "use_qc": False,
        "qc": 300.0,
        "q_const": True,
        "eseries_l": None,
        "eseries_c": None,
        "balanced": False,
        "coupled_auto_l": True,
        "coupled_l_h": 10e-6,
        "end_coupled": False,
        "swap_end_lc": False,
        "use_parasitics": False,
        "dcr_ohm": 0.0,
        "use_srf": False,
        "srf_hz": 500e6,
        "use_esl": False,
        "esl_h": 0.5e-9,
        "zero_order": "",
        "fitted_elements": None,
        "cap_nf": 10.0,
        "active_stage_topo": "auto",
        "active_eseries_r": None,
        "active_eseries_c": None,
        "notch_hz": "",
        "notch_q": 5.0,
        "fs_hz": 48000.0,
        "iir_method": "bilinear",
        "fir_taps": 65,
        "fir_window": "hamming",
        "kaiser_beta": 5.0,
    }


def default_ui_state() -> dict[str, Any]:
    """Return the default workbench UI view state dictionary."""
    return {
        "theme": "dark",
        "layout": "side_by_side",
        "bode_view": "all",
        "time_view": "all",
        "show_base": True,
        "show_s21": True,
        "show_s11": True,
        "lin_freq": False,
        "show_gd": True,
        "show_markers": True,
        "active_chart_tab": 0,
        "active_circuit_tab": 0,
        "left_pane_visible": True,
        "context_help_visible": True,
    }


@dataclass
class FilterProject:
    """Complete serializable FilterBench workspace state."""

    name: str = "Untitled Project"
    notes: str = ""
    params: dict[str, Any] = field(default_factory=default_params)
    ui_state: dict[str, Any] = field(default_factory=default_ui_state)
    schema_version: int = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        """Convert to a validated JSON-serializable dictionary."""
        validated = validate_project_dict(
            {
                "schema_version": self.schema_version,
                "app": "FilterBench",
                "name": self.name,
                "notes": self.notes,
                "params": dict(self.params),
                "ui_state": dict(self.ui_state),
            }
        )
        return validated

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> FilterProject:
        """Validate and construct a FilterProject from a decoded JSON object."""
        data = validate_project_dict(raw)
        return cls(
            name=data["name"],
            notes=data["notes"],
            params=data["params"],
            ui_state=data["ui_state"],
            schema_version=data["schema_version"],
        )


def default_project(name: str = "Untitled Project") -> FilterProject:
    """Create a fresh default FilterBench project workspace."""
    return FilterProject(
        name=name,
        notes="",
        params=default_params(),
        ui_state=default_ui_state(),
        schema_version=SCHEMA_VERSION,
    )


def _as_finite_float(val: Any, name: str, *, lo: float | None = None, hi: float | None = None) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ProjectFileError(f"Field '{name}' must be a number, got {type(val).__name__}.")
    f = float(val)
    if not math.isfinite(f):
        raise ProjectFileError(f"Field '{name}' must be finite, got {val!r}.")
    if lo is not None and f < lo:
        raise ProjectFileError(f"Field '{name}' must be >= {lo}, got {f}.")
    if hi is not None and f > hi:
        raise ProjectFileError(f"Field '{name}' must be <= {hi}, got {f}.")
    return f


def _as_int(val: Any, name: str, *, lo: int, hi: int) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ProjectFileError(f"Field '{name}' must be an integer, got {val!r}.")
    if not (lo <= val <= hi):
        raise ProjectFileError(f"Field '{name}' must be in [{lo}, {hi}], got {val}.")
    return int(val)


def _as_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise ProjectFileError(f"Field '{name}' must be a boolean, got {val!r}.")
    return val


def _as_choice(val: Any, name: str, choices: tuple[Any, ...]) -> Any:
    if val not in choices:
        raise ProjectFileError(f"Field '{name}' must be one of {choices!r}, got {val!r}.")
    return val


def _as_fitted_elements(val: Any) -> list[dict[str, Any]] | None:
    if val is None or val == []:
        return None
    if not isinstance(val, list):
        raise ProjectFileError(
            f"Field 'params.fitted_elements' must be a list or null, got {type(val).__name__}."
        )
    out: list[dict[str, Any]] = []
    for idx, item in enumerate(val):
        if not isinstance(item, dict):
            raise ProjectFileError(
                f"Field 'params.fitted_elements[{idx}]' must be an object."
            )
        kind = item.get("kind")
        if not isinstance(kind, str) or not kind.strip():
            raise ProjectFileError(
                f"Field 'params.fitted_elements[{idx}].kind' must be a non-empty string."
            )
        v1 = _as_finite_float(item.get("value"), f"params.fitted_elements[{idx}].value", lo=1e-24)
        v2_raw = item.get("value2", 0.0)
        v2 = 0.0 if v2_raw is None else _as_finite_float(v2_raw, f"params.fitted_elements[{idx}].value2", lo=0.0)
        out.append({"kind": kind.strip(), "value": v1, "value2": v2})
    return out


def validate_project_dict(raw: Any) -> dict[str, Any]:
    """Strictly validate and normalize a raw project dictionary."""
    if not isinstance(raw, dict):
        raise ProjectFileError("Project root must be a JSON object.")

    version = raw.get("schema_version", SCHEMA_VERSION)
    if isinstance(version, bool) or not isinstance(version, int) or version != SCHEMA_VERSION:
        raise ProjectFileError(
            f"Unsupported project schema_version {version!r} (expected {SCHEMA_VERSION})."
        )

    name = raw.get("name", "Untitled Project")
    notes = raw.get("notes", "")
    if not isinstance(name, str) or not isinstance(notes, str):
        raise ProjectFileError("Fields 'name' and 'notes' must be strings.")

    raw_params = raw.get("params")
    if not isinstance(raw_params, dict):
        raise ProjectFileError("Project must include a 'params' object.")
    merged_p = default_params()
    merged_p.update(raw_params)

    approx_choices = tuple(a.value for a in Approximation)
    ftype_choices = tuple(f.value for f in FilterType)

    r0_val = _as_finite_float(merged_p["r0"], "params.r0", lo=1e-4, hi=1e7)
    if "r_load" in raw_params and raw_params["r_load"] is not None:
        r_load_val = _as_finite_float(raw_params["r_load"], "params.r_load", lo=1e-4, hi=1e7)
    else:
        r_load_val = r0_val
    if "r_load_linked" in raw_params:
        r_load_linked_val = _as_bool(raw_params["r_load_linked"], "params.r_load_linked")
    else:
        r_load_linked_val = abs(r_load_val - r0_val) <= 1e-9 * max(r0_val, r_load_val)
    if r_load_linked_val:
        r_load_val = r0_val

    params = {
        "domain": _as_choice(merged_p["domain"], "params.domain", VALID_DOMAINS),
        "approx": _as_choice(merged_p["approx"], "params.approx", approx_choices),
        "ftype": _as_choice(merged_p["ftype"], "params.ftype", ftype_choices),
        "order": _as_int(merged_p["order"], "params.order", lo=1, hi=64),
        "auto_order": _as_bool(merged_p["auto_order"], "params.auto_order"),
        "asymmetric": _as_bool(merged_p["asymmetric"], "params.asymmetric"),
        "order_hi": _as_int(merged_p["order_hi"], "params.order_hi", lo=1, hi=32),
        "cutoff_hz": _as_finite_float(merged_p["cutoff_hz"], "params.cutoff_hz", lo=1e-6, hi=1e12),
        "cutoff2_hz": _as_finite_float(merged_p["cutoff2_hz"], "params.cutoff2_hz", lo=1e-6, hi=1e12),
        "rp_db": _as_finite_float(merged_p["rp_db"], "params.rp_db", lo=1e-4, hi=20.0),
        "rs_db": _as_finite_float(merged_p["rs_db"], "params.rs_db", lo=0.5, hi=200.0),
        "fstop_hz": _as_finite_float(merged_p["fstop_hz"], "params.fstop_hz", lo=1e-6, hi=1e12),
        "analog_mode": _as_choice(merged_p["analog_mode"], "params.analog_mode", VALID_ANALOG_MODES),
        "r0": r0_val,
        "r_load": r_load_val,
        "r_load_linked": r_load_linked_val,
        "use_ql": _as_bool(merged_p["use_ql"], "params.use_ql"),
        "ql": _as_finite_float(merged_p["ql"], "params.ql", lo=1.0, hi=1e6),
        "use_qc": _as_bool(merged_p["use_qc"], "params.use_qc"),
        "qc": _as_finite_float(merged_p["qc"], "params.qc", lo=1.0, hi=1e6),
        "q_const": _as_bool(merged_p["q_const"], "params.q_const"),
        "eseries_l": _as_choice(merged_p["eseries_l"], "params.eseries_l", VALID_ESERIES),
        "eseries_c": _as_choice(merged_p["eseries_c"], "params.eseries_c", VALID_ESERIES),
        "balanced": _as_bool(merged_p.get("balanced", False), "params.balanced"),
        "coupled_auto_l": _as_bool(merged_p.get("coupled_auto_l", True), "params.coupled_auto_l"),
        "coupled_l_h": _as_finite_float(merged_p.get("coupled_l_h", 10e-6), "params.coupled_l_h", lo=1e-12, hi=1e3),
        "end_coupled": _as_bool(merged_p.get("end_coupled", False), "params.end_coupled"),
        "swap_end_lc": _as_bool(merged_p.get("swap_end_lc", False), "params.swap_end_lc"),
        "use_parasitics": _as_bool(merged_p.get("use_parasitics", False), "params.use_parasitics"),
        "dcr_ohm": _as_finite_float(merged_p.get("dcr_ohm", 0.0), "params.dcr_ohm", lo=0.0, hi=1e6),
        "use_srf": _as_bool(merged_p.get("use_srf", False), "params.use_srf"),
        "srf_hz": _as_finite_float(merged_p.get("srf_hz", 500e6), "params.srf_hz", lo=1.0, hi=1e12),
        "use_esl": _as_bool(merged_p.get("use_esl", False), "params.use_esl"),
        "esl_h": _as_finite_float(merged_p.get("esl_h", 0.5e-9), "params.esl_h", lo=0.0, hi=1.0),
        "zero_order": str(merged_p.get("zero_order", "") or ""),
        "fitted_elements": _as_fitted_elements(merged_p.get("fitted_elements")),
        "cap_nf": _as_finite_float(merged_p["cap_nf"], "params.cap_nf", lo=1e-3, hi=1e7),
        "active_stage_topo": _as_choice(
            merged_p.get("active_stage_topo", "auto"),
            "params.active_stage_topo",
            ACTIVE_TOPOLOGIES,
        ),
        "active_eseries_r": _as_choice(
            merged_p.get("active_eseries_r", None),
            "params.active_eseries_r",
            VALID_ESERIES,
        ),
        "active_eseries_c": _as_choice(
            merged_p.get("active_eseries_c", None),
            "params.active_eseries_c",
            VALID_ESERIES,
        ),
        "notch_hz": str(merged_p.get("notch_hz", "") or ""),
        "notch_q": _as_finite_float(merged_p.get("notch_q", 5.0), "params.notch_q", lo=0.25, hi=1e4),
        "fs_hz": _as_finite_float(merged_p["fs_hz"], "params.fs_hz", lo=1e-3, hi=1e12),
        "iir_method": _as_choice(merged_p["iir_method"], "params.iir_method", tuple(DIGITAL_METHODS)),
        "fir_taps": _as_int(merged_p["fir_taps"], "params.fir_taps", lo=3, hi=2001),
        "fir_window": _as_choice(merged_p["fir_window"], "params.fir_window", tuple(WINDOWS)),
        "kaiser_beta": _as_finite_float(merged_p["kaiser_beta"], "params.kaiser_beta", lo=0.0, hi=30.0),
    }

    raw_ui = raw.get("ui_state", {})
    if not isinstance(raw_ui, dict):
        raise ProjectFileError("Field 'ui_state' must be a JSON object.")
    merged_u = default_ui_state()
    merged_u.update(raw_ui)

    ui_state = {
        "theme": _as_choice(merged_u["theme"], "ui_state.theme", VALID_THEMES),
        "layout": _as_choice(merged_u["layout"], "ui_state.layout", VALID_LAYOUTS),
        "bode_view": _as_choice(merged_u["bode_view"], "ui_state.bode_view", VALID_BODE_VIEWS),
        "time_view": _as_choice(merged_u["time_view"], "ui_state.time_view", VALID_TIME_VIEWS),
        "show_base": _as_bool(merged_u["show_base"], "ui_state.show_base"),
        "show_s21": _as_bool(merged_u["show_s21"], "ui_state.show_s21"),
        "show_s11": _as_bool(merged_u["show_s11"], "ui_state.show_s11"),
        "lin_freq": _as_bool(merged_u["lin_freq"], "ui_state.lin_freq"),
        "show_gd": _as_bool(merged_u["show_gd"], "ui_state.show_gd"),
        "show_markers": _as_bool(merged_u["show_markers"], "ui_state.show_markers"),
        "active_chart_tab": _as_int(merged_u["active_chart_tab"], "ui_state.active_chart_tab", lo=0, hi=4),
        "active_circuit_tab": _as_int(merged_u["active_circuit_tab"], "ui_state.active_circuit_tab", lo=0, hi=3),
        "left_pane_visible": _as_bool(merged_u["left_pane_visible"], "ui_state.left_pane_visible"),
        "context_help_visible": _as_bool(merged_u["context_help_visible"], "ui_state.context_help_visible"),
    }

    return {
        "schema_version": SCHEMA_VERSION,
        "app": "FilterBench",
        "name": name.strip() or "Untitled Project",
        "notes": notes,
        "params": params,
        "ui_state": ui_state,
    }


def save_project(project: FilterProject, path: str | Path) -> Path:
    """Validate and atomically write ``project`` as formatted UTF-8 JSON."""
    dest = Path(path)
    payload = json.dumps(project.to_dict(), indent=2, ensure_ascii=False) + "\n"
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".fbench_", suffix=".tmp", dir=str(dest.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
        os.replace(tmp_name, dest)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return dest


def load_project(path: str | Path) -> FilterProject:
    """Read and validate a FilterBench project JSON file."""
    src = Path(path)
    try:
        text = src.read_text(encoding="utf-8")
    except OSError as exc:
        raise ProjectFileError(f"Could not read project file {src}: {exc}") from exc
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ProjectFileError(f"Invalid JSON in {src.name}: {exc.msg} (line {exc.lineno}).") from exc
    return FilterProject.from_dict(raw)
