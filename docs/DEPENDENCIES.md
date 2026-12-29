# FilterBench — Dependency & License Inventory

Project license: **Apache License, Version 2.0** ([LICENSE](../LICENSE) +
[NOTICE](../NOTICE)). Every dependency's license and redistribution obligation
is tracked here to keep the headless core lean and desktop releases compliant.

---

## Core Dependencies (Always Installed — Headless CLI & Engine)

| Package | Floor | License | Role |
|---|---|---|---|
| `numpy` | `>=1.26` | BSD-3-Clause | Polynomials, ABCD/MNA matrices, frequency/time-domain grids, DSP |
| `scipy` | `>=1.11` | BSD-3-Clause | Prototype poles/zeros, SOS/FIR evaluation, nonlinear optimization |
| `matplotlib` | `>=3.8` | Matplotlib (PSF-based) | Bode, Smith, Polar, P-Z/Taps, Time/Ringing plots & PDF figures |

> **Headless core guarantee:** `src/filterbench/core/` and all top-level engine
> modules (`lc*.py`, `active_cascade.py`, `spice_sim.py`, `digital.py`,
> `matching.py`, `allpass.py`, `exports.py`, `pdf_report.py`, `cli.py`) import
> **zero** GUI packages.

---

## Optional `[gui]` Extra (Desktop Workbench)

| Package | Floor | License | Role & Compliance Notes |
|---|---|---|---|
| `PySide6` | `>=6.6` | LGPL-3.0 | Qt for Python desktop GUI (`src/filterbench/ui/`). Dynamically linked without modification; frozen bundles retain dynamic Qt shared libraries to preserve LGPL-3.0 compliance. |

---

## Development & Packaging Tools (Not Shipped as Runtime Dependencies)

| Package | Floor | License | Role |
|---|---|---|---|
| `pytest` | `>=8.0` | MIT | Automated verification & oracle test suite (2,388 tests) |
| `hatchling` | `>=1.26` | Apache-2.0 | PEP 517 wheel/sdist build backend |
| `pyinstaller` | `>=6.0` | GPL-3.0 **with bootloader exception** | Standalone desktop packaging (Windows `.exe`/`.zip`, macOS `.app`/`.dmg`, Linux `.AppImage`/`.tar.gz`) |

---

## External Binaries & Third-Party Assets

- **Zero external binaries bundled:** FilterBench's linear-AC MNA SPICE verifier
  (`spice_sim.py`), ABCD cascade engine (`lc.py`), Touchstone v1 parser/writer
  (`exports.py`), and `.ftr`/`.tfr` importer (`ftr_import.py`) are 100% pure
  Python/NumPy/SciPy — no external SPICE executable or proprietary SDK is
  bundled or invoked.
- **No proprietary filter assets:** `.ftr`/`.tfr` interoperability is a
  clean-room text parser for user-owned files; no third-party libraries or
  commercial tool assets are redistributed.
- **Fonts:** Bundled Matplotlib DejaVu fonts carry their Bitstream Vera /
  DejaVu open licenses; frozen bundles ship only standard open-source runtime
  components.

---

## Provenance Rules

1. Keep the base Python package (`pip install filterbench`) strictly headless
   (`numpy`, `scipy`, `matplotlib` only).
2. Verify the license of any new package before adding it to `pyproject.toml`
   and record it in this file and `NOTICE` in the same change.
3. Official binaries and SHA-256 checksums are built strictly in public GitHub
   Actions workflows (see [CODE_SIGNING_POLICY.md](../CODE_SIGNING_POLICY.md)
   and [docs/RELEASE.md](RELEASE.md)).
