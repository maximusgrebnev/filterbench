# FilterBench — Batch CLI & Production Engineering Guide

This guide explains how to run **FilterBench** headlessly in **batch mode**, automate multi-filter synthesis and verification pipelines, enforce production quality gates, and achieve high throughput across multi-core servers and CI/CD runners.

---

## 1. Headless Execution & Runtime Environment

FilterBench's core synthesis, ABCD verification, SPICE MNA simulation, Touchstone I/O, Monte Carlo, and PDF reporting engines have **zero GUI dependencies**. For servers, Docker containers, SSH sessions, and CI pipelines:

```bash
# Install core CLI without PySide6 (minimal production image)
pip install filterbench

# Always force non-interactive Matplotlib backend in headless jobs
export MPLBACKEND=Agg

# Pin BLAS/OpenBLAS threads to 1 when fanning out across CPU workers
# (prevents thread oversubscription during parallel batch runs)
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
```

> **Performance tip:** Pass `--no-plot-file` on `filterbench design` whenever you only need verified netlists, Touchstone `.s2p`, CSV sweeps, or Monte Carlo reports. Skipping raster PNG generation reduces per-filter latency from ~300 ms to **2–15 ms** (even for 7th–11th order Elliptic Darlington ladders).

---

## 2. Shell Batch Pipelines (CSV / `xargs` / GNU `parallel`)

### 2.1 Single-Command Multi-Output Synthesis

A single `filterbench design` call can synthesize, snap to E-series, inject finite $Q_L$/$Q_C$ losses, run a seeded Monte Carlo sweep, and emit Touchstone `.s2p`, SPICE `.cir`, and CSV artifacts atomically:

```bash
filterbench design \
  --approx elliptic --type lowpass --order 7 \
  --cutoff 58e6 --rp 0.08 --rs 50 \
  --lc --r0 50 \
  --lc-q 130 --lc-q-cap 300 --lc-q-const \
  --lc-eseries E24 \
  --lc-mc 2000 --lc-mc-tol 2.0 --lc-seed 42 \
  --lc-s2p out/lpf_58m.s2p \
  --lc-spice out/lpf_58m.cir \
  --csv out/lpf_58m.csv \
  --no-plot-file
```

Every `filterbench` subcommand exits with a **non-zero exit code** if synthesis fails, a parameter violates passivity/Nyquist bounds, or an active SPICE netlist fails the 4,001-point MNA simulation gate.

### 2.2 Parallel Shell Batch Execution from a Spec Table (`specs.csv`)

Create a CSV table of filter targets (`specs.csv`):

```csv
id,approx,type,order,fc,f2,rp,rs,r0,ql,qc,eseries
lpf_58m,elliptic,lowpass,7,58e6,,0.08,50,50,130,300,E24
lpf_145m,chebyshev2,lowpass,7,145e6,,0.1,60,50,150,300,E24
bpf_742k,chebyshev1,bandpass,3,576e3,956e3,0.2,40,50,150,,E12
hpf_100m,elliptic,highpass,5,100e6,,0.1,45,50,100,250,E24
```

> **Note:** Touchstone v1.0 `.s2p` requires a single port reference resistance ($R_S = R_L$). Use odd-order Chebyshev-I prototypes (or omit `--lc-s2p`) when batch-exporting `.s2p`, because even-order equiripple Chebyshev-I ladders structurally require $R_L \neq R_S$.

Run all rows in parallel across CPU cores using `xargs -P` (macOS/Linux):

```bash
mkdir -p build/batch_out

tail -n +2 specs.csv | \
  MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  xargs -P 8 -I {} bash -c '
    IFS="," read -r id approx ftype order fc f2 rp rs r0 ql qc eser <<< "$1"
    args=(design --approx "$approx" --type "$ftype" --order "$order"
          --cutoff "$fc" --rp "$rp" --rs "$rs" --lc --r0 "$r0"
          --lc-s2p "build/batch_out/${id}.s2p"
          --lc-spice "build/batch_out/${id}.cir"
          --csv "build/batch_out/${id}.csv"
          --no-plot-file)
    [[ -n "$f2" ]]   && args+=(--cutoff2 "$f2")
    [[ -n "$ql" ]]   && args+=(--lc-q "$ql" --lc-q-const)
    [[ -n "$qc" ]]   && args+=(--lc-q-cap "$qc")
    [[ -n "$eser" ]] && args+=(--lc-eseries "$eser")
    filterbench "${args[@]}" > "build/batch_out/${id}.log" 2>&1 || {
      echo "FAIL: $id (see build/batch_out/${id}.log)" >&2
      exit 1
    }
    echo "OK:   $id"
  ' _ {}
```

### 2.3 Batch Active Op-Amp + Simulation-Verified SPICE Export

For active cascades, `--spice` automatically re-parses the emitted netlist and verifies $|H_{\text{sim}}/H_{\text{ref}} - 1| \le 10^{-10}$ across 4,001 frequency points before writing:

```bash
filterbench design \
  --approx chebyshev2 --type bandpass --asym \
  --order 3 --order-hi 5 --cutoff 1000 --cutoff2 3000 --rs 40 \
  --components --cap 10e-9 \
  --spice build/batch_out/active_3x5.cir \
  --no-plot-file
```

### 2.4 Batch Digital IIR / FIR Synthesis & Touchstone Regression

```bash
# Digital IIR batch
filterbench iir --approx elliptic --type lowpass --order 5 \
  --cutoff 8000 --fs 48000 --rp 0.3 --rs 60 --method bilinear \
  --csv build/batch_out/iir_8k.csv

# Digital FIR batch
filterbench fir --type bandpass --taps 99 --cutoff 3000 --cutoff2 9000 \
  --fs 48000 --window kaiser --beta 6.5 \
  --csv build/batch_out/fir_bp99.csv

# Automated Touchstone spot-check against VNA / golden limits
filterbench s2p build/batch_out/lpf_58m.s2p --at 10e6,58e6,70.57e6,80.83e6,129.3e6
```

---

## 3. Production Python Batch Orchestrator (`ProcessPoolExecutor`)

When synthesizing **hundreds or thousands** of filters (corner sweeps, BOM optimization, tolerance yield screening, or generating printable PDF engineering dossiers), calling FilterBench's Python API directly inside a `ProcessPoolExecutor` eliminates Python startup overhead (~10×–30× faster than spawning subprocesses) and yields structured JSON/CSV QA manifests.

```python
"""Production batch synthesizer with ABCD/passivity/Monte-Carlo QA gates and PDF dossiers."""
from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np

# Set before importing matplotlib/numpy workers
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from filterbench.eseries import round_ladder
from filterbench.exports import write_spice_netlist, write_touchstone_s2p
from filterbench.lc import ladder_s_params, with_component_q
from filterbench.lc_elliptic import stopband_lc_ladder
from filterbench.montecarlo import monte_carlo_gt
from filterbench.pdf_report import PDFReportData, export_pdf_report
from filterbench.schematic import schematic_from_lc_ladder


def run_job(job: dict) -> dict:
    out_dir = Path(job["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = job["id"]

    # 1. Exact algebraic synthesis (verified internally via ABCD)
    lad_ideal = stopband_lc_ladder(
        job["order"], job["approx"], job["ftype"],
        job["r0"], job["fc"], job["rp"], job["rs"], topology=job.get("topology", "pi"),
    )

    # 2. Real-world E-series snapping + independent Q_L / Q_C loss model
    lad_snap, snap_rep = round_ladder(
        lad_ideal, series_l=job.get("eseries_l"), series_c=job.get("eseries_c")
    )
    lad_real = with_component_q(
        lad_snap, q_coil=job.get("ql"), q_cap=job.get("qc"), freq_dependent=True
    )

    # 3. S-parameter sweep + strict passivity gate: |S11|^2 + |S21|^2 <= 1
    f = np.geomspace(job["fc"] / 12.0, job["fc"] * 10.0, 1400)
    s11_id, s21_id = ladder_s_params(lad_ideal, f)
    s11_rl, s21_rl = ladder_s_params(lad_real, f)
    max_power = float(np.max(np.abs(s11_rl) ** 2 + np.abs(s21_rl) ** 2))
    if max_power > 1.0 + 1e-9:
        raise AssertionError(f"{tag}: passivity violated ({max_power:.6f})")

    # 4. Seeded Monte Carlo tolerance analysis
    probes = np.array([0.2 * job["fc"], 0.9 * job["fc"], job["fc"], 1.3 * job["fc"], 2.0 * job["fc"]])
    mc = monte_carlo_gt(lad_real, probes, tol_pct=job.get("tol_pct", 2.0), n=job.get("mc_n", 1000), seed=42)

    # 5. Export production deliverables (.s2p, .cir, printable vector .pdf)
    s2p_path = write_touchstone_s2p(lad_real, f, out_dir / f"{tag}.s2p")
    cir_path = write_spice_netlist(lad_real, out_dir / f"{tag}.cir")

    if job.get("emit_pdf", True):
        doc = schematic_from_lc_ladder(lad_real, approx_label=job["approx"],
                                       rp_db=job["rp"], rs_db=job["rs"], badge="✓ QA Passed")
        s21_db = 20.0 * np.log10(np.maximum(np.abs(s21_rl), 1e-12))
        s11_db = 20.0 * np.log10(np.maximum(np.abs(s11_rl), 1e-12))
        ph = np.degrees(np.unwrap(np.angle(s21_rl)))
        gd = -np.gradient(np.unwrap(np.angle(s21_rl)), 2.0 * np.pi * f)
        export_pdf_report(
            PDFReportData(
                project_name=tag,
                title=f"{job['approx']} {job['ftype'].title()} N={job['order']} ({job['fc']/1e6:g} MHz)",
                domain="analog",
                verify_badge="✓ QA Passed",
                spec_summary=[("ID", tag), ("Order", str(job["order"])), ("R0", f"{job['r0']:g} Ω")],
                schematic=doc, f_hz=f, s21_db=s21_db, s11_db=s11_db,
                base_s21_db=20.0 * np.log10(np.maximum(np.abs(s21_id), 1e-12)),
                base_s11_db=20.0 * np.log10(np.maximum(np.abs(s11_id), 1e-12)),
                phase_deg=ph, group_delay_s=gd, s11_complex=s11_rl, base_s11_complex=s11_id,
                cutoff_hz=job["fc"], network_details=lad_real.describe(approx=job["approx"]),
                logs_text=mc.describe(),
            ),
            out_dir / f"{tag}_report.pdf",
        )

    il_pb_db = float(-np.min(20.0 * np.log10(np.maximum(np.abs(s21_rl[f <= 0.9 * job["fc"]]), 1e-12))))
    return {
        "id": tag,
        "status": "PASS",
        "max_power_sum": max_power,
        "passband_worst_il_db": round(il_pb_db, 4),
        "eseries_max_delta_pct": round(snap_rep.max_abs_deviation_pct, 3),
        "s2p": str(s2p_path),
        "spice": str(cir_path),
    }


def run_batch(jobs: list[dict], workers: int | None = None) -> list[dict]:
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(run_job, j): j["id"] for j in jobs}
        for fut in as_completed(futs):
            results.append(fut.result())
    return sorted(results, key=lambda r: r["id"])
```

---

## 4. Reusing Saved `.fbench.json` Workspaces in Production CI

Projects saved from the FilterBench GUI (`File → Save Project`) are schema-validated JSON files (`filterbench.project.load_project`). Commit them to Git alongside your hardware repository so every PR automatically validates specs, netlists, and PDF dossiers:

```python
from pathlib import Path
from filterbench.project import load_project

for proj_file in sorted(Path("designs").glob("*.fbench.json")):
    proj = load_project(proj_file)  # strict schema & finite-number validation
    print(f"Validated {proj.name}: {proj.params['domain']} / {proj.params['approx']} N={proj.params['order']}")
```

### Example GitHub Actions Quality-Gate Job

```yaml
name: FilterBench Hardware QA
on: [push, pull_request]
jobs:
  synthesize-and-verify:
    runs-on: ubuntu-latest
    env:
      MPLBACKEND: Agg
      OMP_NUM_THREADS: "1"
      OPENBLAS_NUM_THREADS: "1"
    steps:
      - uses: actions/checkout@v4
      - uses: astral-sh/setup-uv@v5
      - run: uv sync --group dev
      - name: Run batch synthesis & QA gates
        run: uv run python scripts/run_production_batch.py --manifest build/qa_manifest.json
      - name: Upload verified SPICE, Touchstone & PDF dossiers
        uses: actions/upload-artifact@v4
        with:
          name: filterbench-production-artifacts
          path: build/
```

---

## 5. Production Quality Checklist

| Quality Gate | FilterBench API / Flag | Recommended Threshold |
|---|---|---|
| **LC ABCD Accuracy** | `verify_butterworth` / `verify_chebyshev` / `verify_band` / `verify_stopband_band` | `< 1e-10 dB` (ideal prototype) |
| **Passive Network Passivity** | `max(|S11|^2 + |S21|^2)` across sweep | `<= 1.0 + 1e-9` |
| **Active Pole/Zero Identity** | `cascade.verify()["identity"]` | `<= 1e-10` |
| **Active SPICE Simulation** | `write_active_spice(..., n_grid=4001)` / `--spice` | `<= 1e-10` (hard refusal on failure) |
| **E-Series Part Sensitivity** | `round_ladder(..., series_l=..., series_c=...)` | Verify `passband_max_delta_db` within spec |
| **Manufacturing Yield** | `monte_carlo_gt(..., tol_pct=2.0, n=2000, seed=42)` | Check 5th/95th percentile IL & rejection |
| **Reproducibility** | Pin `--lc-seed`, commit `.fbench.json` & CLI logs | Deterministic outputs across runs |
| **Throughput Scaling** | `OMP_NUM_THREADS=1` + `ProcessPoolExecutor` + `--no-plot-file` | Linear scaling across physical CPU cores |

For the full 6-layer verification methodology, independent physics/SPICE MNA oracles, and post-change contributor proof checklist, see [docs/VALIDATION_AND_PROOF.md](VALIDATION_AND_PROOF.md) and [AGENTS.md](../AGENTS.md).
