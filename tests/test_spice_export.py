"""Verification suite for the linear-AC SPICE simulator and the active-stage
SPICE export.

Three layers, each pinned against something independent:

1. **Simulator anchors** — hand-computed circuits (divider, RC/RLC closed
   forms, E/G/I conventions, singular and unsupported refusals).  The
   current-direction conventions themselves are cited in ``spice_sim``'s
   docstring (ngspice manual §4.1/§4.2.1); these tests pin the
   implementation to them.
2. **Active export** — every stage type and every gain-stage mode is
   written, re-parsed, simulated, and compared against the cascade
   transfer function (never shipped unverified), plus the tamper check: a
   1%-perturbed resistor must fail loudly.
3. **LC retro-verification** — the pre-existing passive writer's netlists
   through the same engine (independent family: tanks, composite arms).
4. **CLI pins** — ``--spice`` writes + verifies (rc 0); ``--lc``/``--st``
   refusals (rc 2).
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from filterbench.spice_sim import (SpiceParseError, SpiceSingularError,
                                 SpiceVerificationError, parse_spice_netlist)

TOL = 1e-12   # simulator-vs-closed-form tolerance (measured worst ~3e-15)


# ---------------------------------------------------------------------------
# 1. simulator anchors — hand-computed circuits
# ---------------------------------------------------------------------------

def _h(text: str, out: str, freqs):
    """Simulate *text*, return the phasor array at node *out*."""
    return parse_spice_netlist(text).ac(freqs)[out]


def test_divider_exact():
    v = _h("V1 in 0 AC 1\nR1 in m 1k\nR2 m 0 1k\n", "m", [1e3])
    assert v[0] == pytest.approx(0.5, abs=TOL)


def test_current_source_sign_convention():
    """ngspice manual §4.1: positive current flows OUT of n+ through the
    source into n-.  I1 1 0 1mA into 1k => V(1) = -1 V (the source pulls
    current out of node 1, the resistor must sink it from ground)."""
    v = _h("I1 1 0 AC 1m\nR1 1 0 1k\n", "1", [1e3])
    assert v[0] == pytest.approx(-1.0, abs=TOL)


def test_e_source_gains():
    v = _h("V1 in 0 AC 1\nE1 o 0 in 0 5\n", "o", [1e3])
    assert v[0] == pytest.approx(5.0, abs=TOL)
    v = _h("V1 in 0 AC 1\nE1 o 0 in 0 -2.5\n", "o", [1e3])
    assert v[0] == pytest.approx(-2.5, abs=TOL)


def test_e_source_ac_short_when_no_ac_value():
    """A V source with only a DC clause contributes zero in .ac (AC
    short) — node `in` is grounded for the sweep."""
    v = _h("V1 in 0 DC 5\nR1 in m 1k\nR2 m 0 1k\n", "m", [1e3])
    assert abs(v[0]) < TOL


def test_e_source_phase_clause():
    """AC 1 90 => phasor 1·e^{j90°} = j."""
    v = _h("V1 in 0 AC 1 90\nR1 in m 1k\nR2 m 0 1k\n", "m", [1e3])
    assert v[0] == pytest.approx(0.5j, abs=TOL)


def test_g_plus_e_inverting():
    """G+E inverting block: gm=1/1k into 10k => -10x (the export's
    inverting-gain primitive)."""
    v = _h("V1 in 0 AC 1\nG1 s 0 in 0 1m\nR1 s 0 10k\nE1 o 0 s 0 1\n",
           "o", [1e3])
    assert v[0] == pytest.approx(-10.0, abs=TOL)


def test_g_plus_e_summer():
    """Two G inputs into one resistor: V(o) = -Rf·(V1/Ra + V2/Rb);
    gm = 100u (=1/10k), Rf = 10k => -(V1 + V2) = -3."""
    v = _h("V1 a 0 AC 1\nV2 b 0 AC 2\nG1 m 0 a 0 100u\nG2 m 0 b 0 100u\n"
           "R1 m 0 10k\nE1 o 0 m 0 1\n", "o", [1e3])
    assert v[0] == pytest.approx(-3.0, abs=TOL)


def test_g_source_sign_convention():
    """ngspice manual §4.2.1: G current flows n+ -> n- through the source.
    G1 s 0 in 0 1m with s floating into R: V(s) = -gm·R·V(in)."""
    v = _h("V1 in 0 AC 1\nG1 s 0 in 0 1m\nR1 s 0 2k\n", "s", [1e3])
    assert v[0] == pytest.approx(-2.0, abs=TOL)


def test_rc_lowpass_closed_form():
    R, C = 1e3, 100e-9
    fc = 1.0 / (2 * math.pi * R * C)
    f = np.geomspace(fc / 100, fc * 100, 200)
    v = _h(f"V1 in 0 AC 1\nR1 in m {R}\nC1 m 0 {C}\n", "m", f)
    s = 1j * 2 * np.pi * f
    ref = 1.0 / (1j * 2 * np.pi * f * R * C + 1.0)
    np.testing.assert_allclose(v / ref, 1.0, rtol=TOL)
    # -3 dB and -45° exactly at fc
    at_fc = _h(f"V1 in 0 AC 1\nR1 in m {R}\nC1 m 0 {C}\n", "m", [fc])
    assert abs(at_fc[0]) == pytest.approx(1 / math.sqrt(2), abs=TOL)
    assert np.angle(at_fc[0]) == pytest.approx(-math.pi / 4, abs=TOL)


def test_rc_highpass_closed_form():
    R, C = 1e3, 100e-9
    fc = 1.0 / (2 * math.pi * R * C)
    f = np.geomspace(fc / 100, fc * 100, 200)
    v = _h(f"V1 in 0 AC 1\nC1 in m {C}\nR1 m 0 {R}\n", "m", f)
    s = 1j * 2 * np.pi * f
    ref = (s * R * C) / (1 + s * R * C)
    np.testing.assert_allclose(v / ref, 1.0, rtol=TOL)


def test_rlc_lowpass_closed_form():
    """Series R-L, output across C: H = 1/(s²LC + sL/R + 1)."""
    L, C, R = 1e-3, 100e-9, 100.0
    f = np.geomspace(1e3, 1e6, 200)
    s = 1j * 2 * np.pi * f
    v = _h(f"V1 in 0 AC 1\nR1 in n1 {R}\nL1 n1 n2 {L}\nC1 n2 0 {C}\n",
           "n2", f)
    ref = 1.0 / (s**2 * L * C + s * L / R + 1.0)
    np.testing.assert_allclose(v / ref, 1.0, rtol=TOL)


def test_singular_parallel_voltage_sources():
    """Two ideal V sources of different values in parallel: ill-posed,
    refused with the frequency named — never a pseudo-inverse."""
    with pytest.raises(SpiceSingularError, match="singular"):
        _h("V1 1 0 AC 1\nV2 1 0 AC 2\n", "1", [1e3])


def test_unsupported_devices_and_directives_refused():
    bad = [
        ("Q1 d g s 0 MOD\n", "semiconductor (Q)"),
        ("J1 d g s 0 MOD\n", "JFET (J)"),
        ("X1 a 0 sub\n", "subcircuit (X)"),
        ("F1 o 0 v1 0 2\n", "CCC (F)"),
        ("H1 o 0 v1 2\n", "VCCS (H)"),
        ("B1 o 0 I=V(in)\n", "behavioral (B)"),
        (".tran 1m\n", ".tran"),
        (".dc V1 0 5 0.1\n", ".dc"),
        (".options temp=27\n", ".options"),
        (".model NMOD N(NPN)\n", ".model"),
        (".measure ac vm(o) find=1\n", ".measure"),
        (".ac oct 10 1 1k\n", ".ac oct"),
    ]
    for line, why in bad:
        with pytest.raises(SpiceParseError, match="not supported"):
            parse_spice_netlist("V1 in 0 AC 1\n" + line)


def test_malformed_element_lines_refused():
    bad = [
        "R1 in 0\n",              # missing value
        "R1 in 0 1k 2k\n",        # extra token
        "E1 o 0 in 0\n",          # missing gain
        "G1 s 0 in 0\n",          # missing gm
        "C1 in 0\n",              # missing value
        "R1 in 0 1kx\n",          # not a number
        "R1 in 0 {x}\n",          # brace/behavioral spelling
        "E1 o 0 in 0 VALUE={2}\n",
    ]
    for line in bad:
        with pytest.raises(SpiceParseError):
            parse_spice_netlist("V1 in 0 AC 1\n" + line)


def test_degenerate_values_refused():
    for line in ("R1 in 0 0\n",        # short
                 "C1 in 0 0\n",        # zero cap
                 "C1 in 0 -1n\n",      # negative cap
                 "L1 in 0 0\n"):       # zero inductance
        with pytest.raises(SpiceParseError):
            parse_spice_netlist("V1 in 0 AC 1\n" + line)


def test_engineering_suffixes():
    circ = parse_spice_netlist(
        "R1 a 0 1MEG\nR2 a 0 4.7k\nR3 a 0 10\nR4 a 0 2.2e-3\n"
        "C1 a 0 100n\nC2 a 0 4.7u\nL1 a 0 1m\nR5 a 0 1f\n")
    vals = [d.params[0] for d in circ.devices]
    want = [1e6, 4.7e3, 10.0, 2.2e-3, 100e-9, 4.7e-6, 1e-3, 1e-15]
    np.testing.assert_allclose(vals, want, rtol=1e-15)
    # a malformed suffix is refused, never mis-read
    with pytest.raises(SpiceParseError):
        parse_spice_netlist("V1 in 0 AC 1\nR6 a 0 3MEG3\n")


def test_meg_is_mega_not_milli():
    """The classic SPICE trap: bare M is milli, MEG is mega."""
    circ = parse_spice_netlist("R1 a 0 1M\nR2 a 0 1MEG\n")
    vals = sorted(d.params[0] for d in circ.devices)
    assert vals == [1e-3, 1e6]


def test_ac_sweep_parsing_and_grids():
    circ = parse_spice_netlist(
        "V1 in 0 AC 1\nR1 in 0 1k\n.ac dec 10 100 100k\n"
        ".print ac vm(0)\n.end\nR2 garbage after end\n")
    assert circ.ac_sweep == ("dec", 10, 100.0, 100e3)   # suffixed f2 parsed
    f = circ.sweep_freqs()
    # FilterBench convention: endpoint-inclusive, npts = points/decade·decades
    assert len(f) == 30
    assert f[0] == 100.0
    assert f[-1] == pytest.approx(1e5)
    assert len(circ.devices) == 2          # .end stops parsing
    circ_lin = parse_spice_netlist(
        "V1 in 0 AC 1\nR1 in 0 1k\n.ac lin 5 100 200\n")
    np.testing.assert_allclose(circ_lin.sweep_freqs(),
                               [100.0, 125.0, 150.0, 175.0, 200.0])


def test_bad_ac_lines_refused():
    for line in (".ac dec 0 100 1k\n",     # points < 1
                 ".ac dec 10 1k 100\n",    # f2 <= f1
                 ".ac dec 10 0 1k\n",      # f1 <= 0
                 ".ac dec 10 100\n",       # missing f2
                 ".ac oct 10 1 1k\n"):     # unsupported kind
        with pytest.raises(SpiceParseError):
            parse_spice_netlist("V1 in 0 AC 1\n" + line + "\n")
    with pytest.raises(SpiceParseError, match="duplicate"):
        parse_spice_netlist("V1 in 0 AC 1\n.ac dec 10 100 1k\n"
                            ".ac dec 10 100 1k\n")


def test_invalid_sweep_frequencies_refused():
    circ = parse_spice_netlist("V1 in 0 AC 1\nR1 in m 1k\nR2 m 0 1k\n")
    for bad in ([0.0], [-1.0], [1e3, np.nan], [np.inf], []):
        with pytest.raises(ValueError):
            circ.ac(bad)


def test_case_insensitivity_and_comments():
    circ = parse_spice_netlist(
        "* leading comment\n$ dollar comment\n"
        "v1 IN 0 ac 1\nR1 in M 1K\n.END\n")
    assert circ.nodes["in"] == 1 and circ.nodes["m"] == 2
    assert len(circ.devices) == 2
    assert parse_spice_netlist("").devices == []


def test_summary_reports_shape():
    circ = parse_spice_netlist("V1 in 0 AC 1\nR1 in 0 1k\n.ac dec 10 1 1k\n")
    s = circ.summary()
    assert "1 node(s)" in s and "R=1, V=1" in s and ".ac dec" in s


# ---------------------------------------------------------------------------
# 2. active-stage export — every stage type, every gain mode, tamper checks
# ---------------------------------------------------------------------------

from filterbench.active_cascade import (ActiveCascade, GainStage,
                                      active_cascade)
from filterbench.core import (Approximation, FilterSpec, FilterType,
                            design_prototype)
from filterbench.exports import (active_spice_netlist, verify_active_spice,
                               write_active_spice)
from filterbench.topology import sallen_key_lp


def _cascade(**kw):
    """Build a verified active cascade straight from FilterSpec kwargs."""
    proto = design_prototype(FilterSpec(**kw))
    return active_cascade(proto.poles, proto.zeros, proto.gain, cap=10e-9)


# (name, builder kwargs, gain-stage mode expected, stage types present)
DESIGNS = [
    ("bw_asym_3_5",
     dict(approx=Approximation.BUTTERWORTH, ftype=FilterType.BANDPASS,
          order=3, order_hi=5, cutoff_hz=1e3, cutoff2_hz=3e3, rs_db=40.0,
          asymmetric=True),
     "inverting", {"FirstOrderHP", "SallenKeyHP", "MFBBP", "SallenKeyLP",
                   "GainStage"}),
    ("cheb2_asym_3_3",
     dict(approx=Approximation.CHEBYSHEV2, ftype=FilterType.BANDPASS,
          order=3, order_hi=3, cutoff_hz=1e3, cutoff2_hz=3e3, rs_db=40.0,
          asymmetric=True),
     "divider", {"FirstOrderHP", "NotchSection", "FirstOrderRC", "GainStage"}),
    ("elliptic_asym_3_5",
     dict(approx=Approximation.ELLIPTIC, ftype=FilterType.BANDPASS,
          order=3, order_hi=5, cutoff_hz=1e3, cutoff2_hz=3e3, rs_db=40.0,
          asymmetric=True),
     "inverting", {"FirstOrderHP", "NotchSection", "FirstOrderRC",
                   "GainStage"}),
    ("bw_lp5",
     dict(approx=Approximation.BUTTERWORTH, ftype=FilterType.LOWPASS,
          order=5, cutoff_hz=1e3),
     "divider", {"SallenKeyLP", "FirstOrderRC", "GainStage"}),
    ("bw_hp5",
     dict(approx=Approximation.BUTTERWORTH, ftype=FilterType.HIGHPASS,
          order=5, cutoff_hz=1e3),
     "divider", {"FirstOrderHP", "SallenKeyHP", "GainStage"}),
    ("bessel_lp4",
     dict(approx=Approximation.BESSEL, ftype=FilterType.LOWPASS,
          order=4, cutoff_hz=1e3),
     "divider", {"SallenKeyLP", "GainStage"}),
    ("bw_bp_1_1",
     dict(approx=Approximation.BUTTERWORTH, ftype=FilterType.BANDPASS,
          order=1, order_hi=1, cutoff_hz=1e3, cutoff2_hz=3e3,
          asymmetric=True),
     "noninverting", {"FirstOrderHP", "FirstOrderRC", "GainStage"}),
    ("bw_asym_5_5",   # band-mapped prototype: 4 complex pairs + 2 real
     dict(approx=Approximation.BUTTERWORTH, ftype=FilterType.BANDPASS,
          order=5, order_hi=5, cutoff_hz=1e3, cutoff2_hz=3e3,
          asymmetric=True),
     "inverting", {"FirstOrderHP", "SallenKeyHP", "MFBBP", "SallenKeyLP",
                   "GainStage"}),
]


@pytest.mark.parametrize("name,kw,mode,stage_types", DESIGNS,
                         ids=[d[0] for d in DESIGNS])
def test_active_export_verifies(name, kw, mode, stage_types):
    """Write -> re-parse -> simulate -> compare: every design's netlist
    must reproduce the cascade transfer to within tol (measured worst
    ~1e-12 near notch edges; tol carries two decades of margin)."""
    casc = _cascade(**kw)
    if mode is not None:
        assert casc.stages[-1].mode == mode
    present = {type(s).__name__ for s in casc.stages}
    assert stage_types <= present
    text = active_spice_netlist(casc)
    m = verify_active_spice(casc, text, n_grid=401)
    assert m["deviation"] <= 1e-10
    assert m["n_grid"] > 100
    # every stage got its describe() comment, and the file is well-formed
    n_stage_comments = sum(1 for ln in text.splitlines()
                           if ln.startswith("* stage "))
    assert n_stage_comments == len(casc.stages)
    circ = parse_spice_netlist(text)
    assert circ.ac_sweep is not None
    kinds = {d.kind for d in circ.devices}
    assert kinds <= {"R", "C", "V", "E", "G"}
    names = [d.name for d in circ.devices]
    assert len(names) == len(set(names))          # unique device names


def test_write_active_spice_roundtrip(tmp_path):
    casc = _cascade(approx=Approximation.BUTTERWORTH,
                    ftype=FilterType.LOWPASS, order=3, cutoff_hz=1e3)
    p = tmp_path / "out.cir"
    m = write_active_spice(casc, p, n_grid=401)
    assert m["verified"] and m["deviation"] <= 1e-10
    assert m["path"] == p and p.exists()
    # the file on disk is exactly what the pure emitter produced
    assert p.read_text() == active_spice_netlist(casc)


def test_write_active_spice_unverified(tmp_path):
    casc = _cascade(approx=Approximation.BUTTERWORTH,
                    ftype=FilterType.LOWPASS, order=3, cutoff_hz=1e3)
    p = tmp_path / "raw.cir"
    m = write_active_spice(casc, p, verify=False)
    assert not m["verified"] and m["deviation"] is None
    assert "VS in 0 AC 1" in p.read_text()


def test_tampered_resistor_fails_verification():
    """The verification is a measurement: a 1% perturbation of one summer
    resistor must move the response far beyond tol and raise."""
    casc = _cascade(approx=Approximation.CHEBYSHEV2,
                    ftype=FilterType.BANDPASS, order=3, order_hi=3,
                    cutoff_hz=1e3, cutoff2_hz=3e3, rs_db=40.0,
                    asymmetric=True)
    text = active_spice_netlist(casc)
    lines = text.splitlines()
    hit = False
    for i, ln in enumerate(lines):
        t = ln.split()
        if t and t[0] == "Rf2":                 # notch summer feedback
            from filterbench.spice_sim import _parse_value
            val = _parse_value(t[-1], "R", 0)
            lines[i] = " ".join(t[:-1] + [f"{val * 1.01:.17e}"])
            hit = True
            break
    assert hit, "Rf2 not found in the netlist — emitter naming changed"
    with pytest.raises(SpiceVerificationError, match="refusing to ship"):
        verify_active_spice(casc, "\n".join(lines) + "\n", n_grid=401)


def test_verify_rejects_foreign_netlist():
    """A netlist without the in/vout contract is not an active export."""
    casc = _cascade(approx=Approximation.BUTTERWORTH,
                    ftype=FilterType.LOWPASS, order=3, cutoff_hz=1e3)
    with pytest.raises(SpiceVerificationError, match="not a FilterBench"):
        verify_active_spice(casc, "V1 a 0 AC 1\nR1 a 0 1k\n", n_grid=64)


def _mini_cascade(stage, g):
    """A one-stage-plus-gain cascade for pinning a single gain mode."""
    gs = GainStage(**g)
    poles = np.array([-2e3 + 1e3j, -2e3 - 1e3j]) if stage is not None \
        else np.array([-1e3])
    zeros = np.array([])
    stages = [stage, gs] if stage is not None else [gs]
    return ActiveCascade(stages=stages, poles=poles, zeros=zeros,
                         gain=float(gs.g), cap=10e-9)


@pytest.mark.parametrize("gdict", [
    dict(mode="inverting", g=-25.0, Rin=4e3, Rf=100e3),
    dict(mode="noninverting", g=10.0, Rg=10e3, Rf=90e3),
    dict(mode="noninverting", g=1.0, Rg=10e3, Rf=0.0),
    dict(mode="divider", g=0.25, Rg=30e3, Rg2=10e3),
])
def test_gain_stage_modes_export_exactly(gdict):
    """Each gain mode's emitter is pinned on its own: the simulated
    constant gain must equal the *hardware* formula (-Rf/Rin,
    Rg2/(Rg+Rg2), 1+Rf/Rg), not the derived g attribute."""
    if gdict["mode"] == "inverting":
        assert gdict["g"] == -gdict["Rf"] / gdict["Rin"]
    elif gdict["mode"] == "divider":
        assert gdict["g"] == pytest.approx(
            gdict["Rg2"] / (gdict["Rg"] + gdict["Rg2"]))
    else:
        assert gdict["g"] == pytest.approx(1.0 + gdict["Rf"] / gdict["Rg"])
    casc = _mini_cascade(None, gdict)
    m = verify_active_spice(casc, active_spice_netlist(casc), n_grid=64)
    assert m["deviation"] <= 1e-10


def test_sallen_key_lp_stage_export():
    """A bare SK-LP + gain cascade: pins the SK emitter connectivity
    (C1 A->Vout feedback, E at K) independently of the big cascades."""
    sk = sallen_key_lp(2 * np.pi * 1e3, 0.707, C=10e-9)
    casc = _mini_cascade(sk, dict(mode="noninverting", g=2.0,
                                  Rg=10e3, Rf=10e3))
    m = verify_active_spice(casc, active_spice_netlist(casc), n_grid=201)
    assert m["deviation"] <= 1e-10


def test_passive_chain_is_buffered():
    """Adjacent passive stages must not load each other.

    Two CR-HPs and an RC-LP in one cascade: the exporter places a unity
    buffer behind every passive stage, so the simulated chain must equal
    the verified product.  The raw (unbuffered) chain — written here by
    hand — must deviate loudly: that measurement is *why* the buffers
    exist (the engine's product contract assumes ideal inter-stage
    drive)."""
    from filterbench.active_cascade import (ActiveCascade, FirstOrderHP,
                                          first_order_hp, first_order_rc,
                                          gain_stage)
    s1 = first_order_hp(2 * np.pi * 900, C=10e-9)
    s2 = first_order_hp(2 * np.pi * 1100, C=10e-9)
    s3 = first_order_rc(2 * np.pi * 3000, C=10e-9)
    gs = gain_stage(1.0)
    casc = ActiveCascade(
        stages=[s1, s2, s3, gs],
        poles=np.array([-2j * np.pi * 900, 2j * np.pi * 900,
                        -2j * np.pi * 1100, 2j * np.pi * 1100,
                        -2j * np.pi * 3000, 2j * np.pi * 3000]),
        zeros=np.array([0, 0]), gain=1.0, cap=10e-9)
    # buffered export: matches the product
    m = verify_active_spice(casc, active_spice_netlist(casc), n_grid=401)
    assert m["deviation"] <= 1e-10
    # raw chain (no buffers): the loading deviation must be large
    raw = ("* raw unbuffered chain — for the loading demo\n"
           "VS in 0 AC 1\n"
           f"C1 in n1 {s1.C:.17g}\nR1 n1 0 {s1.R:.17g}\n"
           f"C2 n1 n2 {s2.C:.17g}\nR2 n2 0 {s2.R:.17g}\n"
           f"R3 n2 n3 {s3.R:.17g}\nC3 n3 0 {s3.C:.17g}\n"
           "E1 vout 0 n3 0 1\n")
    circ = parse_spice_netlist(raw)
    f = np.logspace(np.log10(50.0), np.log10(2e4), 401)
    res = circ.ac(f)
    h_sim = res["vout"] / res["in"]
    h_ref = casc.transfer(1j * 2 * np.pi * f)
    peak = float(np.abs(h_ref).max())
    mask = np.abs(h_ref) < 1e-6 * peak
    idx = np.nonzero(~mask)[0]
    dev_raw = float(np.max(np.abs(h_sim[idx] / h_ref[idx] - 1.0)))
    assert dev_raw > 1e-2, (
        f"raw chain deviation {dev_raw:.3e} — expected large loading "
        "error; if this fails, the loading demo no longer demonstrates "
        "why the buffers exist")


def test_mfb_slot_exports_tow_thomas_block():
    """The MFB band-pass slot carries the disclosed Tow-Thomas equivalent:
    three E op-amps and G inputs inside that stage, and the stage comment
    says so."""
    casc = _cascade(approx=Approximation.BUTTERWORTH,
                    ftype=FilterType.BANDPASS, order=3, order_hi=5,
                    cutoff_hz=1e3, cutoff2_hz=3e3, rs_db=40.0,
                    asymmetric=True)
    k = next(i for i, s in enumerate(casc.stages, start=1)
             if type(s).__name__ == "MFBBP")
    text = active_spice_netlist(casc)
    lines = text.splitlines()
    stage_cmt = [ln for ln in lines if ln.startswith(f"* stage {k}:")]
    assert stage_cmt and "Tow-Thomas" in stage_cmt[0]
    # the TT block's devices for stage k are present (A1/A2/A3 amps)
    for suffix in (f"Et1{k}", f"Et2{k}", f"Et3{k}",
                   f"Gt1{k}", f"Gt4{k}", f"Gt5{k}"):
        assert any(ln.split() and ln.split()[0] == suffix for ln in lines)
    # and it verifies (the equivalence holds in simulation, not just on
    # paper)
    m = verify_active_spice(casc, text, n_grid=401)
    assert m["deviation"] <= 1e-10


# ---------------------------------------------------------------------------
# 3. LC retro-verification — the passive family through the same engine
# ---------------------------------------------------------------------------

from filterbench.exports import write_spice_netlist
from filterbench.lc import lc_highpass, lc_lowpass, ladder_transfer
from filterbench.lc_band import band_transform


def _simulate_ladder_netlist(lad, text):
    """Simulate a written LC netlist; return (f, h_sim, h_ref, mask)."""
    circ = parse_spice_netlist(text)
    load_node = None
    for ln in text.splitlines():
        t = ln.split()
        if t and t[0].upper().startswith("RL"):
            load_node = t[1]
    assert load_node is not None
    f = np.logspace(np.log10(lad.cutoff_hz * 0.01),
                    np.log10(lad.cutoff_hz * 100.0), 401)
    res = circ.ac(f)
    h_sim = res[load_node] / res["in"]
    h_ref = np.asarray(ladder_transfer(lad, 1j * 2 * np.pi * f))
    finite = np.isfinite(h_ref)
    peak = float(np.abs(h_ref[finite]).max()) if finite.any() else 1.0
    mask = (~finite) | (np.abs(h_ref) < 1e-9 * peak) | ~np.isfinite(h_sim)
    return f, h_sim, h_ref, mask


def _lc_ladders():
    r0, f1, f2 = 50.0, 1e3, 3e3
    proto = lc_lowpass(2, r0, 1.0 / (2 * math.pi))
    return {
        "lp5": lc_lowpass(5, r0, f1),
        "hp5": lc_highpass(5, r0, f1),
        "bp4": band_transform(proto, f1, f2, "bandpass"),
        "bs4": band_transform(proto, f1, f2, "bandstop"),
    }


@pytest.mark.parametrize("tag", ["lp5", "hp5", "bp4", "bs4"])
def test_lc_netlists_simulate_exactly(tag, tmp_path):
    """The pre-existing passive writer's netlists, at full precision,
    simulate back to the ABCD transfer to machine accuracy — tanks and
    composite arms included."""
    lad = _lc_ladders()[tag]
    p = tmp_path / f"{tag}.cir"
    write_spice_netlist(lad, p, sig=17)
    _, h_sim, h_ref, mask = _simulate_ladder_netlist(lad, p.read_text())
    idx = np.nonzero(~mask)[0]
    dev = float(np.max(np.abs(h_sim[idx] / h_ref[idx] - 1.0)))
    assert dev <= 1e-12          # measured worst ~3e-14


def test_lc_netlist_default_precision_is_readable_and_simulatable(tmp_path):
    """The default 6-digit formatting (pinned for test_exports.py) still
    produces a valid, simulatable netlist — its deviation from the
    full-precision transfer is the formatting rounding, bounded here."""
    lad = _lc_ladders()["bs4"]
    p = tmp_path / "bs6.cir"
    write_spice_netlist(lad, p)          # sig defaults to 6
    _, h_sim, h_ref, mask = _simulate_ladder_netlist(lad, p.read_text())
    idx = np.nonzero(~mask)[0]
    dev = float(np.max(np.abs(h_sim[idx] / h_ref[idx] - 1.0)))
    assert dev < 1e-3           # measured ~1.6e-4 (6-digit rounding)


# ---------------------------------------------------------------------------
# 4. CLI pins
# ---------------------------------------------------------------------------

def test_cli_spice_writes_and_verifies(tmp_path, capsys):
    from filterbench.cli import main
    p = tmp_path / "out.cir"
    rc = main(["design", "--approx", "chebyshev2", "--type", "bandpass",
               "--asym", "--order", "3", "--order-hi", "3", "--cutoff",
               "1000", "--cutoff2", "3000", "--rs", "40", "--spice", str(p)])
    out = capsys.readouterr().out
    assert rc == 0
    text = p.read_text()
    assert "VS in 0 AC 1" in text
    assert text.rstrip().endswith(".end")
    assert "vout" in text
    assert "wrote SPICE netlist" in out
    assert "verified by simulation" in out


def test_cli_spice_with_components(tmp_path, capsys):
    from filterbench.cli import main
    p = tmp_path / "both.cir"
    rc = main(["design", "--approx", "butterworth", "--type", "bandpass",
               "--asym", "--order", "3", "--order-hi", "5", "--cutoff",
               "1000", "--cutoff2", "3000", "--rs", "40", "--components",
               "--spice", str(p)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "stages (active cascade" in out      # --components output
    assert "wrote SPICE netlist" in out         # --spice output


def test_cli_spice_refuses_lc(capsys):
    from filterbench.cli import main
    rc = main(["design", "--approx", "butterworth", "--type", "lowpass",
               "--order", "4", "--cutoff", "1000", "--lc", "--spice",
               "x.cir"])
    assert rc == 2
    assert "pick one export path" in capsys.readouterr().err


def test_cli_spice_refuses_st(capsys):
    from filterbench.cli import main
    rc = main(["design", "--approx", "butterworth", "--type", "lowpass",
               "--order", "4", "--cutoff", "1000", "--lc", "--st", "load",
               "--spice", "x.cir"])
    assert rc == 2
    assert "pick one export path" in capsys.readouterr().err