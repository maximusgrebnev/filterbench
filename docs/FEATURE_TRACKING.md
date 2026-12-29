# FilterBench Feature Tracking & Engineering Verification Log

**Scope:** Shipped capability matrix, realizability theorems, and chronological
verification log for **FilterBench** — an open-source, verification-first
multi-domain filter synthesis and analysis suite grounded in classical
network-synthesis literature (Zverev, Darlington, Fujisawa, Orchard, Papoulis,
Williams & Taylor, Raut & Swamy, and Oppenheim & Schafer).
*(For the forward release plan `v0.2` → `v1.0`, see [ROADMAP.md](ROADMAP.md).)*

**Initial baseline:** 252 tests green; commits `bbefe6e` → `4568535` → `60bfe1d` →
`fbd6372` → `b2eb958`.

---

## 1. Target Engineering Domains

| Domain | Scope (one line) |
|--------|------------------|
| Guided & Automated Synthesis | Auto-order synthesis, parameter constraints, band-edge specifications, manual transmission-zero placement |
| Filter Approximations | Butterworth, Chebyshev I/II, Elliptic (Cauer), Bessel, Legendre (Papoulis Class L), Inverse Legendre, Gaussian, transitional, linear-phase/equiripple-delay, custom responses, raised/root-raised cosine, matched & delay filters, asymmetrical bandpass, multi-band |
| Analysis & Visualization | Transfer-function polynomials (continuous/discrete), pole-zero maps, Smith & polar charts, Bode magnitude/phase/group-delay, time-domain step/impulse/ringing, interactive cursor tracking, vector schematics & BOM |
| Delay Equalizers | All-pass pole-zero sections (1st/2nd order), automated group-delay flatness optimization |
| Real-World Parts & Tolerances | IEC 60063 E-series (`E6`–`E96`) snapping, finite coil/capacitor Q, parasitics (`DCR`/`SRF`/`ESL`), sensitivity & Monte Carlo yield |
| Lumped Impedance Matching | L / Pi / T lumped matching networks with Smith trajectory & return-loss verification |
| Passive LC Ladders | Doubly- and singly-terminated LC ladders (LP/HP/BP/BS), Cauer/Darlington/Fujisawa resonant-arm extraction, coupled-resonator BP, balanced differential mode, Norton / star-delta (π↔T) / splitting / scaling transforms, discrete-fit optimization, Touchstone `.s2p` & SPICE export |
| Active Op-Amp Filters | Sallen-Key, MFB, Tow-Thomas, Akerberg-Mossberg, State-Variable (SVF), Twin-T notch, 1st-order RC/CR, Gain stages, notch summers, sensitivity/Monte Carlo, MNA-verified SPICE netlist export |
| Digital Filters | IIR s-to-z transforms (bilinear w/ prewarping, impulse-invariant, step-invariant, matched-z), FIR windowed-sinc & equiripple optimization, pulse-shaping (RRC/RC), finite-precision analysis, C code export |
| Out-of-Scope Domains | Full-wave 3D EM/planar layout solvers, proprietary fab/component-vendor ecosystems, and IC switched-capacitor layout |

**Design focus.** FilterBench concentrates on (a) a mathematically verified
approximation and network-synthesis core, (b) realizable passive LC, active
op-amp, matching, and digital realizations with real-world Q/parasitics/tolerance
analysis, and (c) self-verifying exports (ABCD, Touchstone, and linear-AC MNA
SPICE verification).

---

## 2. Capability Matrix & Verification Status

Legend: ✅ done & verified · 🟡 partial · ⬜ planned · ⛔ out of scope (deliberate)

### 2.1 Approximations

| Capability | FilterBench status |
|---|---|
| Butterworth LP/HP/BP/BS | ✅ all 4 responses, exact −3.01 dB at cutoff, scipy-verified |
| Chebyshev I | ✅ equiripple passband, scipy-verified |
| Chebyshev II | ✅ −Rs band-edge convention (scipy), finite jω zeros, verified |
| Elliptic | ✅ −Rp passband edge, Landen/jac-sn port, scipy-verified |
| Bessel | ✅ delay-normalized shape, −3 dB at cutoff (scipy `besselap(norm='mag')`), flat-delay tests |
| Legendre | ✅ done (e60ec4f — Papoulis "L-optimal" / Monotonic Class L: Bond's integral construction, 17-digit n=3 anchor, L_n(1)=1 ⇒ −3 dB exactly at cutoff, monotone passband, steeper than Butterworth, less delay at the edge than Cheb I; doubly-terminated Darlington LC ladders + singly-terminated Cauer-I ladders ≤ 25 verified) |
| Inverse Legendre | ⬜ deferred — requires complex stopband zeros, unrealizable with ideal lossless L/C ladders (active/digital only).  Not shipped without verified synthesis |
| Gaussian | ✅ done (e60ec4f — poles = LHP sqrt-roots of truncated Maclaurin e^{−x} ("1/√Maclaurin, LHP poles only"); \|H\|² = e^{−w²}+O(w^{2n+2}); −3 dB rescaled to cutoff (→√ln2); HF asymptote n! = Butterworth rate; gentlest roll-off; bounded step ring asserted honestly; doubly-terminated Darlington LC ladders + singly-terminated Cauer-I ladders ≤ 19 verified) |
| Transitional / hourglass | ⬜ missing (deferred — niche) |
| Linear-phase w/ equiripple group delay (delay filters) | ⬜ missing (Tier 2/3) |
| Custom filters (user S-transform / mag-freq / G-values) | ⬜ missing (designer-facing; Tier 3+) |
| Raised cosine / root-raised cosine | ⬜ missing (Tier 3 — closed-form, cheap) |
| Matched / delay FIR | ⬜ missing (Tier 3) |
| Asymmetrical bandpass (direct characteristic eq.) | 🟡 LP·HP cascade ✅ (ef1f61f + 97bfcf6 + 1c763b3 — `--asym`: order = LP leg, `--order-hi` = HP leg across **all 7 approximations**, digital + GUI with context help + `--components` active cascades; auto-order and `--lc` honestly refuse).  Direct characteristic-equation synthesis = remaining half |
| Multi-band | ⬜ planned (Tier 2) |
| Auto order synthesis from Rp/Rs/fstop | ✅ done (d2887de + e60ec4f — `auto_order` direct-verification search for Butterworth / Chebyshev I / Elliptic / Gaussian / Legendre; Bessel & Cheb-II honestly refused; GUI checkbox) |
| User stopband / transmission-zero placement | ✅ (94d7513 — `--notch-hz F1,F2,...` + `--notch-q`: user jω zeros appended to the prototype as exact ±j·2πf transmission zeros hosted by SK pole pairs; the whole design — printout, TF, response, stages — reflects them) |
| Source-resistor restrictions/compensation | ✅ equal & unequal $R_S \neq R_L$ doubly-terminated LC via Darlington + singly-terminated load/source/current modes (complex reactive terminations remain Tier 2) |

### 2.2 Analysis & visualization

| Feature | Status |
|---|---|
| Magnitude / phase / group-delay plots | ✅ CLI PNG + GUI tabs (Summary + per-chart), cutoff markers |
| Pole-zero map (s-plane, z-plane) | ✅ analog + digital (unit circle), GUI |
| FIR impulse-response view | ✅ GUI pole-zero tab becomes tap stem in FIR mode |
| Transfer-function polynomial display (b/a, continuous & discrete) | ✅ done (d012568 — guarded b/a in `core/tf.py`; b/a ↔ zpk round-trip verified) |
| Time-domain (step / impulse) response | ✅ done (d012568 — `core/timedomain.py`, step/impulse/DC gain, `plot_time_response`, `--time`; step final value = DC gain) |
| Reflection coefficient / impedance / Smith / polar | ✅ done — S11 / image impedances for LC (ba78e53, ABCD→S11 into R0, unitarity <1e-9); Smith chart + polar display (55ea349 — `smith.py` transforms, `plot_smith_chart`, `plot_polar_response`, GUI Polar tab, `match --smith`) |
| Cursor data readouts | ✅ live on-chart snap cursor tracking across Bode / Smith / Polar / P-Z / Time plots + derived special-point callouts (`fc`, notches, `S11 min`, `Peak τ`, ringing metrics) |
| Transfer-function vectors export (CSV) | ✅ done (d012568 — `FrequencyResponse.to_csv`: f_hz, mag_db, phase_deg, group_delay) |
| Schematic / circuit display | ✅ done — `schematic.py` UI-agnostic IR + interactive `SchematicWidget` (zoom/pan, click-to-edit values & Q synced with BOM, balanced differential & active cascades, vector SVG/PNG & printable multi-page PDF export) |
| User data analysis | ⬜ planned (Tier 3) |

### 2.3 Passive LC synthesis & analysis

| Feature | Status |
|---|---|
| Butterworth LC ladder LP/HP, doubly terminated | ✅ closed-form g-values, denormalized, ABCD-verified to 1e-13 dB (N=1..8, R0 50–600 Ω, 100 Hz–2.4 GHz) |
| Chebyshev / elliptic LC ladders | ✅ Chebyshev-I ✅ (d64ac96 + 636adc2 — recursion-primary + ABCD gate ≤1e-8 dB at arbitrary N, LP/HP/BP/BS, equal & unequal R_S≠R_L).  Elliptic / Chebyshev-II **odd orders N = 3..11** ✅ (exact algebraic Darlington / Fujisawa zero-shifting extraction: min-inductor π and min-capacitor T resonant-arm ladders, LP/HP + Foster-I BP/BS band forms, arbitrary tank zero-sequencing, and unequal R_S≠R_L, ABCD-verified).  **Even n structurally impossible** for doubly-terminated lossless ladders (elliptic: S21(0) = 10^(−Rp/20) ∉ {0,1}; Cheb2: S21(∞) = 10^(−Rs/20) ∉ {0,1} — exact proofs, honest refusals; supported via active op-amp cascades) |
| Band LC ladders (LP→BP/BS element transforms) | ✅ done (19f0576 — `lc_band.py`: Butterworth + Chebyshev-I + Elliptic + Chebyshev-II + Bessel/Gaussian/Legendre BP/BS, resonators at f0, ABCD-verified) |
| Singly-terminated / equally-terminated variants | ✅ done (9e0f0cb — `singly_terminated.py`: Cauer method I, load/source/current × Butterworth LP/HP/BP/BS; 956379b + 4f73573 — Chebyshev-I all responses, DC theorem refuses even N by name; **a5894fc — ceiling odd N ≤ 33 via sorted factor-tree spectral factor**, worst 2.2e-4 dB, N=35+ refused with measured numbers; **f5f9b76 — Bessel ≤ 21 / Gaussian ≤ 19 / Legendre ≤ 25**, all-pole families with P(0)=1 at every order (no parity constraint), measured ceilings with structural wall anatomy, worst fidelity Legendre 8.0e-8 dB).  Equally-terminated = current-driven mode ✅; other families ✅; complex terminations open |
| Diplexers / triplexers | ⬜ missing (Tier 2/3) |
| Coupled-resonator / equal-inductor BP | ✅ done (`lc_coupled.py`: wideband shunt-C & series-C coupled-resonator BP via Orchard–Temes Darlington + Capacitive T-Norton, optional end-coupled target L selection, and equal-inductor Norton BP, ABCD-verified < 1e-12 dB; cross-coupled / quadruplet / zigzag remain Tier 3) |
| Finite-Q analysis (coil Q_L & cap Q_C) | ✅ done (`LCElement.r_series` + `with_component_q`: Constant-Q RF and fixed-f0 ESR models for both coils and capacitors; Q→∞ recovers ideal ladder <1e-6 dB; passivity G_T+|S11|²≤1) |
| Sensitivity & Monte-Carlo (element tolerance yield) | ✅ done (42967d2 — `montecarlo.py` central-difference sensitivity + full non-linear MC yield; zero-tol = nominal exactly) |
| Part tolerances / E-series selection | ✅ done (f64ac54 — `eseries.py` IEC 60063 tables `E6`–`E96`, independent L/C snapping, `round_ladder` degradation report, plus Discrete Fit optimizer in `lc_tuning.py`) |
| Element splitting/balancing, negative elements | ✅ splitting ✅ (`split_element` for both L and C, S-identical <1e-13) + balanced differential mode ✅ (`to_balanced_ladder`: splits series arms Z/2 across +/− rails).  Norton absorbs negative elements where realizable and refuses otherwise |
| Norton / π / T / Kuroda / Richards / LC transforms | 🟡 Norton ✅ + π↔T ✅ + scaling ✅ + split ✅ (interactive GUI `LCTransformsDialog` + `lc_transforms.py`: `norton_transform` both sides, `pi_to_t`/`t_to_pi` star-delta, `scale_impedance`/`scale_frequency`; ABCD theorem exact; Kuroda/Richards **open** — distributed TL resonators) |
| Complex terminations | ⬜ missing (Tier 2) |
| Parasitic models (DCR, SRF, ESL) | ✅ done (`with_parasitics`: inductor DCR, coil SRF self-capacitance, capacitor ESL wired through ABCD engine, GUI, CLI, and SPICE/PDF reports) |
| S-parameter / SPICE import-export, Touchstone | ✅ export + import — export (c4e8ec8 — `.s2p` column-major 2-port + SPICE netlist for LC ladders); import (656ef53 — v1 reader: RI/MA/DB × HZ/KHZ/MHZ/GHZ, spec-verified column-major 2-port order, honest refusal of v2 / ≥3-port / malformed; `filterbench s2p` inspect CLI) |
| Proprietary vendor component libraries / 3D EM tool plugins | ⛔ out of scope (third-party ecosystems) |

### 2.4 Active filters

| Feature | Status |
|---|---|
| Sallen-Key LP / HP | ✅ synthesis + verification, stage Q/K/R/C |
| MFB LP / BP | ✅ (TI SLOA049 equations), C₂≥4(1+gain)Q²C₁ constraint enforced |
| State-variable | ✅ |
| 1st-order RC / HP | ✅ |
| Band-stop (SK LP + HP summed) | ✅ honest "notch = summed LP+HP" framing |
| Cheb2/elliptic stage synthesis (notch stages) | ✅ (94d7513 — the active-cascade engine realizes every family's exact transmission zeros: notch sections = SK LP+HP summer whose zero frequency is set by the summer resistor ratio independently of the poles; elliptic/Cheb2 `--components` shipped, the old per-family recipes' flaws fixed — see the 2026-12-14 #13 log entry) |
| Twin-T notch | ✅ passive balanced twin-T (6b57edd — R1=R2=R, R3=R/2, C1=C2=C, C3=2C; 3rd-order raw → 2nd-order via pole-zero cancellation at s=−ω₀, Q=¼ fixed; derived by 3-node KCL + Cramer, verified 2 independent ways ~1e-15).  Bootstrapped Q-enhancement: the MT-225 ratio Q=(1+R5/R4)/4 is **cited but unverified** — first-principles nodal derivations (buffered and unbuffered) do not reproduce it; left open pending the exact circuit connectivity, not stubbed |
| Leapfrog (with Tx zeros) | ⬜ missing (Tier 2/3) |
| GIC stages / ladders / bridged | ⬜ missing (Tier 3) |
| Akerberg-Mossberg / Thomas biquad / Miller integrator | ✅ Thomas (Tow-Thomas) biquad ✅ (a6fe8b8 — BP + two LP outputs, R3∥C1 lossy-integrator loop; closed forms verified against a numerical 3×3 nodal solve to ~1e-15 incl. general R5≠R6; numerators match published TT forms; sensitivity/MC integrated).  Akerberg-Mossberg ✅ (d78a62d — BP + inverting LP via matched Miller pair r=r1=r2; closed forms = Raut & Swamy eqs. 8.37a/b, nodal-verified to ~2e-15 incl. unmatched pair; equal-element anchors Carter SLOA058 / SNAA287; Biolková example via ideal AM ≡ TT relabelled).  Miller integrator ✅ *as* the AM's matched A2+A3 pair; its finite-gain error cancellation needs finite-gain modelling — out of scope, documented |
| Parallel / differential stages | ⬜ missing (Tier 3) |
| Op-amp non-idealities (parasitics, real GBW) | ⬜ missing (Tier 3) |
| Sensitivity / Monte-Carlo for active | ✅ done (1b9ff17 — `monte_carlo_stage` / `stage_sensitivity`: R*/C* field walks (nested sections too), closed-form log-sensitivity anchors, uniform/gaussian draws, yield + percentiles; stage gain K held nominal, documented) |
| SPICE export of active stages | ✅ (9cfa9eb — `active_spice_netlist` / `write_active_spice` / `verify_active_spice` + the `spice_sim` linear-AC MNA engine (R/C/L/V/I/E/G only, everything else refused by line); every written netlist re-parsed from disk, simulated, and compared against `cascade.transfer` on verify()'s feature grid before shipping — measured worst 1.1e-12 @4001 pts, tol 1e-10, tamper-tested; model disclosed in the netlist header: op-amps = E sources, inverting blocks = G+E, passive stages buffered (raw chaining loads adjacent passive stages: 43% deviation measured), MFB slots = equivalent Tow-Thomas blocks (physical MFB needs an s-dependent nullor static sources can't express); CLI `design --spice PATH`, `--lc`/`--st` refusals rc 2; GUI "Export SPICE…" button (4e2fa34 — same contract: rebuilds the cascade from the current widget state, never a stale cache, digital domains refuse by name, status bar reports the measured deviation); LC ladder netlists retro-verify through the same engine ≤2.7e-14) |

### 2.5 Digital filters & z-transforms

| Feature | Status |
|---|---|
| IIR bilinear + prewarping | ✅ all 7 approximations, scipy-verified <1e-6 dB (for SciPy-supported families) + identity-verified for Legendre/Gaussian, exact digital band edges |
| FIR windowed-sinc (5 windows) | ✅ firwin-identical to 1e-14, all 4 responses, type-II rule enforced |
| Impulse-invariant / matched-z / step-invariant | ✅ (308bdbf — `design_iir(spec, fs, method=...)`: sampled transforms refuse Nyquist edges and repeated poles by name; impulse h_d[n]=h_a(nT) pinned vs the residue sum, step ≡ ZOH pinned vs `cont2discrete`, matched-z maps every pole+zero and matches gain to the analog maximum at a disclosed anchor; own SOS sectionizer — scipy's zpk2sos/tf2sos return H(z)·z for degree-short numerators; exposed via CLI `iir --method` + GUI Transform selector, 729b165) |
| Modified impulse/step-invariant (cascade-biquad form) | ⬜ planned (Tier 3 — out of current scope) |
| FIR equiripple optimization (Parks-McClellan) | ⬜ missing (Tier 3) |
| Iterative FIR / FIR approximations of analog | ⬜ missing (Tier 3) |
| Raised/root-raised cosine, cosine, sine, matched, delay FIR | ⬜ missing (Tier 3 — closed-form) |
| Multi-band digital | ⬜ missing (Tier 3) |
| Fixed-point / finite-precision analysis | ⬜ missing (Tier 3) |
| z-format output (float/fixed, decimal) | 🟡 SOS + taps printed; no fixed-point quantization |
| Standard / cascade / parallel forms | 🟡 SOS (cascade) only |
| sin(x)/x compensation | ⬜ missing (Tier 3) |
| Automatic C code generation | ⬜ missing (Tier 3 — text emission, cheap once forms exist) |
| Digital RBJ EQ slot cards, node dragging & Auto-EQ (`FB-01`, Track A2b) | ⬜ planned & spec-audited ([docs/plans/v0.2.1_track_a2b/specs/FB-01_Biquad_Cards_AutoEQ.md](plans/v0.2.1_track_a2b/specs/FB-01_Biquad_Cards_AutoEQ.md) — `biquad.py`, `eq.py`, `ringing.py` STFT waterfall & Morlet CWT, `eq`/`autoeq` CLI) |
| Vector crossover alignment, minimum/excess phase & trace math (`FB-02`, Track A2b) | ⬜ planned & spec-audited ([docs/plans/v0.2.1_track_a2b/specs/FB-02_Crossover_MinPhase.md](plans/v0.2.1_track_a2b/specs/FB-02_Crossover_MinPhase.md) — `crossover.py`, `minphase.py` uniform-grid real-cepstrum Hilbert, `trace_math.py`, 4 in-memory config slots, `align`/`minphase` CLI) |
| Switched-capacitor | ⛔ deferred (niche; z-transform theory reusable if ever needed) |

### 2.6 RF matching, equalization & tooling

| Feature | Status |
|---|---|
| Delay equalizers | ✅ all-pass sections + group delay (ddfea07 — 1st/2nd-order, mirror zeros, τ(ω₀)=4Q/ω₀ design rule Q=D·ω₀/4, cascade additivity; CLI `allpass`) + equalizer-to-target synthesis (3de17e7 — least-squares fit of section ω₀/Q + flat target C over a band, multi-start, honest refusal above tolerance) |
| Arithmetic frequency symmetry | ⬜ planned (Tier 3) |
| Standard parts libraries | 🟡 IEC 60063 E-series tables (`E6`–`E96`) cover standard part selection & Discrete Fit |
| Lumped impedance matching | ✅ lumped L / Pi / T (28f63fb — virtual-resistance method, orientation theorem, Z_in=R_S verified <1e-13, reciprocity, single-element impossibility proven; CLI `match`).  Distributed/stub/multi-point/broadband ⬜ |
| Distributed / planar EM filters | ⛔ out of scope (needs substrate stackups + EM solver coupling; outside pure-Python lumped synthesis) |
| Guided design wizard | 🟡 Grouped preset library + live parameter validation + context help serve the same role |

---

## 3. Roadmap (priority-ordered, each item ships with verification)

**Iron rule (unchanged):** no formula ships without (a) derivation notes and
(b) at least one numerical cross-check — vs scipy where it exists, vs a
defining property always (edge exactness, stability, symmetry, limits).

### Tier 1 — specification & analysis completeness (best value/risk ratio)
1. **Auto order synthesis** — minimum N meeting (Rp, Rs, fstop) for all 5
   approximations. Verify: realized design meets spec at edges; N−1 fails.
2. **Transfer-function readout** — polynomial b/a (analog + digital), CSV
   response export. Verify: b/a ↔ zpk round-trip.
3. **Time-domain responses** — step/impulse (lsim/lfilter), FIR linear-phase
   check in time domain. Verify: step final value = DC gain.
4. **Exports** — Touchstone `.s2p`, SPICE netlist (active stages + LC ladder),
   CSV. Verify: re-import Touchstone → matches internal response.
5. **E-series rounding** — snap R/C/L to E12/E24/E96, re-analyze, report
   degradation table. (Directly serves "prove my filter calculations".)
6. **Finite-Q analysis** — inductor Q → series R in the ABCD engine; Q→∞ must
   recover the ideal ladder exactly.
7. **Sensitivity + Monte-Carlo** — element perturbation yield stats; reuse the
   LC "tampered ladder must fail" meta-test pattern.
8. **S11 / reflection & image-impedance display** for LC ladders (ABCD →
   S11 into R0). Verify: matched ladder → S11 → −∞ at DC.

### Tier 2 — approximation & synthesis depth
9. Chebyshev/elliptic **LC ladders** — Chebyshev-I ✅ (d64ac96, Cauer
   spectral-factor, ABCD-verified; 636adc2 — order wall removed,
   recursion-primary + per-order artifact gate).  Elliptic / Chebyshev-II **odd n ✅
   order 3** (d631ed3 + 0a7c6f9 — the old "not realizable" verdict was an
   artifact: wrong component census (3k+1, not n), optimizer stalls on
   near-degenerate quadratics, and an ω-doubling verification bug.  The
   odd-n system is **square**: k tuned resonators + k+1 pure arms; exact
   closed-form π [C₁][tank][C₃] / T [L₁][slc][L₃], ABCD-verified ~1e-11,
   LP/HP, CLI resonant LC tank).  **Even n: structural impossibility
   proven** (elliptic DC 10^(−Rp/20) ∉ {0,1}; Cheb2 HF 10^(−Rs/20) ∉ {0,1}
   — exact, not search residuals).  **Orders 5..11 ✅** (upgraded from numeric
   multi-start to exact algebraic Darlington / Fujisawa zero-shifting extraction
   in `lc_elliptic.py`: ships odd orders `N = 3..11`, both π & T duals,
   arbitrary tank zero-sequencing, and unequal `R_S ≠ R_L`, ABCD-verified).
   **Band forms ✅** (57b1b9e + 0228f7a — `band_transform` accepts
   resonant-arm prototypes: a tank/slc tuned to w_z becomes a Foster-I pair
   ringing at the band images w± of w_z (p1·p2 = w0², interlacing ⇒ passive);
   public `stopband_band_ladder` + `verify_stopband_band`, composition-
   verified ≤1.8e-10 dB, CLI-wired).  Remaining: Bridged-T (non-chain, out
   of model), orders N ≥ 13.
10. **Band LC ladders** via LP→BP/BS element transformations.  → ✅
    (19f0576 — Butterworth / Chebyshev-I BP/BS, closed-form element maps,
    verify_band in the log domain; resonant-arm prototypes extended it to
    elliptic / Chebyshev-II under #9).
11. **Legendre / inverse-Legendre / Gaussian** approximations (derive +
    published-table cross-check).  → Legendre + Gaussian ✅ (e60ec4f,
    Bond-anchor-verified); inverse-Legendre deferred (needs complex
    stopband zeros — unrealizable with ideal lossless LC ladders).
12. **Asymmetrical bandpass**; **multi-band** (parallel responses).
    → asym-BP first half ✅ (ef1f61f + 97bfcf6 — LP·HP cascade: order =
    LP leg, --order-hi = HP leg, Butterworth/Cheb-I legs, digital + GUI).
    Second half partially: --components now synthesizes asym-BP exactly
    (94d7513 — the cascade engine's CR/SK-HP/MFB-BP assignment consumes
    the mixed origin-zero budget; --lc still refuses honestly).
    All-family legs ✅ (1c763b3 — the Butterworth/Cheb-I-only gate was
    stale: it conflated the auto-order search (needs per-leg stopband
    specs; asym refuses auto anyway) with explicit-order synthesis (every
    family's prototype is fully determined by the leg orders + shared
    rp_db/rs_db).  The cascade engine is pole/zero-driven, so cheb2 /
    elliptic / bessel / gaussian / legendre legs need no new synthesis —
    probed all five × leg orders {(3,3), (5,3), (5,5), (7,5), (3,7)}
    through active_cascade (identity ≤ 8e-16, grid ≤ 6.5e-11) + digital.  Composite semantics
    documented where users read them: in-band attenuation is the legs'
    sum — equiripple (cheb1/elliptic) worst case 2·Rp (Rp/2 per leg
    holds Rp); cheb2 band edges ARE the −Rs points, composite edges sit
    below −Rs by the other leg's in-band attenuation (−43.0539 dB for
    3+3 rs=40 f2/f1=3, equal by the mapping's geometric symmetry),
    droop inherent.  Remaining: multi-band.
13. **Transmission-zero placement** ✅ (94d7513 + 87132c3 — active-cascade
    engine: notch sections (SK LP+HP summer, zero frequency set by the
    summer resistor ratio independently of the poles) realize every
    family's exact transmission zeros — elliptic/Cheb2 component
    synthesis shipped, the old per-family recipes' flaws fixed (odd-order
    HP missing an origin zero + HF roll-off; band-stop notches at the
    wrong frequency; no gain normalization); user jω zeros via
    --notch-hz/--notch-q; three-leg verification (coefficient identity +
    multiplicity-aware roots + response grid) gates every output).
14. **Active topologies**: twin-T ✅ passive (6b57edd — Q=¼, pole-zero
     cancellation derivation); Tow-Thomas (Thomas) biquad ✅ (a6fe8b8 —
     nodal-verified BP + 2 LP outputs); Akerberg-Mossberg ✅ (d78a62d —
     nodal-verified BP + LP through a matched Miller pair; closed forms are
     the published Raut & Swamy 8.37a/b); stage
     sensitivity/Monte-Carlo ✅ (1b9ff17).  Bootstrapped (Q-enhanced)
     twin-T ⬜ (MT-225 ratio cited but unverified — see twin-T row).
15. **Delay equalizers** (all-pass): sections ✅ (ddfea07 — 1st/2nd-order,
     τ(ω₀)=4Q/ω₀ design rule, cascade); equalize-one-filter-to-target ✅
     (3de17e7 — least-squares section fit + flat target, multi-start, honest
     refusal above tolerance).
16. **LC transforms**: Norton/π/T ✅ (089b10f — `lc_transforms.py`:
     `norton_transform` load+source sides with absorb-or-refuse negative
     branches, `pi_to_t`/`t_to_pi` star-delta, `split_element`,
     `scale_impedance`/`scale_frequency`; ABCD theorem + G3OTK published
     anchor + first-principles Y-matrix verification); Kuroda, Richards ⬜
     (distributed-element transforms — out of the lumped chain model);
     singly-terminated Butterworth LP/HP ✅ (9e0f0cb — `singly_terminated.py`:
     Cauer method-I on the even/odd split of B_N; R_S=0 load side + open-load
     source side; ABCD-verified, endpoint identities g = sin(π/2N) /
     N·sin(π/2N) + mirror theorem pinned); ST Butterworth BP/BS ✅ (c7cb9ac —
     band transform of the ST LP prototype — standard singly-terminated diplexer
     leg construction; resonators at f0, order-aware verify, band-level mirror
     pinned); ST open current source ✅ (895220d — R_S=∞ mode = J-dual of the
     load side, Z_t = r0·H verified grid-free; current-driven bands ✅
     45daf42 — J-duality commutes with the band transform, Z_t =
     r0/B_N(Ω), all three singly-terminated modes × all four responses done);
     ST Chebyshev-I ✅ (956379b — same Cauer fraction with the Chebyshev-I
     spectral factor of 1+ε²T_N(s/j)² (ellipse pole locus, all-N LHP by
     construction) in place of B_N; the DC theorem — every lossless LC
     ladder has ABCD(0) = I, so even-N specs with |H(0)| = 1/√(1+ε²) < 1
     are unreachable in all three ST modes and refused with the theorem
     named; odd order realizable, verified odd N ≤ 33 — the ceiling
     lifted from 17 by a5894fc (sorted factor-tree spectral factor
     replaces np.poly's sequential convolution: 13–1200× better across
     n = 15–35, worst 2.2e-4 dB at n=33, N=35+ refused with the measured
     numbers); all sides × LP/HP,
     independent np.roots cross-build, grid-free H = 1/P identity,
     Z_t = r0·H + mirror-g carried over digit-for-digit); ST Chebyshev
     bands ✅ (4f73573 — the band transform is family-agnostic (element-
     wise on *normalized* immittances), so the g-tables, side rules,
     J-dual current side, and verify chain carry over with zero new
     synthesis math; target 1/(1+eps²·T_N(Omega)²), band edges exactly
     −rp dB; the even-N +rp shift SURVIVES the transform — pinned: BP
     edges at 0 dB, BS |H(0)| = 1 vs the demanded 1/√(1+ε²) — odd
     prototype order ≤ 33 here too (ceiling rides along — the band
     mapping does not touch P's coefficients), N=33 verified to 2.2e-4
     dB-ohm);
     ST other families ✅ (f5f9b76 — Bessel ≤ 21 / Gaussian ≤ 19 /
     Legendre ≤ 25: Cauer method I is family-agnostic, only the char
     polynomial P changes; all three have P(0)=1 for EVERY order — the
     DC theorem is satisfied by construction, no parity constraint;
     verification target is the root product −10·Σ log10|1 + x²/p_k²|,
     the strict generalization of the closed forms, never formed from
     coefficients; ceilings measured against the structural walls —
     Bessel n=23 CF mis-terminates (n=25 non-positive quotient),
     Gaussian n=21 / n=23, Legendre n≥26 core branch-cut regime — the
     poles at those orders are exact, so the walls are in the
     coefficient algebra, not the approximations; worst full-range
     fidelity Bessel 7.4e-12 / Gaussian 4.9e-13 / Legendre 8.0e-8 dB,
     LP/HP/BP/BS × load/source/current; core `_bessel_lp` gained its own
     named refusal above order 26 — np.roots on the reverse-Bessel
     coefficients silently loses roots there (measured 21 of 27 at
     n=27), ≤ 26 verified exact to ~1e-28 via the exact-Fraction theta
     recurrence); complex terminations ⬜; element splitting
     ✅ (089b10f).
17. **Lumped impedance matching**: L (double) ✅, Pi/T (triple) ✅
     (28f63fb — virtual-resistance method; single-element proven impossible for
     distinct real resistances); distributed/stub/multi-point/broadband ⬜.
18. Smith chart + polar display: ✅ (55ea349 — `smith.py` Γ-transforms +
     grid geometry verified to machine precision; `plot_smith_chart` with
     Z_in-trajectory overlay; `plot_polar_response` + GUI Polar tab;
     `match --smith chart.png`).

### Tier 3 — digital depth & extras
19. Impulse-invariant / matched-z / step-invariant transforms: ✅
     (308bdbf — `design_iir(spec, fs, method=...)`; impulse h_d[n]=h_a(nT)
     and step≡ZOH identities pinned, matched-z maps every singularity and
     matches gain to the analog maximum at a disclosed anchor; own SOS
     sectionizer after scipy's zpk2sos proved unsafe for degree-short
     numerators; CLI `iir --method` + GUI Transform selector 729b165).
     Modified impulse/step-invariant (cascade-biquad form) ⬜.
20. FIR equiripple (Remez) + firwin2-style grid design.
21. RRC / raised-cosine / matched / delay FIR; multi-band digital.
22. Fixed-point quantization analysis; C code generation; sin(x)/x compensation.
23. User data analysis (measured-data import).
24. Op-amp non-idealities; leapfrog/GIC topologies.

### Tier 4 — deliberately out of scope
- Distributed/planar EM filters, switched-capacitor IC layouts, proprietary
  fab/parts-vendor ecosystems, and full CAD schematic-capture editing.
- Rationale: they require full-wave EM-solver or fab-vendor coupling outside
  FilterBench's pure-Python verification-first architecture; the primary focus
  is design, verification, and visualization of filter mathematics and circuits.

---

## 4. Suggested next overnight sequence (if run continues)

*(historical — the Tier-1 items below all shipped; see the progress log
for the current state)*

1. Tier-1 #1 (auto order) + #2 (TF readout + CSV) — one commit.
2. Tier-1 #4 (Touchstone/SPICE export) + #3 (time domain) — one commit.
3. Tier-1 #5–8 (E-series, finite-Q, sensitivity/MC, S11) — one commit each or
   combined if green.
4. Tier-2 #9 (elliptic/Cheb2 LC synthesis — shipped: order 3 closed forms,
   order 5 deterministic solver; band forms remain) — the verifier makes
   this low-risk.

Each increment: derive → implement → cross-verify → tests → commit.

---

## 5. Progress log

### 2026-12-14 — Tier 1 COMPLETE (all 8 items shipped, 387 tests green)

| Item | Commit | What shipped | Verification anchor |
|---|---|---|---|
| #1 Auto order | d2887de | `core/autoorder.py` (`auto_order`, `meets_spec`), `--order auto`, GUI checkbox | realized design meets spec at edges; N−1 fails; `_MAX_ORDER=64` |
| #2 TF readout + CSV | d012568 | `core/tf.py` guarded b/a, `core/timedomain.py`, CSV export, log-domain gains | b/a ↔ zpk round-trip; step final value = DC gain; overflow → clear error, never silent clip |
| #3 Time domain | d012568 | step/impulse/DC gain, `plot_time_response`, `--time` | DC-gain identity (see #2) |
| #4 Exports | c4e8ec8 | Touchstone `.s2p` + SPICE netlist (LC ladder) | Touchstone 2-port column-major order pinned by asymmetric even-N ladder (S11≠S22); file re-parsed → matches in-memory S-matrix |
| #5 E-series | f64ac54 | `eseries.py` IEC 60063 tables, `round_ladder` degradation report | tables structural checks (subset/decimation, geometric-rule proximity); report == independent recompute; fc-shift bisection agreement |
| #6 Finite-Q | ba78e53 | `LCElement.r_series`, `with_coil_q` | Q→∞ reproduces lossless G_T <1e-6 dB; passivity G_T+\|S11\|²≤1; Q↓ → monotone IL |
| #7 Sensitivity/MC | 42967d2 | `montecarlo.py` central-difference sensitivity + full non-linear MC yield | zero-tol = nominal exactly; seed reproducibility; percentile bracketing; monotone yield vs tolerance; exact mirror symmetry |
| #8 S11 / image Z | ba78e53 | `ladder_s_params`, `ladder_image_impedances` | unitarity <1e-9 (N=1..7); S11(0)=0/S11(∞)=1 limits; Z01·Z02=B/C; fixed-point property |

Also fixed en route (all with regression tests): band-transform DC gain sign
(even-order cheb1/ellip H_lp(0) = −Rp), Bessel re-based to `mag` norm,
G_T = 10·log10 (power ratio), digital fstop prewarping.

Two test claims were proven physically wrong by the data and replaced rather
than massaged: gaussian σ=tol/3 MC spread is *narrower* than uniform ±tol
(√3 std ratio); L1/L5 sensitivity at fc is slightly *positive* (doubly
terminated ladder is not a naive divider).

**Next: Tier 2** — #9 cheb/ellip LC g-tables (ABCD verifier makes this
low-risk), band LC transforms, Legendre/Gaussian, active topologies
(twin-T, Akerberg-Mossberg, Thomas), delay equalizers, ladder synthesis
variants (Norton/π/T/Kuroda/Richards), impedance matching, Smith chart.

### 2026-12-14 — Tier 2 in progress: Chebyshev-I LC + band LC ladders

| Item | Commit | What shipped | Verification anchor |
|---|---|---|---|
| #9 Chebyshev-I LC ladders | d64ac96 | `lc_chebyshev.py` — Cauer spectral-factor synthesis: poles → P(s) → S11 = jᴺC_N(s/j)/(2ᴺ⁻¹P(s)) (S11(∞)=+1 pins series-L-first) → Z_in → continued-fraction expansion about s=∞ peels g₁..g_N and *terminates in the load resistance*; LP/HP; strip-not-monic polynomial arithmetic (monicizing corrupts leading-coefficient ratios), ratio-preserving balancing; synthesis self-checks the remainder against the closed form and raises `LCSynthesisError` rather than ship a mismatched ladder; CLI `--lc` for chebyshev1 with all Tier-1 features (Q/E-series/MC/s2p/spice) | g-values vs published Bowick/LibreTexts recursion N=1..9 × 4 ripples (<1e-9); reference anchors N=4 0.5 dB [1.67031, 1.19256, 2.36611, 0.84186] R_L 1.98406; **even-order load theorem** as synthesis *output*: g_{N+1} = (√(1+ε²)+ε)² for even N (1.98406× at 0.5 dB), 1 for odd — equal terminations would make even-order equiripple unrealizable (theorem demonstrated by test: forced-equal ladder fails verification); coth²(β/4) ≡ closed-form load identity; κ identity; ABCD re-analysis vs defining G_T ~1e-13 dB, N=1..9 both parities LP+HP |
| #10 Band LC ladders | 19f0576 | `lc_band.py` — LP→BP/BS element transformations on any lowpass prototype ladder: BP series L → series L'-C' branch, shunt C → parallel L'-C' resonator (all at f0=√(f1f2)); BS series L → parallel tank series arm (`LpCp_series`), shunt C → series-resonant shunt arm (`LsCs_shunt`) — two new composite `LCElement` kinds through the whole ABCD/Q/E-series/MC/SPICE/Touchstone stack; `verify_band` compares ABCD re-analysis against the defining band spec computed in the **log domain** (deep stopbands and narrow bands cannot overflow); BS center pole masked analytically (1e-11 relative), Touchstone writer refuses non-finite S instead of writing nan; `eseries` band-aware probes + fc-shift n/a for bands; `montecarlo` per-part tolerance draws (composites = 2 parts); CLI band branch + **fixed pre-existing `--order auto --lc` crash** (auto order now resolved once at the CLI layer; core never mutates the spec); `spec.py` docstring fix (cutoff_hz is the *lower* edge for bands, matching the code) | prototype-consistency identity G_T,band(f) ≡ G_T,LP(Ω(f)) vs the prototype ladder itself (same ABCD engine), n=1..5 both responses; verify_band matrix n=1..6 × rp{0.1,0.5,1} × {BP,BS} ≤1.2e-12 dB; every resonator at exactly f0 (L·C = 1/ω0², 1e-12); band edges = first −Rp/−3.01 dB points (1e-9); band center = Ω=0 behavior (0 dB odd / −Rp even with theorem R_L); order-1 BP/BS hand-computed closed forms + exact short-at-f0; tampered element and wrong-termination meta-tests fail loudly; E-series/MC/Q/passivity/SPICE-topology/Touchstone ecosystem tests |

Also fixed en route: `eseries` fc-shift for Chebyshev measured (rounded −
nominal) −3.01 dB points instead of cutoff-referenced (the natural edge-to-
(−3 dB) offset was being folded into the "rounding" number); `LCElement`
composite kinds validated (value2 only for resonant composites, r_series
only on inductors); `ladder_transfer`/`ladder_s_params`/`ladder_s_matrix`
document the exact-resonance singularity as expected math (errstate-scoped,
consumers mask or raise).

Two derivation bugs were caught by the verification stack and fixed, not
shipped: BS shunt-arm impedance level (missing ω0² factor — caught by
verify_band at 2.5e0 dB) and the in-band ε² term in the log-domain
Chebyshev spec (caught at exactly 3.0103−0.5 = 2.510 dB — the signature
pointed straight at it).

**Next: Tier 2 continues** — elliptic LC ladders (transmission-zero
extraction), Legendre/Gaussian approximations, active topologies
(twin-T, Akerberg-Mossberg, Thomas biquad), delay equalizers, ladder
synthesis variants (Norton/π/T/Kuroda), impedance matching, Smith chart.

### 2026-12-14 — Legendre + Gaussian approximations (roadmap #11, mostly)

| Item | Commit | What shipped | Verification anchor |
|---|---|---|---|
| #11 Legendre (Papoulis "L"-optimal) | e60ec4f | `core/legendre_lp.py` — Legendre ("Monotonic Class L") = Papoulis (Proc. IRE 47, 1959) optimum-monotonic family, constructed per Bond's summary (crbond.com/papers/lopt.pdf): L_n(w²) = ∫_{−1}^{2w²−1} [Σ a_i P_i(x)]² dx (odd n; even n carries the (x+1) weight and parity-selected coefficients).  Poles = LHP roots of 1+L_n(−s²) via principal √ per u-root; Q(u) ≥ 1 on the negative-real axis (L_n ≥ 0, monotone) ⇒ branch cut never hit, strictly-LHP conjugate-closed poles guaranteed by construction (RuntimeError tripwires if violated).  L_n(1)=1 by Legendre orthogonality ⇒ **−3 dB exactly at ω=1, no rescaling** (unlike Gaussian).  Wired through prototype registry, spec enum, auto-order (monotonic family: stopband check binds), all 4 response types, bilinear digital path, GUI combo + context help; CLI `--lc` refusal explains the spectral-factorization gap | Bond's 17-digit n=3 anchor: L_3 = 3ω⁶−3ω⁴+ω², poles −0.62033181713012371 / −0.34518561903119696±0.90086563551837810j, gain 0.5773502691896 (all <1e-12); hand-computed L_1/L_2/L_4; L_n(0)=0, L_n(1)=1 for n=1..12; \|H\|²=1/(1+L_n) identity; monotone magnitude, never >0 dB; −3.0103 dB at w=1; n=1,2 ≡ Butterworth poles exactly; steeper than Butterworth at 2ωc (+>1 dB, n=3,5,7); group delay at ω=1 below Chebyshev I (its classical design advantage over equiripple); auto-order N=5 @ Rs=40/2fc with N−1 failing; digital prewarp exactness; 146-test suite (with Gaussian) |
| #11 Gaussian | e60ec4f | `core/gaussian_lp.py` — truncated Maclaurin-series Gaussian approximation ("one over the square root of the Maclaurin series expansion, left-half-plane poles only", Zverev): H = √(n!)/D_n(s), D_n = Π(s−p_k), p_k = −√(x_k), x_k roots of M_n(x) = Σ_{k≤n}(−x)^k/k!.  Identity D_n(s)D_n(−s) = n!·M_n(s²) ⇒ \|H(jω)\|² = 1/Σ ω^{2k}/k! exactly.  FilterBench convention: uniform 1/ω_3dB pole scaling so −3 dB lands at cutoff (house rule, same as Bessel `mag` norm); the unscaled HF-asymptote convention (matching Butterworth HF level by skipping the √(n!) scale) is documented in the module, not adopted.  M_n(x)>0 for x<0 ⇒ no branch-cut roots, strictly-LHP poles (tripwires); ω_3dB by bisection on strictly-increasing Σω^{2k}/k! | Maclaurin product identity M_n·E_n = 1+O(x^{n+1}) (Cauchy (1−1)^m) ⇒ e^{−w²} match to O(w^{2n+2}), n=1..12; ω_3dB: 1 → 0.83599 → 0.83261 → 0.8325546 monotonically → √ln2; HF asymptote \|H\|²ω^{2n} → n! at 1e-8 (matching the Butterworth roll-off *rate*); n=1 ≡ Butterworth (pole −1, ω_3dB=1); most-gradual passband (attenuates at ω=0.5 where Butterworth is flat); step response converges to DC=1 with bounded ring — the *ideal* Gaussian has no overshoot but the rational prototype's low-order Q>1/2 pairs give ~5e-4 (n=2): asserted bounded, not a false "exactly zero"; infeasible specs (Rs=40 @ 2fc, ideal limit −12.04 dB) honestly raise MaxOrderError at any order; auto N=3 @ Rs=10/2fc |

Honesty notes recorded in the modules: no scipy equivalent exists for either
family (the digital cross-check test skips them; identities verify instead);
LC ladders for both are refused with the derivation-level reason (characteristic
function must spectral-factor with all-positive elements — unverified ground,
not stubbed); inverse-Legendre stays off the table (requires complex stopband
zeros, unrealizable with ideal lossless L/C ladders — suited only to active
or digital realizations).

Two scratch-verification claims were corrected by the data before shipping:
the Gaussian HF asymptote converges as n!(1−n/ω²) (probe at ω=10⁵, not 10³),
and the step-response "no overshoot" claim holds only for the *ideal* Gaussian
(rational prototype rings slightly at low order).

Suite: **729 passed, 14 skipped, 0 warnings** (146 new tests).

**Next: Tier 2 continues** — elliptic LC ladders (transmission-zero
extraction), active topologies (twin-T, Akerberg-Mossberg, Thomas biquad),
delay equalizers, ladder synthesis variants (Norton/π/T/Kuroda), impedance matching,
Smith chart, asymmetrical bandpass / multi-band.

### 2026-12-14 — Elliptic / Chebyshev-II LC realizability theorem (roadmap #9, negative result)

| Item | Commit | What shipped | Verification anchor |
|---|---|---|---|
| #9 Elliptic/Cheb2 LC ladder | b2fae65 | `lc_elliptic.py` — **transmission-zero theorem**: a doubly-terminated lossless LC *chain* has S21 = 2/Xi with Xi = (A+R_S·C)+(B+R_S·D)/R_L, a rational function whose only poles sit at s = 0 and s = ∞ (every chain element contributes a Laurent polynomial in s whose sole finite pole is the origin).  So S21(jω) can vanish only at ω = 0 or ω = ∞ — **no finite transmission zeros**.  Elliptic and Chebyshev-II prototypes carry transmission zeros at *finite stopband frequencies* by construction (Jacobi-sn / inverse-Chebyshev zeros), so **no pure L/C chain can realize them** (order ≥ 2).  Even order is excluded twice over: it is improper (\|H(∞)\| → 10^(−Rs/20) ≠ 0, a stopband-set feedthrough) while every chain forces S21(∞) = 0.  This **corrects the earlier "odd-n realizable" assumption** from the scratch derivation — the odd-n Cauer-extraction failure ("expected a pole at ∞ in Y_in") is structural, not a bug.  What *does* realize them is resonant arms (series parallel-LC tank open at the zero / shunt series-LC short at the zero) — Cauer canonical resonant-tank / bridged-T topologies (Zverev); that transmission-zero extraction is scoped as roadmap work and **not stubbed**.  `elliptic_transmission_zeros` exposes the blocking zeros; `elliptic_lc_refusal` returns a theorem-backed, family-aware (elliptic/Cheb2/hourglass), band-aware (the "second wall": no realizable LP chain exists to band-transform) refusal; CLI `_refuse_stopband_lc` wired into both band and non-band `--lc` paths.  Bessel gets its own honest "unimplemented" note (all-pole → chain-realizable in principle). | Zero anchors N=3..7 (rp=0.5, rs=40): distinct ω_i = {3.103098}, {1.734663, 3.86138}, {1.312605, 1.879956}, {1.14434, 1.362253, 3.156811}, {1.069178, 1.16524, 1.704071}; count = floor(n/2); **\|H(jω_i)\| = 0 to machine precision** at every zero; all zeros stopband (ω > 1).  Odd-n HF decay \|H\|·ω → gain k exactly (k = 0.07845486 / 0.05076923 / 0.04620057, spread < 1.001) = ω⁻¹, vs a real 3rd-order Butterworth L-C-L chain \|S21\|·f³ = 1e9 constant = ω⁻³ (−60 vs −20 dB/decade, a 40 dB gap).  Even-n improper: \|H(10⁵)\| = \|H(10⁶)\| = 10^(−Rs/20) = 0.01 exactly.  Chain has no finite zero: min\|S21\| > 1e-15 over six decades, argmin at the HF end.  Chebyshev-II shares the obstruction (N=5 zeros 1.0515 / 1.7013, both > 1).  CLI refusals end-to-end (LP/HP/BP/BS × elliptic/Cheb2); elliptic digital design unaffected (−0.500 dB at cutoff).  **41 new tests; suite 770 passed, 14 skipped, 0 warnings.** |

Honesty note: this is a **negative result** — the deliverable is a proof plus an
honest refusal, not a ladder.  The earlier scratch expectation that "odd-n
elliptic LP/HP/BP/BS are all realizable" was **contradicted by the data**: the
prototype's HF decay is ω⁻¹ (n−1 finite zeros against n poles), which no
n-element chain (forced to ω⁻ⁿ) can match, and its finite transmission zeros
are exactly what a chain's S21 = 2/Xi cannot produce.  The theorem is pinned
from four independent numeric directions (zero anchors, HF-decay contrast,
even-n impropriety, a real-chain counterexample).  Classical Cauer/Darlington
synthesis confirms the topology: elliptic LP/HP stopband ladders require
resonant LC tank or bridged-T arms (for example, a 4th-order modified elliptic
ladder requires additional reactive elements beyond a bare N-element chain) —
resonant structures, not a pure chain.

**Next: Tier 2 continues** — resonant-arm (tank) elliptic/Cheb2 synthesis (the
remaining half of #9), active topologies (twin-T, Akerberg-Mossberg, Thomas
biquad), delay equalizers, ladder synthesis variants (Norton/π/T/Kuroda),
impedance matching, Smith chart, asymmetrical bandpass / multi-band.

### 2026-12-14 — Passive twin-T notch topology (roadmap #14)

| Item | Commit | What shipped | Verification anchor |
|---|---|---|---|
| #14 Twin-T notch | 6b57edd | `topology.py` — `twin_t_notch(ω₀, C)`: balanced passive twin-T RC notch (R1=R2=R=1/(ω₀C), R3=R/2, C1=C2=C, C3=2C).  The raw network holds three capacitors → its transfer function is **third order**; under the balance the numerator and denominator share the factor (s+ω₀) — a **pole-zero cancellation** — reducing H(s) to the classic second-order notch (s²+ω₀²)/(s²+4ω₀s+ω₀²): transmission zeros at ±jω₀, real (overdamped) poles, **Q=¼ fixed**.  Derived from first principles (3-node KCL + Cramer's rule with descending-coefficient polynomial arithmetic); `TwinTNotch` dataclass + ω₀/Q properties, `twin_t_notch_transfer` (H(jω) from component values), `_zeros`/`_poles` helpers.  Balance ratios confirmed against ADI MT-225 (Zumbahlen) and the published twin-T analyses.  **Pedagogical link to the #9 theorem**: a lossy passive *RC* network *can* place a finite transmission zero (this notch) where a lossless LC chain cannot — a concrete counterinstance of the same principle.  Q=¼ is intrinsic; the bootstrapped Q-enhancement (Q=(1+R5/R4)/4) and arbitrary-Q notches (`bandstop_pair`) are documented in the docstring.  Library topology (the GUI does no component synthesis; the CLI `--components` bandstop path keeps the Q-controllable active pair). | Two independent derivations (polynomial Cramer + direct nodal solve) match the closed-form target to **~1e-15** over four decades; notch \|H(jω₀)\|=6.6e-17; passband \|H\|→1 at both ends; zeros = {±jω₀, −ω₀}, poles = {−ω₀ (cancelled), effective pair}; the surviving pair satisfies product=ω₀², sum=−4ω₀ ⇒ Q=¼; balance ratios R1=R2, R3=R/2, C1=C2, C3=2C exact; ω₀=1/(RC); 8 new tests; suite **778 passed, 14 skipped, 0 warnings**. |

Honesty note: the twin-T ships as a **library topology** — the GUI's Analog
domain does no component synthesis, and the CLI `--components` bandstop path
keeps the Q-controllable active Sallen-Key pair (the twin-T's Q is fixed at
¼, so it is not a drop-in for a general band-stop).  The bootstrapped
(active, Q-enhanced) twin-T and the Akerberg-Mossberg / Thomas biquads remain
as #14 follow-ups.

### 2026-12-14 — Lumped impedance matching: L / Pi / T (roadmap #17)

| Item | Commit | What shipped | Verification anchor |
|---|---|---|---|
| #17 Impedance matching (lumped) | 28f63fb | `matching.py` — `l_match` / `pi_match` / `t_match` synthesize lossless reactive matching networks that make Z_in (from the source, terminated by R_L) exactly R_S at ω₀.  Built from L-sections meeting at a **virtual resistance R_v**; the one orientation rule — *shunt across the larger resistance, series on the smaller side* (section Q = √(R_hi/R_lo−1)) — fixes every variant.  **Pi**: shunts at the ports + shared series arm, sections step DOWN to R_v ⇒ R_v < min(R_S,R_L).  **T**: series arms at the ports + shunt at the center, sections step UP to R_v ⇒ R_v > max(R_S,R_L) (center shunt = parallel sum of the two section shunts).  Low/high-pass only swap element type (L↔C).  Pi/T take the design point as R_v **or** design Q (Q→R_v inversion: Pi R_hi/(1+Q²), T R_lo·(1+Q²)).  `match_q_min` = inherent L-match Q.  CLI `filterbench match --rs --rl --f0 [--topology l\|pi\|t] [--q\|--rv] [--highpass]`, self-verifying. | Every synthesis verified by reconstructing Z_in(ω₀) from component values: \|Z_in−R_S\| < **1e-13** across L/Pi/T × low/high-pass × both directions; **reciprocity** (load port sees R_L) confirmed; Q/R_v relationships exact; rv-path ≡ q-path.  **Single-element impossibility proven** (series: Z_in=R_L+jX needs X=0 ∧ R_L=R_S; shunt: Im≠0 unless X=0) + brute-force sweep (closest approach bounded far from zero; series floor \|R_L−R_S\| exact).  The T's R_v > max orientation was caught by the rule after a first attempt (R_v < min) produced NaN — the orientation theorem is the safety net.  75 new tests; suite **853 passed, 14 skipped, 0 warnings**. |

Honesty note: **Q is the section/design Q that sets R_v**, not asserted as a
half-power bandwidth Q — a matching network's match-maintenance bandwidth
depends on the chosen return-loss/VSWR threshold, so no single universal number
is claimed.  Distributed matching (stubs, multi-point, broadband) requires
transmission-line modeling and stays ⬜.  Impedance matching is library + CLI
(the GUI's Analog domain does no component synthesis, matching the LC/twin-T
precedent).

### 2026-12-14 — All-pass sections + group delay (roadmap #15, delay-equalizer blocks)

| Item | Commit | What shipped | Verification anchor |
|---|---|---|---|
| #15 Delay equalizers (blocks) | ddfea07 | `allpass.py` — all-pass sections: \|H(jω)\|≡1 networks that reshape group delay without touching magnitude.  Structure: each zero is the mirror of its pole about the jω axis (z=−conj(p); LHP poles → RHP zeros).  **1st order** H=(s−ω₀)/(s+ω₀), τ(ω)=2ω₀/(ω²+ω₀²).  **2nd order** H=(s²−(ω₀/Q)s+ω₀²)/(s²+(ω₀/Q)s+ω₀²), delay peaking at ω₀.  `allpass_1st` / `allpass_2nd` / `allpass_2nd_for_delay` / `allpass_cascade`; `magnitude`/`phase`/`group_delay`/`response`; `verify_allpass`.  CLI `filterbench allpass --f0 [--order 1\|2] [--q\|--delay]`. | τ(ω₀)=**4Q/ω₀** derived analytically (τ(w₀)=4/a, a=ω₀/Q, via mirror sums) → design rule **Q=D·ω₀/4** (my initial 2Q/ω₀ guess was off by exactly 2; the derivation caught it).  Verified from zpk: \|H\|=1 to machine precision over 6 decades; zeros==−conj(poles) as a set; closed-form τ identities; τ(ω)>0 (passive all-pass only delays); **τ==−d(phase)/dω** (numerical slope); exact cascade additivity.  `verify_allpass` rejects a broken mirror + flags non-unit gain.  Standalone (no core enum change — an all-pass isn't a magnitude approximation; mislabeling its Prototype would be dishonest).  40 new tests; suite **893 passed, 14 skipped, 0 warnings**. |

Honesty note: this ships the all-pass **building blocks** + the delay-at-ω₀
design rule.  Full equalizer synthesis — placing section ω₀'s/Q's to complement
one specific filter's delay profile toward a flat target — is a
delay-approximation/optimisation problem and stays on the roadmap rather than
being stubbed with guessed formulas.

### 2026-12-14 — Smith chart + polar display (roadmap #18)

| Item | Commit | What shipped | Verification anchor |
|---|---|---|---|
| #18 Smith chart | 55ea349 | `smith.py` — Γ = (Z−Z0)/(Z+Z0) and its inverse; grid geometry: constant-r circles (center r/(1+r), radius 1/(1+r)), constant-x arcs (center (1, 1/x), radius 1/\|x\|). `plot_smith_chart` draws the grid (r-labels at each circle's left real-axis crossing — every r-circle is tangent to the rim at Γ=+1, so labeling there would stack them), rim, real axis, match/short/open markers, and a Z(f) trajectory with sweep-end annotations. CLI `match --smith chart.png` overlays the matching network's Z_in sweep (±1 decade, normalized to R_S). | Round-trip z↔Γ ~1e-14; circle/arc identities to machine precision over r∈[0,20], x∈±{0.25…5}; passive Z (Re≥0) → \|Γ\|≤1; Γ == the S11 formula already used for LC ladders; match/short/open land at 0/−1/+1; `match --smith` PNG re-checked visually (trajectory crosses the chart centre exactly at f0 where Z_in = R_S). |
| #18 polar display | 55ea349 | `plot_polar_response` — radius = \|H\| (linear), angle = unwrapped phase; GUI "Polar" tab (polar-projection axis through the existing per-mode render dispatch; all three domains render it). | Plotted (θ, r) == radians(phase_deg), 10^(mag_db/20) to 1e-12; DC sample at r=1, θ=0 exactly; 5-pole LP spirals clockwise, top-of-sweep phase within 2.5° of the −450° asymptote; cutoff marker on the right sample. |

Honesty note: the first test anchor assumed Butterworth phase = −N·atan(ω/ωc)
*exactly*; that identity holds only for N=1 (the double-angle formula fails for
the √2·ω/ωc term at N≥2) — the phase approaches the −N·90° asymptote from above
as ω→∞ (−448.1° at 100·f_c for N=5). The test now states and checks the
asymptotic approach instead of the false identity.

Also reconciled: the §2.2/§2.3/§2.4 status-table rows that were stale against
the Tier 1 completion log (auto-order, b/a readout, time domain, S11/Smith/
polar, CSV, finite-Q, MC, E-series, Touchstone/SPICE export) now carry their
commit hashes; Touchstone *import* and active-stage SPICE netlists remain
honestly open.

### 2026-12-14 — Touchstone v1 import (closes the S-parameter row)

| Item | Commit | What shipped | Verification anchor |
|---|---|---|---|
| Touchstone reader | 656ef53 | `read_touchstone` — v1 `.s1p`/`.s2p`: RI/MA/DB notations, HZ/KHZ/MHZ/GHZ units, comments anywhere (incl. trailing), `R 50`/`R50`, port count from column count cross-checked against the extension; `interp_touchstone` (linear complex interpolation, refuses outside the sweep); CLI `filterbench s2p FILE [--at …]` with reciprocity + passivity report and dB probes. | Column-major 2-port order (S11, S21, S12, S22) confirmed against the Agilent/Keysight Touchstone Format doc + independent references and pinned by a hand-built file with S21 ≠ S12; write→read == in-memory `ladder_s_matrix` <1e-9; even-order (S11≠S22) ladder round-trip; Keysight doc's example line parsed exactly; DB −6.0206 dB → 0.5; CLI reads −3.01 dB on S21 at f_c for N=5 Butterworth. Honest `ValueError` for v2 keyword files, ≥3-port wrapped files, non-S types, missing/duplicate option line, missing R, bad columns, non-finite values, non-increasing f, extension mismatch, binary input. |

Honesty note: the reader test with S21 ≠ S12 exposed that the *writer* had
its slot labels and values crossed (pair1 carried m[0,1] = S12 under an S21
label).  Byte-identical for reciprocal ladders — but the writer now assigns
S21 = m[1,0] / S12 = m[0,1] per the spec, so writer and reader are both
faithful for any matrix, not just reciprocal ones.

### 2026-12-14 — Active-stage sensitivity + Monte-Carlo (roadmap #14)

| Item | Commit | What shipped | Verification anchor |
|---|---|---|---|
| #14 Stage MC | 1b9ff17 | `monte_carlo_stage` / `stage_sensitivity` / `stage_elements`: walk any stage dataclass's passive R*/C* fields (recursing into nested sections like `BandStopPair.section`), rebuild perturbed stages with `dataclasses.replace`, evaluate a metric (callable or attribute name) — yield fraction in [lo, hi], p5/p50/p95, uniform ±t or gaussian σ=t/3 draws, seed-reproducible. | Checked against **algebra**: closed-form log-sensitivities of the stage defining equations — SK LP ω₀ = −½ per element; 1st-order RC = −1; SV ω₀ = +½ (Rf), −½ (Rb), −1 (Rint/Cint), 0 (Rin/Rq); MFB BP invariants S_R3 = −½, S_C = −1, S_R1+S_R2 = −½ with the split tracking the synthesis ratios.  Central-difference error O(h²)=1e-6 at h=1e-3 → 1e-5 anchor tolerance.  Zero-tol identity; seed reproducibility; yield monotone in tol; nested + duck-typed stages.  18 tests; suite **981 passed**. |

Honesty note: the Sallen-Key / MFB-LP stage gain K is held at nominal — the
study models passive-part tolerance with a trimmed gain network; `fields=`
can perturb a subset explicitly.  The Akerberg-Mossberg / Thomas biquads and
the bootstrapped twin-T remain open on #14.

### 2026-12-14 — Delay-equalizer synthesis (roadmap #15 complete)

| Item | Commit | What shipped | Verification anchor |
|---|---|---|---|
| #15 Equalizer-to-target | 3de17e7 | `design_delay_equalizer` + `EqualizerReport` + `DelayEqualizerError` in `allpass.py`: bounded least squares over (ω₀ᵢ, Q, C) with seeded multi-start (post-optimisation best-of); residuals = τ_filter + Σ τ_sections − C on a dense in-band grid; cascade stays exactly all-pass so magnitude is untouched; per-section delay shares; refusal above `max_rms_pct`. | \|H\| = 1 to 0 over the band; total delay tracks C within 2% rms (narrow BP 1.07%, LP N=5 0.55%); wide BP needs more sections (n=4: 2.75% vs n=2: 7.43%); two genuinely infeasible bands refuse with numbers; seed-deterministic; seeds clipped into bounds. |

Two optimizer bugs were caught by the verification stack and fixed, not
shipped: restarts selected by *pre*-optimisation residual (threw away good
starts; the "infeasible" wide band was in fact equalisable), and an
unclipped geometric seed whose Q fell below the bound (scipy raised on the
initial guess).

### 2026-12-14 — Tow-Thomas (Thomas) biquad (roadmap #14)

| Item | Commit | What shipped | Verification anchor |
|---|---|---|---|
| #14 Tow-Thomas biquad | a6fe8b8 | `TowThomas` + `tow_thomas()` + `tow_thomas_poles()` in `topology.py`: three-op-amp loop (lossy summing integrator A1, R3∥C1 feedback → lossless integrator A2 → inverter A3, closed through R2); BP at A1, LP at A2 (non-inverting) + A3 (inverting) — MT-205's "in phase / out of phase" pair; no HP output (documented — costs a 4th op-amp). Synthesis inverts the closed forms: R1 = Q/(ω₀·cap·bp_gain), R3 = Q/(ω₀·cap), R2 = lp_gain·R1, R4 = 1/(ω₀²·R2·cap²), R5 = R6. | **Cornerstone**: the three KCL equations at the virtual-ground nodes assembled as a 3×3 complex linear system and solved numerically over six decades — closed forms match to ~1e-15, for R5 = R6 *and* general R5 ≠ R6 (algebra checked against the circuit, not itself). BP/LP numerators match the published Tow-Thomas forms −s/(R1C1), −R6/(R1R4R5C1C2) (NAOTA 2012); lineage Tow 1968 / Thomas 1971 / MT-205. Poles: Butterworth Q = 1/√2 at ±135° exactly; pair formula Q > ½, real below (double at ½); LHP to Q = 100. Synthesis round-trips ω₀/Q/BP centre/both LP DC gains to 1e-12; centre gain = −R3/R1 exactly (C1 cancels). −3 dB bandwidth identity; HF asymptote 1/(ωR1C1). Sensitivity anchors: S_R6(ω₀) = +½, S_R3(Q) = +1, S_C1(Q) = S_R6(Q) = +½, S_R2/R4/R5/C2(Q) = −½, centre-gain S_R3 = +1 / S_R1 = −1 / rest 0. MC: 8-element walk, zero-tol identity. |

Honesty caught by the tests: the first docstring claimed "R3 sets Q alone
(gains independent of R3)" — false for the BP centre gain (−R3/R1 rides
along).  MT-205's *sequential* tune-frequency/Q/gain procedure exists
precisely because the knobs are not orthogonal; the docstring and tests now
state the true dependencies (R3 trims Q with BP gain riding along; R1 scales
both gain families; R4/R2 set ω₀ with Q ∝ 1/√ coupling; uniform cap scale
moves ω₀ alone; R5 = R6 inverter ratio cancels everywhere).

Also en route: the bootstrapped twin-T formula Q = (1+R5/R4)/4 (MT-225) is
**cited but unverified** — buffered and unbuffered nodal derivations do not
reproduce it (buffered gives Q = 1/(4−2k) ≤ ½); left open pending the exact
connectivity, recorded in the twin-T row (6fd7951).  The Akerberg-Mossberg
biquad's ω₀/B anchors *were* verified numerically against Biolková/Biolek's
published example (f₀ = 100.739 kHz vs 100.7 kHz; Q = 5.013 vs 5.01) but
its single-ended connectivity is not yet pinned down to shipping standard —
left open, not stubbed.

**Next: Tier 2 continues** — Akerberg-Mossberg biquad (#14, connectivity
first), resonant-arm elliptic/Cheb2 synthesis (the remaining half of #9),
ladder synthesis variants (Norton/π/T/Kuroda), asymmetrical bandpass /
multi-band.

### 2026-12-14 — LC ladder transforms: Norton / π↔T / splitting / scaling (roadmap #16)

| Item | Commit | What shipped | Verification anchor |
|---|---|---|---|
| #16 Norton transformation | 089b10f | `lc_transforms.py` — `norton_transform(ladder, index, ratio, side=…)`: series arm Z → π of like reactances (Z_A = nZ/(n−1), Z_B = nZ, Z_C = −n²Z/(n−1); C: CA=C(n−1)/n, CB=C/n, CC=C(1−n)/n²; L: CA=Ln/(n−1), CB=Ln, CC=Ln²/(1−n)) with everything right of the arm + R_L scaled by n²; `side="source"` mirrors via reverse→transform→reverse (R_S scaled — the classical source-resistance scaling / zigzag Norton operation). Negative branches absorb into same-family lossless shunt neighbours or the transform **refuses** (unrealizable negative residual); `NortonTransform` report carries raw branch values + absorption flags. | **Theorem (derived + tested)**: M′ = [[A/n, nB], [C/n, nD]] for ANY left/right networks (π ABCD = diag(1/n,n)·[[1,n²Z],[0,1]] via the identity Y_A(1+nZ·Y_C)+Y_C = 0; right-scaling conjugates by diag(n,1/n)) ⇒ Z_in unchanged ⇒ **S11, S21, G_T pointwise identical**, H′ = n·H (load) / H/n (source), delivered power invariant. Checked on `ladder_abcd` at complex s to 1e-12; S-invariance <1e-12 over sweeps; **published G3OTK anchor reproduced exactly**: series C 8.93 p, n=√2.2 → branches 2.9094/6.0206/−1.9615 pF (published 2.91/6.02/−1.96), absorbed 238.31/109.13 pF (238.3/109.1), scaled L 2.2 µ + R_L 5588 Ω (2.2µ/5588). Source side: R_S′=n²R_S, S11/S21 identical (⇒ S22 too, lossless reciprocal S22=−S11), H′=H/n. |
| #16 Star-delta π↔T | 089b10f | `pi_to_t`/`t_to_pi`: three like **lossless** reactances in shunt–series–shunt / series–shunt–series windows; L: L₁₂=L_l+L_r+L_lL_r/L_g family; C: C₁₂=C_lC_r/(C_l+C_r+C_g) family (delta→star: L product-of-adjacent/sum, C pairwise-sum/opposite). Lossy arms, mixed families, composites, short windows all refuse. | First-principles 3-terminal **Y-matrices** (Δ direct, Y Kron-reduced at the star node) at two complex s, both families, both directions, <1e-10·scale; value round-trips 1e-12; S11/S21 identical <1e-12 on real ladder sections (C π on the G3OTK ladder, L π on a 3-element ladder). |
| #16 Splitting + scaling | 089b10f | `split_element` (n identical arms sharing the immittance: series L→n×(L/n,R_s/n), series C→n×nC, shunt C→n×(C/n), shunt L→n×(nL,nR_s); composites refuse); `scale_impedance` (L·k, C/k, R_s·k, R_S/R_L·k — composites keep f₀); `scale_frequency` (all L,C ÷k — S_new(k·f)=S_old(f), cutoff/band ×k). | Split: S-identity <1e-13 for every pure kind × {3,4}, element/order/termination bookkeeping exact. Impedance scale: S-invariant <1e-13 + **end-to-end `verify_butterworth`** still passes on the scaled N=5 ladder (same G_T ⇒ same error <1e-12); composite resonances invariant 1e-12 over k∈{0.5,2.5,10}. Frequency scale: S_new(kf)=S_old(f) <1e-13 + Butterworth re-verification at the new cutoff. Norton∘split composition stays invariant. |

Honesty caught by the tests (again): the first cut absorbed **inductor**
branches by linear value addition — wrong; parallel inductances combine as
admittances (1/L = 1/L₁ + 1/L₂: 200 µ ∥ −8 µ = −8.33 µ, *not* 192 µ).  The
L-family ABCD/S-invariance anchors failed loudly (diff ~10³), the fix
(`_absorb_shunt`, family-aware, lossy-neighbour and singular-combination
refusals) is now pinned by hand-computed absorbed values (1 µ∥3 µ = 0.75 µ;
4.5 µ∥−9 µ = 9 µ; 1 µ∥−2 µ = 2 µ).  Capacitor absorption (plain addition)
was always right — the G3OTK anchor never caught the L-family bug because
its π is all-capacitor.

Structural finding worth recording: in a strictly alternating LP/HP ladder
the neighbours of a series arm are always opposite-family shunts, so the
negative π branch can never be absorbed — Norton on a plain Butterworth
ladder **refuses at every position and ratio** (tested).  That is why
classical source-resistance scaling adds a matching shunt reactance before
performing a Norton transformation — the same-family shunt must exist
first.  Kuroda/Richards stay open: both convert between lumped elements and
distributed transmission-line stubs/90° segments (Matthaei, Young & Jones),
outside the lumped chain model.

Suite: **1067 passed, 14 skipped, 0 warnings** (+37).

**Next: Tier 2 continues** — resonant-arm elliptic/Cheb2 synthesis (the
remaining half of #9), Akerberg-Mossberg biquad (#14, connectivity first),
asymmetrical bandpass / multi-band (#12), user stopband / transmission-zero
placement (#13), singly-terminated LC variants + complex terminations
(rest of #16).

### 2026-12-14 — Akerberg-Mossberg biquad (roadmap #14)

| Item | Commit | What shipped | Verification anchor |
|---|---|---|---|
| #14 Akerberg-Mossberg biquad | d78a62d | `AkerbergMossberg` + `akerberg_mossberg()` + `akerberg_mossberg_poles()` in `topology.py`: the canonical 1974 AM (Akerberg & Mossberg, IEEE TCAS-21 75-78) in Raut & Swamy Fig. 8.29 notation — A1 lossy summing integrator (Vi→R, feedback R1∥C1, loop-back Vo2→R2) → **BP**; A2 integrator (r, C2) + A3 inverter (r2, r1) = **matched Miller pair** → **LP** (Vo2, inverting) + internal LP2 (Vo2i, 180° apart when r1=r2).  Synthesis enforces the matched pair (the topology's defining constraint — SNAA287 §3 stability, equal and opposite outputs), giving symmetric ±lp_gain like TT's R5=R6: R1 = Q/(ω₀·cap), R = R1/bp_gain, R2 = lp_gain·R, r = r1 = r2 = 1/(ω₀²·cap²·R2).  `montecarlo.stage_elements` prefix check made case-insensitive so the literature's lowercase r/r1/r2 join MC + sensitivity (no pre-existing stage has lowercase r*/c* fields; TT suite unaffected). | **Cornerstone**: the three KCL equations at the virtual-ground nodes as a 3×3 complex linear system over six decades — closed forms match the nodal solve to **~2e-15**, synthesized *and* fully general (unmatched r1≠r2, arbitrary C1≠C2): algebra checked against the circuit, not itself.  The closed forms **are** the published eqs. 8.37a/b (D = s² + s/(R1C1) + r1/(C1C2·r·r2·R2); H_BP = −(s/(RC1))/D; H_LP = −(r1/(C1C2·R·r·r2))/D).  External anchors: equal-element design reproduces the Carter SLOA058 / TI SNAA287 rules exactly (ω₀ = 1/(Re·C), Q = R1/Re, BP centre = Q, LP DC = −1; their R=7.86k/C=100p → f₀ = 202.5 kHz ≈ their ~200 kHz); the Biolková ICT00 example reproduces via the ideal-model equivalence **AM ≡ Tow-Thomas relabelled** (R↔R1_TT, R1↔R3_TT, R2↔R2_TT, r↔R4_TT, r2↔R5_TT, r1↔R6_TT) — f₀ = 100.74k vs paper 100.7k, Q = 5.013 vs 5.01, B = 20.10k vs 20.1k — and the equivalence itself is tested transfer-for-transfer to 1e-13.  Poles: Butterworth Q=1/√2 at ±135° exactly; pair formula Q>½, real below (double at ½); LHP to Q=100.  −3 dB bandwidth identity; HF asymptote 1/(ωRC1).  Sensitivity anchors: S_r1(ω₀)=+½, S_R1(Q)=+1, S_C1(Q)=+½, centre gain = −R1/R (S_R1=+1, S_R=−1, rest 0); R2 non-orthogonality (ω₀, Q ∝ 1/√R2) pinned by test.  43 tests; suite **1122 passed, 14 skipped**. |

Topology-pinning history worth recording: several secondary references
describe the Miller-integrator concept without unambiguous node tables, and
TI/Carter figure text and the Biolek VIV-graph extractions were garbled on
connectivity.  Resolution: **Raut & Swamy, "Modern Analog Filter
Analysis and Design" §8.6.1.3 (open PDF)** gives the complete ideal-op-amp
derivation with element names and the published VTFs; connectivity was
reconstructed from (a) the element list, (b) NSZS00's "every element has one
terminal at a virtual-ground node" property, and (c) VTF matching — the
hand-derived nodal solution reproduces eqs. 8.37a/b *exactly*, and the
competing loop variant (feedback taken from A2's output instead of A3's)
yields **right-half-plane poles** — unstable, excluded by that argument
alone.  The Miller pair's finite-gain error-cancellation (the topology's
raison d'être, Raut & Swamy §8.6.2) requires finite-gain modelling — out of
scope for the ideal model used throughout `topology.py`, documented not
silently dropped.  HP/notch feed-forward variants (SNAA287 Fig. 1, Carter
Figs. 27-30, three-capacitor notch) stay open: connectivity not pinned from
public sources to shipping standard.

Suite: **1122 passed, 14 skipped, 0 warnings** (+43 AM; +12 from the #9
closure-section tests pending in the working tree).

**Next:** close roadmap #9 (elliptic/Cheb2 LC chain realizability — closure
experiments re-running against the corrected N_R target), then Tier 2:
asymmetrical bandpass / multi-band (#12), user stopband / transmission-zero
placement (#13), singly-terminated LC variants (rest of #16).

### 2026-12-14 — Frequency-asymmetrical bandpass: LP·HP cascade (roadmap #12, first half)

| Item | Commit | What shipped | Verification anchor |
|---|---|---|---|
| #12 asym-BP (core) | ef1f61f | `--asym` on `design`: the passband edges need not be geometrically symmetric, so the prototype is an **LP·HP cascade** — `order` = LP leg, new `order_hi` = HP leg, each an independent Butterworth / Chebyshev-I all-pole section (the two legs' cutoffs are f1 and f2); ZPK product in `prototype.py`, prewarped digital path, `spec.py` gains `order_hi` + `asymmetric`; auto-order honestly refuses (no closed-form asym-BP order selection), and `--lc` / `--components` refuse (a cascaded asymmetric response is not a symmetric-terminated LC chain nor stage-decomposable into the shipped all-pole banks).  40 tests (`tests/test_asym_band.py`): edge placement (−Rp at f1 from the LP leg, −Rs-side behavior from the HP leg), leg-order independence, digital bilinear exactness, refusal paths, GUI-free CLI matrix | LP-leg −Rp at f1 and HP-leg cutoff at f2 to 1e-12; cascade \|H\| = \|H_LP\|·\|H_HP\| pointwise; equal-order/equal-cutoff degenerate case ≡ symmetric BP to machine precision; auto-order/`--lc`/`--components` refusals quoted |
| #12 asym-BP (GUI) | 97bfcf6 | `main_window.py`: asymmetry checkbox, `--order-hi` spinbox (enabled only with asym + Butterworth/Cheb-I), visibility/help wiring incl. the context-help `?` popup text; 5 GUI tests incl. the all-tabs render | offscreen render of every canvas with asym active; help text pinned |

Suite after both: **1167 passed, 14 skipped**.

Remaining half of #12: stage-bank synthesis for asym-BP (so `--components`
applies), cheb2/elliptic legs, and multi-band / diplexer responses.

### 2026-12-14 — Elliptic/Cheb2 LC: verdict FLIPPED — odd n IS realizable (roadmap #9, closed for order 3)

| Item | Commit | What shipped | Verification anchor |
|---|---|---|---|
| #9 corrected theorem + synthesis | d631ed3 | `lc_elliptic.py` rewritten — **retraction**: the b2fae65 "not realizable, order ≥ 2" verdict was an artifact of (a) a wrong component census (the forced family is k tuned resonators + **k+1** pure arms = 3k+1 components — the extra freedom lives in S11's reflection poles at the zeros while S21's denominator stays degree n; the system is **square**, n vs n, not over-determined), (b) multi-start optimizers stalling ~1e-4 from exact solutions on near-degenerate quadratics (discriminants ~1e-14), and (c) an `s = 2jω` bug in the re-verification script that voided every engine rejection.  Shipped: exact closed forms for the order-3 π [C₁][tank][C₃] and its impedance-dual T [L₁][slc][L₃] (S-quadratic S²−(2d₁/d₀)S+2(d₂−gain)/d₀; C = S·gain/(2(d₂−gain)); L = 2d₁/d₀−S; C₁C₃ = C(2d₃/gain−S); tuning L·C = gain/d₀ = 1/w_z² automatic), stable-quadratic handling (disc>0 however small → true distinct roots; −tol≤disc≤0 → exact double root at d₁/d₀; genuinely negative → refuse), `stopband_lc_ladder()` with an internal ABCD engine gate (<1e-6, achieved ~1e-11) that refuses rather than ships an unverified ladder, corrected family census `(k, k+1, n, n)`, and **even-n structural impossibility proofs** (elliptic: S21(0) = H(0) = 10^(−Rp/20) = 0.944061 ∉ {0,1} but every equal-termination chain has S21(0) ∈ {0,1} exactly — DC: L short, C open; Cheb2: S21(∞) = gain = 10^(−Rs/20) = 0.01 ∉ {0,1} while DC-transparent chains force all-resonator HF behavior S21(∞) ∈ {0,1}).  Tests rewritten 53 → 86 | π elliptic (0.5/40): C₁=1.5172363116, L=1.0131450516, C=0.1025032149, C₃=1.5172364149 — identity 1.3e-11, engine G_T rel 1.8e-11; (0.1/60): 4.4e-11 / 2.0e-11; **Chebyshev-II n=3 (rs=40) is an exact double root** (C₁=C₃=2.8384938607, L=5.6769877215, C=0.1321123167, disc ~1e-13): 1.9e-10 / 1.5e-10; T duals identical through duality; S21(0) = 1.000000000000 everywhere; all 8 configs (LP/HP × π/T × family) engine-gated <1e-8 (achieved ~2e-11); LP tank resonates at f₀ = w_z·fc, HP at fc/w_z (1e-9); suite **1200 passed, 14 skipped** |
| #9 CLI wiring | 0a7c6f9 | `_print_lc`'s elliptic/Cheb2 branch dispatches through `_stopband_lc()`: odd-n LP/HP order-3 `--lc` prints the ladder + ABCD verification line + the tuned-tank resonance note (LP f₀ = w_z·fc; HP fc/w_z), then falls through to finite-Q / E-series / MC / Touchstone / SPICE; everything else prints the shared structural/roadmap refusal (`_refusal_text` — one source for exception and public message, they cannot diverge) | `design --approx elliptic --type lowpass --order 3 --cutoff 1000 --lc` → C = 4.82951 µF, tank 8.06235 mH ∥ 326.278 nF at f₀ = 3.1031 kHz, "verified ... to 1.2e-11 (S21(0) = 1)"; even-n/band/order-5/order-1 refusal texts pinned end-to-end |

Family sweep (`.analysis/scratch_family_sweep.py`, fixed engine): odd-n π/T
systems stay exact at **n=5** for both elliptic spec pairs (residuals
1e-12…7e-12 vs structural floors 1e-3…3e-3 for the mixed/terminal-resonator
families — the degree argument confirmed numerically); Chebyshev-II n=3's
16-sequence enumeration finds π/T exact plus four 4-/5-arm variants at
~2e-12 (extra realizations — engine-verification of those is follow-up).
The n≥5 **closed form** and the band (LP→BP) transform are the remaining
#9 work; order 3 LP/HP is shipped and CLI-wired.

**Next:** n≥5 closed-form generalization (5-arm π, square 5×5 system —
sweep-verified numerically), band forms via the LP→BP transform, then Tier
2: user stopband / transmission-zero placement (#13), singly-terminated LC
variants (rest of #16), asym-BP second half + multi-band (#12).

### 2026-12-14 — Elliptic/Cheb2 LC order 5: deterministic numeric solver (roadmap #9, n≥5)

| Item | Commit | What shipped | Verification anchor |
|---|---|---|---|
| #9 order-5 solver | 19c9fb0 | `lc_odd_n_numeric()` in `lc_elliptic.py`: the 5-arm square system (k=2 tuned resonators + 3 pure arms; 5 unknowns vs 5 coefficient equations of `P·gain·N_R ≡ 2·D_T·Q`) has no compact closed form, so it ships as a **deterministic solver** — fixed seed (3), physics-structured start + 40 log-uniform draws per resonator-tuning assignment (ascending zeros, then the mirror), `least_squares` on the exact cascade identity (`_ladder_xi`, ported from the extraction runs), a tighter-tolerance **polish** pass (near-degenerate quadratics stall TRF at ~1e-7 without it), positivity filter, and the **ABCD engine as final arbiter** (<1e-6 relative + S21(0)=1) before anything ships.  T = **impedance dual** of π in normalized units (shunt C ↔ series L at equal value; tank (L,C) ↔ slc (C,L)) — exact at n=3 (the closed forms share the quadratic), verified numerically at n=5 (independent solves agree ~1e-6; the dual path reproduces the π engine error to the digit); dual is engine-gated like any candidate, independent bounded T solve as fallback.  `stopband_lc_ladder` now synthesizes n=3 (closed form) **and n=5 (solver)**; `_refusal_text`/`elliptic_lc_refusal` updated (n=5 "shipped"; n≥7 budget text; band text points at order 3/5); CLI `--lc` on odd order 5 LP/HP works end-to-end.  Tests 86 → 114 | Engine (normalized): elliptic (0.5/40) π/T **3.9e-11**, (0.1/60) **1.6e-7**, cheb2 (rs=40) **5.7e-8**, S21(0)=1.000000000000 everywhere; full spec set synthesizes in **~2s**; pinned π values (3 specs, rtol 1e-6), determinism (same seed → identical dict), tuning invariant L·C·wz²=1 (1e-9), π↔T duality, 8 engine-verified ladders (2 families × LP/HP × π/T), LP/HP denormalization + resonance anchors (LP tanks at w_z·fc, HP at fc/w_z — CLI: elliptic LP tanks 1312.6/1879.96 Hz verified 3.9e-11; cheb2 HP 951.057/587.785 Hz verified 5.7e-8); suite **1228 passed, 14 skipped** (33s) |

Solver-design notes worth keeping: (a) **bounded vs unbounded TRF are
complementary** — unbounded π converges for every verified spec (≤ start
#2), bounded T does (start #37 worst case), unbounded T exhausts its whole
budget on the Chebyshev-II targets (~400s, zero passes) — hence the π-first
+ dual strategy with a bounded independent-T fallback; (b) a **quality scan**
(keep scanning for engine <1e-8 after a marginal first pass) was measured
and **dropped**: minutes of extra runtime on the cheb2 targets buys
1e-7 → 1e-9, both orders of magnitude below any physical component
tolerance — first-pass shipping keeps synthesis fast and deterministic;
(c) **order ≥ 7** got a full-budget probe (41+41 starts × both assignments,
seeds 3 and 20260717): identity floors at ~1e-5 — reported as a
solver-budget limit and open question, *never* as a proof (the
correction-history lesson from the old false "impossibility").

**Next:** Tier 2: user stopband / transmission-zero placement (#13),
singly-terminated LC variants (rest of #16), asym-BP second half +
multi-band (#12).

### 2026-12-14 — Elliptic/Cheb2 LC band forms: the LP→BP/BS transform of the odd-n π/T ladder (roadmap #9, band)

| Item | Commit | What shipped | Verification anchor |
|---|---|---|---|
| #9 band forms (core) | 57b1b9e | `band_transform` now accepts **resonant-arm prototypes** (the elliptic/Cheb2 odd-n π/T ladders), not just plain g-value ladders.  A prototype tank/slc tuned to w_z maps to a **Foster-I pair** of band resonators: substituting the mapping's complex extension Ω(s) = (s²+w0²)/(B·s) [BP] / B·s/(s²+w0²) [BS] into the arm immittance gives a 4th-order reactance K·s·(s²+w0²)/[(s²+p1²)(s²+p2²)] whose poles are the two **band images w±** of w_z (BP quartic LC·x²+(2LC·w0²+B²)x+LC·w0⁴; BS x²+(2w0²+LC·B²)x+w0⁴; both p1²p2² = w0⁴ — geometric symmetry about the band center — and (p1²−w0²)(p2²−w0²) < 0 — strict interlacing ⇒ every Foster coefficient positive ⇒ passive).  K follows the arm's impedance/admittance duality: Z: B/C (BP), L·B (BS); Y: B/L (BP), C·B (BS).  Public `stopband_band_ladder(n, approx, r0, f1, f2, response, rp, rs, topology)`: normalized prototype via `stopband_lc_ladder`, transform, composition gate G_T,band = G_T,proto(Ω) < 1e-8 dB (BS center masked like `verify_band`).  Order convention fixed: realized order = 2·proto.order (mapping 2-to-1 on poles); resonant prototypes carry 2n+2k elements against 2n poles | Engine: all 10 configs (elliptic/cheb2 × n=3 closed + n=5 solver × π/T × BP/BS) compose to **≤1.8e-10 dB** over 50k-point grids; band zeros land **exactly** at the closed-form images (resonator match rtol 1e-9, e.g. n=5 elliptic [900,1100]: 824.596/872.348/1134.87/1200.59 Hz); **band edges are the first −Rp/−Rs points** (−0.5/−40 dB to 8e-8 dB = the n=5 solver floor); unitarity ≤3.3e-15; full synthesis ~2s.  Tests 93→132 (+39): composition+losslessness, exact alternation censuses, three-leg zero-location proof, edge anchors, refusals, DC/∞ behavior |
| #9 band forms (CLI) | 0228f7a | `verify_stopband_band` (defining band spec \|gain·N_R/D_T\|²(Ω) from `stopband_target` — pure target data, log domain; its first bug caught by its own tamper test: gain is squared inside the magnitude-squared → 20·log10(gain), constant −11.05 dB off).  CLI `_stopband_band_lc`: odd-n ≤5 band `--lc` synthesizes end-to-end (describe + measured spec error + edge anchor + Foster resonator frequencies = images w±, plain-arm w0 composites filtered); `_refuse_stopband_lc` deleted (even-n/n=1/n≥7 refusals flow through `stopband_band_ladder`'s StopbandLCError); `lc_elliptic` band refusal text flipped roadmap→shipped | CLI anchors: elliptic BP n=3 [900,1100] verified **2.8e-10 dB** (resonators 731.944/1352.56 Hz = closed-form images); n=5 **1.7e-10 dB**; cheb2 BS n=3 [500,2000] **7.9e-10 dB**, 542.905/1841.94 Hz, edges −40 dB; even-n band refusal quotes the DC obstruction.  Suite **1273 passed, 14 skipped** |

Design notes worth keeping: (a) the mapping's **complex extension** is the
subtle bit — the real-frequency forms Ω(w) = (w²−w0²)/(Bw) / Bw/(w0²−w²)
become (s²**+**w0²)/(Bs) / Bs/(s²**+**w0²) when substituted into immittances
(the sign flip is what makes plain arms' L·C products land exactly on 1/w0²
and the transformed tanks' Foster coefficients positive); the module's own
plain-arm formulas pinned the convention during re-derivation.  (b) **order
vs element count** diverge for resonant prototypes (2n poles, 2n+2k
elements — tank reactances cancel pairwise): `LCLadder.order` stays the
pole count, as documented.  (c) window-dip thresholds are **residue-
dependent** (quadratic rise away from a zero's float singularity — measured
2.5e-10 worst case at ±0.5%); the sharp zero-location proof is the
resonator-frequency == image-set match, not the dip depth.

**Next:** Tier 2: user stopband / transmission-zero placement (#13),
singly-terminated LC variants (rest of #16), asym-BP second half +
multi-band (#12).

### 2026-12-14 — Transmission-zero placement: the verified active-cascade engine (roadmap #13)

| Item | Commit | What shipped | Verification anchor |
|---|---|---|---|
| #13 SK-HP numerator fix | 87132c3 | `topology.py`: the Sallen-Key HP docstring carried `H = K·s²/D` without the R1R2C1C2 factor — dimensionally wrong (implied HF gain K·w0² diverges with w0 instead of equalling K).  A 3×3 nodal solve of the actual circuit pins the true form `K·R1R2C1C2·s²/D`; the pole-only tests could not see a numerator scale, so the bug survived until the notch cascade needed the LP+HP sum to land its zeros at ±j·w0 (with the old form they landed at s² = −1).  `h(s)` added to both SK classes (transfer straight from component values). | Nodal LP/HP transfer match to 1e-10 over two decades (HF endpoint at 1e11 rad/s pins the scale); `bandstop_pair` sum ≡ documented `K(s²+w0²)/D̃` notch; dead `or True` assertion removed |
| #13 cascade engine + CLI | 94d7513 | `active_cascade.py`: **one construction replaces every per-family `--components` recipe**, for every response the analog prototype supports.  `NotchSection` = two Sallen-Key sections sharing identical R/C/K (one denominator D̃) summed by an inverting summer — `H = −K(Rf/Ra + Rf·a0·s²/Rb)/D`; zeros at ω_z = ω0·√(Rb/Ra), set by the summer resistor ratio **independently of the poles** (the decoupling is the whole trick); 3 op-amps.  `FirstOrderHP` (passive CR) = origin zero + real pole — the stage the old odd-order HP recipe lacked.  `GainStage` = inverting / non-inverting / buffered-divider, polynomial taken from the *resistors* (a tampered Rf fails verification like a tampered Rb).  Structural assignment: origin zeros ↔ real poles → CR; axis zero pairs ↔ complex pole pairs → notch; leftover pairs → SK-HP / MFB-BP / SK-LP / RC; the gain stage closes the identity exactly via the leading-coefficient ratio (no s0 evaluation).  MFB centre gain **solved** for R2 > 0 (gain < 2Q²) — the asym-BP's low-Q HP-leg pair needs it.  CLI: `--components` routes every family (elliptic/Cheb2 included; asym-BP now synthesizes too) and prints stages + verified metrics + op-amp count; `--notch-hz F1,F2,...` / `--notch-q` append user jω zeros to the prototype (exact ±j·2πf zeros hosted by SK pole pairs) so printout/TF/response/stages all reflect them; validated early (exit 2), requires `--components`. | Three-leg `verify()` gates every output: coefficient identity G·Π N·P ≡ gain·Z·Π D (the rigorous leg), multiplicity-aware root sets (band-stop carries n-fold zeros at ±jω0; np.roots resolves m-fold roots only to ~eps^(1/m) — measured 6e-4 at m=5), response grid masked at deep nulls.  **83 of 84 family configs** (7 approximations × n=3/4/5 × LP/HP/BP/BS — the exception, cheb2 n=3 wide-band BS, is the documented structural refusal, covered by its own test) **plus both asym-BP legs** synthesize + verify at ~1e-16 identity; **tamper test**: Rb or Rf off 1–2% → loud refusal; structural refusals with reasons (complex zeros, kz>kp — cheb2 BS n=3 wide band leaves 2 real poles + 3 zero pairs, RHP/jω poles, non-conjugate sets, zero gain, Q ≤ 0.5, resistor ranges).  60/180 Hz Q=10 notches on a 1 kHz Butterworth LP: nulls < −100 dB, passband kept to ~0.02 dB.  139 new tests; suite **1421 passed, 14 skipped** |

Design notes worth keeping: (a) the **gain stage solves the leading-coefficient
ratio** G = gain·Πlc_D/Πlc_N — exact, no polynomial evaluation at a trial s0 —
because the section numerators carry the prototype's zeros and its denominators
its poles, so both cross-multiplied sides are the *same* polynomial up to that
ratio.  (b) The engine's own `verify()` runs before `active_cascade` returns —
an unverified cascade never escapes; a verification failure means a bug (the
construction is exact by algebra), so it raises rather than ships.  (c) The
**MFB centre gain is a free parameter** the closing gain stage re-balances, so
the engine solves `gain = min(1, 0.9·Q²)` to keep R2 positive for *every* Q —
the hardcoded gain=1 the old recipe used fails for the low-Q (0.618) pair of a
Butterworth HP n=5 leg.  (d) The old per-family recipes were not merely
incomplete but **wrong** where they ran: Butterworth HP n=3 via the old recipe
carried 2 of 3 origin zeros and rolled off −78 dB at 1e8 rad/s where the target
is flat; band-stop notches sat at each section's own ω0 rather than the
prototype's zeros; no recipe normalized gain.  All now flow through the one
verified engine.

**Next:** Tier 2: singly-terminated LC variants (rest of #16), asym-BP
cheb2/elliptic legs + multi-band (#12), active-stage SPICE export.

### 2026-12-14 — Singly-terminated Butterworth LC ladders (roadmap #16)

| Item | Commit | What shipped | Verification anchor |
|---|---|---|---|
| #16 singly-terminated Butterworth LP/HP | 9e0f0cb | `singly_terminated.py`: the two voltage-driven singly-terminated configurations — **zero-impedance voltage source** (`side="load"`: R_S = 0 ideal source, R_L = r0; the shorted source absorbs input shunts, so the ladder **starts series**) and **open-circuit load** (`side="source"`: R_S = r0, R_L = ∞ — unloaded or reactive load absorbed by the last element; the open absorbs output series elements, so the ladder **ends shunt**, odd n therefore starts shunt).  Synthesis is **exact Cauer method I, not fitted**: \|H\|² = 1/(1+w^2N) forces the ladder denominator A+B (load) / A+C (source) to equal B_N(s) — unique polynomial spectral factor (P·P⁻ = 1+w^2N ⇒ P = ±B_N), sign fixed by P(0) = 1; **ladder parity** (A, D even / B, C odd — induction over the chain) splits that into A = even(B_N), B/C = odd(B_N); the driving-point immittances **Z_out = B/A** (source shorted, seen from the load) and **Z_in = A/C** (load open, seen from the source) are **exact reciprocals**, and their continued-fraction quotients — each a pure positive multiple of s for an LC reactance function — read off every g-value.  Highpass = element-wise dual v → 1/(v·wc²).  Endpoint identities **g = sin(π/2N)** near the termination and **g = N·sin(π/2N)** at the input end (exact for all N tested; interior g-values have no simpler closed form — the CF is the closed form).  CLI: `design --lc --st {load,source}` (Butterworth LP/HP; exit-2 refusals for band, other families, and — the honesty leg — `--lc-q/--lc-eseries/--lc-mc/--lc-s2p/--lc-spice`, all G_T/S-parameter tools that are **undefined** for this termination: two-port S-parameters are not defined for zero/infinite port impedances; the verified metric is \|H\| = \|V_out/V_src\`).  `STLadder` structural gates: start-series / end-shunt / alternation / kind mapping / positivity / order-count, each with a reason-carrying refusal. | **Independent anchors, all pinned**: hand-derived N≤3 closed forms (N=2 load [√2, 1/√2]; N=3 load [3/2, 4/3, 1/2], source [1/2, 4/3, 3/2] — each re-derived twice by coefficient match and nodal check); the endpoint identities to 1e-11; the **mirror theorem** g_source(n) == reverse(g_load(n)) for n=1..30; \|H(fc)\|² = 1/2 to 1e-12; −20N dB/decade slope; **ABCD re-analysis through the shared `ladder_transfer`** (the same verified machinery as `lc.py`) over four decades: ≤ 2e-12 dB for N ≤ 14, 5.5e-11 at N=20, 2.6e-10 at N=24, 3.1e-8 at N=30, 7.1e-5 at N=40.  The growth tracks max\|B_N coef\| (5e6 at N=30) — inherent to double-precision B_N (coefficients are algebraic irrationals; no exact rational recurrence exists — checked via M(u)²−uK(u)² = 1±u^N), so the **default verify tolerance is order-aware** (strict 1e-9 dB to N=20, scaling by max coef/1e4 beyond) and the **measured error is always printed** — fidelity never masked.  Tamper test: +1% on L1 → loud refusal.  A numerical detour is documented in the module history: coefficient-matching fsolve solved N≤9 but failed N=10 on conditioning — the CF replaced it (exact polynomial arithmetic, all N, ~1000× tighter).  69 new tests; suite **1490 passed, 14 skipped**. |

Design notes worth keeping: (a) the parity induction is what makes the split
*exact* — without it, matching coefficients would mix A/B/C/D and the CF would
have no well-defined starting immittance; (b) the invert-first rule in the CF
(deg num < deg den ⇒ start shunt) is not a special case but the structural
rule itself: it *is* "odd-n source side starts shunt / even-n load side ends
shunt" falling out of the degree interlacing of odd(B_N)/even(B_N); (c) the
load-side Z_out expansion yields quotients load-end first (hence the reverse),
the source-side Z_in expansion input-end first — the mirror theorem is the
reciprocal relation Z_in = 1/Z_out showing up in the arithmetic; (d) this is
the foundation classical complementary **diplexer** synthesis builds on
(Zverev: reactive legs calculated assuming a zero-ohm source resistance = the
load-side ST synthesis), so the multi-band/diplexer roadmap item now has its
LC leg engine.

**Next:** Tier 2: asym-BP cheb2/elliptic legs + multi-band/diplexer (#12 —
the ST load-side engine is its leg synthesizer), active-stage SPICE export,
ST band ladders + complex terminations (rest of #16).

### 2026-12-14 — Singly-terminated Butterworth band ladders (roadmap #16)

| Item | Commit | What shipped | Verification anchor |
|---|---|---|---|
| #16 singly-terminated BP/BS | c7cb9ac | `singly_terminated.py`: `STBandLadder` + `st_bandpass`/`st_bandstop` — classical complementary **diplexer leg construction** (bandpass and bandstop legs synthesized from a singly-terminated lowpass prototype assuming a **zero-ohm source resistance**).  No new synthesis math: a Butterworth *band* response **is** the lowpass B_N composed with the band mapping, H(s) = 1/B_N(Ω(s)), Ω = (s²+w0²)/(B·s) [BP] / B·s/(s²+w0²) [BS] — so the ST **lowpass** prototype at (r0, wc = 1 rad/s) goes through the engine-verified `lc_band.band_transform` (the highpass prototype plays no part).  The transform is element-wise on immittances: terminations carry through unchanged (R_S=0/R_L=r0 load side, R_S=r0/R_L=∞ source side), every arm becomes a resonator ringing at **exactly f0 = √(f1·f2)** (BP: series L→series L-C, shunt C→parallel L-C; BS: series L→tank, shunt C→series-LC branch — all L·C = 1/w0²), realized order = 2N (the mapping is 2-to-1).  The two sides realize the **identical H(s)** — the mirror theorem at band level, the networks being duals.  `STBandLadder.verify` re-analyzes \|H\| = \|V_out/V_src\| (G_T/S undefined here — the CLI's G_T-tool refusals extend to bands) against the log-domain composed spec −10·log10(1+\|Ω\|^{2N}) over f1/100..f2·100 with verify_band's bandstop-center masking; the **order-aware tolerance carries over unchanged** — band fidelity is identical to LP fidelity to the last digit (the limiting precision is B_N's coefficients, which the mapping does not touch).  Structural gates: the (side, N) arm pattern mapped to resonator kinds, element count (2N pairs / N composites), positivity, and **every resonator at f0** — a hand-edited ladder that breaks the transform algebra is refused, not printed.  CLI: `--st` now covers bandpass/bandstop (band branch of `_print_lc` hooks `_print_st_lc`; the verified line prints the Ω map + both band-edge dB). | **Independent anchors, all pinned (67 new tests)**: hand-derived N≤2 element values for both sides/responses (N=1 BP load: series L′=r0/B, C′=B/(r0·w0²); N=2 load: the four values from g=[√2, 1/√2]); the **grid-free algebraic identity** H_band(s) = 1/B_N(Ω(s)) at random complex s — worst 5.2e-15 relative over N=1..13, both sides, both responses (this one line is the whole synthesis claim); band edges \|H\|² = 1/2 to 1e-12 (Ω = ∓1 there); bandstop center null; BP geometric symmetry \|H(w0²/w)\| = \|H(w)\|; band mirror H_source == H_load (1.1e-15) + arm-kind duality; denormalization from the LP g-values; \|H\| re-analysis ≤ 1e-9 dB for N ≤ 8 × ratios 1.25/2/10, and 5.5e-11 (N=20) / 2.6e-10 (N=24) / 3.1e-8 (N=30) / 7.1e-5 (N=40) beyond — the LP tolerance law verbatim.  Tamper lesson: the resonance gate catches a bare +1% L edit **at construction** (ValueError), so the verify-layer tamper test scales L×1.01 / C÷1.01 — resonance preserved, impedance level wrong — and the re-analysis still fails loudly. |

Design notes worth keeping: (a) the exploration script's first algebraic
check failed at rel-error ~3 — twice it was the *checker*, not the math:
`float()` on a complex H silently discards the imaginary part, and the s-domain
BS mapping is B·s/(s²+w0²) (at s=jw: B·w/(w0²−w²)), not B·s/(w0²−s²); after
both fixes the identity held to 5e-15 with no change to the module — the
discipline of checking the checker; (b) `band_transform` already accepted
exactly the ST LP arm kinds and passed terminations through unchanged, so the
ST band ladder needed **zero new transformation code** — the increment was the
`STBandLadder` wrapper (gates/describe/verify) + CLI wiring, which is the
payoff of the LP/HP engine having been built on the shared ladder machinery;
(c) the BS ladder is singular at exactly f0 on both sides (Ω → ±inf; the
network's float evaluation there is nan by construction) — verify masks
\|f−f0\| ≤ 1e-11·f0 and the shoulders carry the check, the same rule
`verify_band` uses; (d) with the band legs done, a **complementary BP/BS diplexer**
and **triplexer** now have both their LC engines —
the remaining diplexer work is the RC reflection-compensation tanks and the
shared-port topology (roadmap #12), not new synthesis.

**Next:** Tier 2: multi-band/diplexer assembly (#12 — the ST leg engines are
done), asym-BP second half, active-stage SPICE export, ST complex
terminations (rest of #16).

### 2026-12-15 — Singly-terminated open current source mode (roadmap #16)

| Item | Commit | What shipped | Verification anchor |
|---|---|---|---|
| #16 ST open current source | 895220d | `singly_terminated.py`: `side="current"` — the third canonical singly-terminated mode (**ideal open-circuit current source**, alongside shorted voltage source and open load): R_S = ∞, R_L = r0, LP/HP.  **No new synthesis math — the J-dual of the load side.**  Dualizing every element kind in place (same g-values, same order) conjugates the chain ABCD by J = [[0,1],[1,0]] (in normalized units every series Z and shunt Y is g·s, and J·[[1,Z],[0,1]]·J = [[1,0],[Z,1]]), so M_current = J·M_load·J swaps A↔D, B↔C: the transimpedance requirement C + D = B_N(s) reads off the **same Cauer continued fraction** as the load side's voltage requirement A + B = B_N.  The g-table is shared (`st_lowpass_g(n,"current") == st_lowpass_g(n,"load")`, endpoint identities included); the ladder starts **shunt** — the ideal current source absorbs input *series* elements (they carry the full source current, unobservable in Z_t), the exact mirror of the shorted voltage source absorbing input shunts.  Metric: transimpedance Z_t = V_out/I_src = 1/(C + D/r0) — the only defined quantity for a drive with no EMF; `transfer()` refuses side="current" and `transfer_zt()` refuses the voltage-driven sides (no silently meaningless numbers).  `verify` branches on the side: the current target is the same Butterworth response offset by 20·log10(r0) dB-ohm, order-aware tolerance unchanged.  Band ladders **refuse** side="current" honestly (the band engine's \|H\| metric is undefined for current drive; a transimpedance band verify Z_t = r0/B_N(Ω) must be derived and pinned first).  CLI: `--st current` (LP/HP), G_T-refusal message names the Z_t metric, band+current refused exit 2, verified line prints \|Z_t(fc)\| = 20·log10(r0) − 3.010 dB-ohm. | **Anchors, all pinned (48 new tests)**: the cross-identity **Z_t(current) == r0·H(load-side)** — mode 2 tied pointwise to the *shipped, independently verified* voltage-driven engine (worst 2.9e-15 relative, n≤8 both responses, random complex s; this one line makes the J-duality claim empirical *and* regression-proof against the load side); grid-free Z_t(s) = r0/B_N(s/wc) / r0·(s/wc)^N/B_N(s/wc) (worst 2.3e-15); hand-derived N≤3 element values both responses (n=1: C = 1/(r0·wc) / L = r0/wc; n=3 load-side g [3/2, 4/3, 1/2] dualized → [C 3/2, L 4/3, C 1/2]); Z_t(0) = r0 (LP) / 0 (HP), Z_t(∞) = 0 / r0, \|Z_t(wc)\|² = r0²/2 exactly; dB fidelity digit-for-digit the LP law (4.8e-12 @ N=16, 2.6e-10 @ N=24, 3.1e-8 @ N=30 dB-ohm); shunt-first structural gate; +1% tamper caught by the Z_t re-analysis; CLI pins (C1 = 4.77465 µF / L2 = 10.6103 mH / C3 = 1.59155 µF at r0=50; 34.491 dB-ohm at r0=75). |

Design notes worth keeping: (a) completing all three canonical singly-terminated
modes (shorted voltage source, open current source, and open load) after the
band work turned out to need **zero new math** because the current-driven
realization is the exact J-dual of the load-side construction (and complementary
diplexer legs share one g-table for the same reason); (b) the derivation that made it obvious: for an ideal current
source I_in = I_src and I_out = V_out/r0, so ABCD gives I_src =
V_out·(C + D/r0) — Z_t is the *second row* of the cascade read against the
load, where H is the *first row* read against the source; J-conjugation is
exactly the swap that turns one into the other; (c) **two checker bugs, zero
math bugs** — the exploration script evaluated at `2j·W2PI·f` (double omega:
the dB check "failed" by exactly 20·log10(2) = 6.02 dB asymptotically while
the grid-free identity passed to 4e-13, and the mismatch *shape* — constant
offset, identical slope — is what identified it as an evaluation-point bug,
not a synthesis bug), and the anchor test's `2j·wc` probe put |Z_t(wc)|² at
r0²/5 (the sn = 2j value) instead of r0²/2.  The discipline keeps paying:
when an identity check and a grid check disagree, suspect the grid — and
build identity probes from dimensionless sn·wc, never a hand-rolled
2j·π·f. (d) the current-side g-table being *identical*
to the load side (not reversed like the source side) is a testable
statement and is pinned for n = 1..10 — a future "optimization" that
regenerates g-values per side would break it loudly.

**Next:** Tier 2: multi-band/diplexer assembly (#12 — the ST leg engines are
done for all three modes), asym-BP second half, active-stage SPICE export,
current-driven band ladders (Z_t = r0/B_N(Ω) verify), ST other families +
complex terminations (rest of #16).

### 2026-12-15 — Current-driven band ladders: the J-duality commutes with the band transform (roadmap #16)

| Item | Commit | What shipped | Verification anchor |
|---|---|---|---|
| #16 ST current-driven BP/BS | 45daf42 | `singly_terminated.py`: `side="current"` extended to bandpass/bandstop — **all three canonical ST modes × all four responses now done**.  The key observation: the band transform acts element-wise on *normalized* immittances (series Z/r0, shunt Y·r0), and for BP both arm kinds become g·Ω(s) while for BS both become g·B²/(w0²·Ω(s)) — so dualizing the lowpass prototype (the J-conjugation) and band-transforming **commute**: M_band(current) = J·M_band(load)·J.  Hence Z_t_band = r0·H_band(load) = r0/B_N(Ω(s)) for both responses — zero new synthesis math, the current band ladder is the load-side one read as a transimpedance.  `STBandLadder` grows `transfer_zt` (1/(C + D/r0) via `ladder_abcd` — `ladder_transfer`'s thevenin form diverges at R_S = ∞) and side-branched transfer/transfer_db/verify/describe: the current target is the same composed band spec + 20·log10(r0) dB-ohm, the bandstop-f0 masking and the order-aware tolerance carry over unchanged.  The arm-pattern gate learned the current rule: `start_series = (side=="load") or (side=="source" and order even)` — the current band **always starts shunt** (input series elements are absorbed by the ideal current source), unlike the source side which starts series for even N.  CLI: `--st current` covers bands; the verified line prints the \|Z_t\|² = r0²/(1+\|Ω\|²N) target with band edges in dB-ohm; the G_T-tool refusal was already side-aware from the LP/HP increment. | **Anchors, all pinned (47 new tests)**: the cross-identity **Z_t_band(current) == r0·H_band(load)** — ties to the shipped load-side band engine pointwise (worst 1.2e-15 relative, n≤8 both responses, random complex s); grid-free Z_t(s) = r0/B_N(Ω(s)) (worst 3.9e-15 over n=1..13); hand-derived N≤2 values both responses; resonators at f0; band edges \|Z_t\|² = r0²/2 (dB-ohm: 20·log10(r0) − 3.010 — 30.969 at r0=50, 52.553 at r0=600); bandstop center null; BP geometric symmetry; verify sweeps n≤8 × ratios 1.25/2/10 ≤ 1e-9 dB-ohm, and 2.6e-10 (N=24) / 3.1e-8 (N=30) beyond — the LP/band tolerance law digit-for-digit; resonance-preserving tamper (L×1.01, C÷1.01 passes the structural gate, fails the Z_t re-analysis); metric strictness both directions (transfer refuses current, transfer_zt refuses voltage-driven); CLI pins: BP n=3 all six element values hand-checked, BS n=2 = the kind-reversed dual of the source-side ladder (same values, arms swapped — the duality made visible), auto-order, G_T refusal. |

Design notes worth keeping: (a) the hand-pin lesson repeated — the first N=2
BP pin put the √2 on the wrong side of the shunt formula (L' = B·r0·g/w0²
instead of B·r0/(g·w0²)), and the failure ratio was exactly 2 = (√2)²: a
*shapeful* discrepancy (constant factor, structure otherwise right) points
at the pin, not the engine — the docstring formulas and the shipped
load-side pins settled which side g belongs on in seconds; (b) the
commutation argument is worth stating once and keeping: normalization is
what makes duality and transformation compatible — series and shunt arms
have *different* denormalizations (Z/r0 vs Y·r0), and the band transform
preserves exactly those normalized forms, so a J-conjugated prototype
transforms into a J-conjugated band ladder element-for-element; (c) the BS
current ladder came out as the exact kind-reversal of the BS source ladder
at the same r0 (33.7619 mH + 31.261 nF shunt branch + 5.62698 mH ∥ 187.566
nF tank, just swapped) — same g-table, dualized kinds, and the CLI test now
pins that visible duality; (d) with all three modes × four responses done,
the ST engine is complete for Butterworth: what remains of #16 is other
families (the Cauer synthesis targets B_N specifically) and complex
terminations (reactive source/load absorbed into the end reactance via classical
impedance matching).

**Next:** Tier 2: multi-band/diplexer assembly (#12 — the ST leg engines are
done for all three modes), asym-BP second half, active-stage SPICE export,
ST other families + complex terminations (rest of #16).

### 2026-12-15 — ST Chebyshev-I: the DC theorem, the ellipse spectral factor, and a measured ceiling (roadmap #16)

| Item | Commit | What shipped | Verification anchor |
|---|---|---|---|
| #16 ST Chebyshev-I LP/HP | 956379b | `singly_terminated.py`: family branch in the Cauer machinery — the fraction never used what B_N *is*, only that P(0) = 1 splits into positive quotients, so the Chebyshev-I spectral factor P of 1+ε²T_N(s/j)² (ellipse pole locus p_k = −sinh β·sin θ_k + j·cosh β·cos θ_k, β = asinh(1/ε)/N — all N roots LHP by construction, θ ∈ (0, π) ⇒ sin θ > 0, no root-finding to get wrong) feeds the same continued fraction, the same side rules, the same J-dual current side.  `_cauer_g_values(n, side, poly=None)` generalized (B_N default); `STLadder` grows `approx`/`rp_db` with post-init validation; verify targets branch to `_chebyshev_spec_db` (LP: T_N(w/wc), HP: T_N(wc/w), current + 20·log10(r0) dB-ohm); `st_lowpass`/`st_highpass`/`*_g` gain `approx`/`rp_db` kwargs; module docstring carries the full derivation.  **The DC theorem sets the scope**: every lossless LC ladder has ABCD(0) = I (series L → 0 Ω, shunt C → open at DC), so \|H(0)\| = 1 / \|Z_t(0)\| = r0 in all three ST modes — while the exact Chebyshev-I spec has \|H(0)\| = 1/√(1+ε²T_N(0)²) = 1/√(1+ε²) < 1 for EVEN N (T_N(0) = ±1): unreachable everywhere, refused with the theorem named in the message (pointing at odd order or the doubly-terminated path).  The Cauer fraction *still* extracts positive g for even N — realizing the spec shifted up by exactly rp dB with H(0) = 1, measured to 2.8e-14 — a different filter, refused rather than silently shipped.  Odd N has T_N(0) = 0, spec(0) = 1, P(0) = 1: compatible, realizable.  **Measured ceiling, not assumed**: the monomial-basis expansion ∏(1 − s/p_k) (np.poly) is the limiting step — the direct root-product form reproduces \|P(jw)\|² to 2.3e-13 everywhere while expanded coefficients drift (closed-form re-check rp=0.5: 2.8e-9 dB @ N=15, 6.7e-9 @ 17, 2.9e-6 @ 21, 1.0e-4 @ 25, 9.0e-3 @ 29; root-rescaling and longdouble tried, neither fixes the basis — longdouble is also platform-dependent, 64-bit on the target Windows builds).  So: verified odd N ≤ 17 with tolerance law 1e-9·max(1, max\|P coef\|/1e3) (≥ 25× margin over the measured error), N>17 refused quoting the measured numbers.  CLI: `--st` accepts chebyshev1 LP/HP odd ≤ 17 (even-N/cap refusals surface as rc-2 errors with the full theorem text; auto-order resolving an even prototype fires the same refusal rather than silently altering the order); chebyshev1+band+`--st` refused as roadmap (the band transform of the ST Chebyshev prototype is verified at 5.7e-14 dB for N=3 — family-agnostic — but not yet wired, and the gate exists so it can never silently synthesize a Butterworth band); other families keep the old refusal; verified lines family-aware (\|H(fc)\| = −rp at the band edge, current \|Z_t(fc)\| = 20·log10(r0) − rp). | **Anchors, all pinned (18 new tests, 249 in file / 1670 total)**: N=1 hand pin — the single element IS ε (g = ε to 1e-15, L = ε·r0/ωc load, C = 1/(ε·r0·ωc) HP, \|H(fc)\|² = 1/(1+ε²) exactly); N=3 rp=0.5 probe pin g = [1.3464859, 1.30014517, 0.79814003] → L1 = 10.715 mH, C2 = 4.13849 µF, L3 = 6.3514 mH at (50 Ω, 1 kHz), CLI-pinned digit-for-digit; **independent spectral factor** — T_n by recurrence, spec polynomial assembled, LHP roots via np.roots, P(0)=1 normalized: shares no code or algorithm with the ellipse formula, agrees through the fraction; exact-spec sweeps N ∈ {1,3,5,9} × rp ∈ {0.1, 0.5, 3} × all three sides × both responses ≤ 1.1e-12 dB (4001-pt four-decade grids); grid-free H = 1/P(s) at random complex s (≤ 1e-7 rel, np.roots conditioning dominates); cross-identities carried over digit-for-digit — Z_t(current) = r0·H(load) ≤ 1e-12, H(source) = H(load), g_source = reverse(g_load) exact, g_current = g_load shared; band-edge anchors \|H(fc)\| = −rp dB and \|Z_t(fc)\| = 20log10(r0) − rp to 1e-12; **DC theorem pinned numerically both ways** — even-N refusal message content (ABCD(0) = I, 1/√(1+ε²), doubly-terminated pointer) AND the theorem's numbers: the even-N ladder from the independent P realizes exact + rp dB (≤ 1e-9) with H(0) = 1 (1e-12) — the refused filter exists and is exactly rp off; cap: N=17 verifies ≤ 1e-7 (measured 6.7e-9 rp=0.5, 1.8e-8 rp=3, tolerance ≥ 25× margin), N=19 refused quoting 2.9e-6/1.0e-4; fidelity law N ∈ {11,13,15,17} × rp × {load, current} ≤ 1e-7; family/rp gates (five bad families, rp None/0, class-level enforcement, internal even-order guard); structural gates (odd-N arm patterns per side, HP dual kinds, current series-first reversal refused); resonance-preserving tamper (L×1.01, C÷1.01) caught by the Chebyshev re-analysis; describe family-aware with the Butterworth string unchanged; CLI pins (LP load element values, current Z_t line, HP source T_N(fc/f) line) + refusals (even rc=2, cap rc=2, band rc=2 roadmap, bessel rc=2 old message, auto-order-even rc=2, G_T tools rc=2).  Butterworth regression: g-tables, describe, all 231 pre-existing tests unchanged. |

Design notes worth keeping: (a) the first attempt at `_chebyshev1_poly` carried a P(0) = 1 runtime guard on the *raw* np.poly output and fired immediately — the constant term of the monic ∏(s − p_k) is (−1)^N·∏p_k, not 1; what equals 1 is P(0) *after* normalization, and the real invariant (all roots LHP) holds by construction, so the guard was wrong, not the math — deleted rather than papered over, with the downstream verify() as the actual end-to-end check; (b) the even-N story is the increment's best illustration of "honest refusals over silently clipped values": the synthesis *works* for even N (positive g, stable ladder, exact + rp dB — pinned in-test to 1e-9), and shipping it would have been a quietly wrong filter at every frequency; the refusal names the structural fact (ABCD(0) = I), the unreachable value (1/√(1+ε²)), and both actionable alternatives; (c) the cap decision came from diagnosis, not fear: A + B = P holds to 3.4e-8 relative and the direct root-product form is exact to 2e-13 — the *basis representation* is the bottleneck, which is why no amount of tolerance-widening would make N=25 honest, and why the refusal quotes the measured degradation curve instead of a round number; (d) the CLI's auto-order path deserves its pin: auto resolves the doubly-terminated prototype's order (even here for typical specs), and the honest behavior is the theorem refusal with guidance to n±1 — silently bumping the order would make the displayed prototype and the synthesized ladder disagree.

**Next:** ST Chebyshev bands (the transform is verified family-agnostic at 5.7e-14 — wire `_st_band`/`STBandLadder` approx + band verify target, then drop the CLI refusal), then Tier 2: asym-BP second half (#12), multi-band/diplexer proper (needs first-principles derivation of complementary reactance-compensation networks), active-stage SPICE export (needs MNA verifier), ST other families/complex terminations; also worth a separate look: the pre-existing doubly-terminated Chebyshev `LCSynthesisError` at N=25 rp=0.5 (loud, out of scope here).

### 2026-12-15 — ST Chebyshev bands: duality commutes with the transform, so the family branch is free (roadmap #16)

| Item | Commit | What shipped | Verification anchor |
|---|---|---|---|
| #16 ST Chebyshev BP/BS | 4f73573 | `singly_terminated.py`: `STBandLadder` grows `approx`/`rp_db` (+ the family check in `__post_init__`), `_st_band` passes them to the normalized prototype, `verify` branches to the Chebyshev band target 1/(1+eps²·T_N(Omega)²) (+20·log10(r0) dB-ohm for current) with `_chebyshev1_tol_db`, `describe` is family-aware, `st_bandpass`/`st_bandstop` gain the kwargs.  **Zero new synthesis math** — the increment-ago observation pays off: the band transform acts element-wise on *normalized* immittances, so the g-tables, side rules, J-dual current side, and the whole verify chain carry over family-agnostically.  The DC theorem carries over with its band-level signature, and the docstring states it precisely: the even-N Cauer +rp shift **survives** the transform — bandstop \|H(0)\| = 1 where the spec demands 1/√(1+ε²), bandpass edges at 0 dB where the spec demands −rp dB (T_N(±1)² = 1 for every N — the edges are *not* where the even-N conflict lives; the shift is multiplicative everywhere).  Odd prototype order ≤ 17 (the measured ceiling rides along unchanged — the band mapping does not touch P's coefficients).  CLI: the roadmap refusal is gone — `--st` accepts chebyshev1 BP/BS, even-order/cap refusals surface as rc-2 with the full theorem text (`spec.order` is the prototype order for band specs — exactly the family argument), verified lines print the T_N(Omega) target with band edges at −rp / 20·log10(r0) − rp; `--st` help updated. | **Anchors, all pinned (15 new tests, 264 in file / 1685 total)**: N=1 hand pins from g = ε both responses (BP series L'-C', BS tank Lp‖Cp — closed forms, 1e-12); N=3 BP/BS element values recomputed in-test from the **independent** np.roots spectral factor through hand-written band formulas (+ the CLI digits 53.575 mH / 477.577 nF / 1.2365 mH / 20.6925 µF / 31.757 mH / 805.686 nF pinned); exact-spec sweeps BP/BS × all three sides × N ∈ {1,3,5} × rp ∈ {0.1,0.5,3} against the **definition** — T_N by three-term recurrence (not chebval, not the engine's cos/cosh form), Omega inline in Hz form ((f²−f0²)/((f2−f1)·f), the 2π's cancel) — ≤ 1e-9 dB everywhere; grid-free H = 1/P(Omega(s)) and Z_t = r0/P(Omega(s)) at random complex s with Omega(s) written from the s-domain definition (≤ 1e-7 rel); band-edge anchors \|metric\| = −rp dB / 20·log10(r0) − rp dB-ohm to 1e-12 (all sides, both responses, rp ∈ {0.5,3}); cross-identities Z_t = r0·H(load) ≤ 1e-12, H(source) = H(load), and the band elements = the public LP g-table through hand formulas; **DC theorem pinned numerically at band level both ways**: even-N BP realizes exact + rp dB to 5.7e-14 with edges at exactly 0.000000000 dB, even-N BS \|H(0)\| = 1.000000000000 vs the demanded 10^(−rp/20) = 0.944061 — refused at synthesis AND class level with the theorem named; ceiling: N=17 BP/BS × {load, current} × rp ∈ {0.5, 3} ≤ 1e-7 (measured 6.3e-9 / 6.7e-9 dB — 36× margin over the 2.4e-7 tolerance), N=19 refused quoting the measured degradation; structural gates (odd-N arm patterns per side incl. the source-side even-N series-first rule via the Butterworth path, resonator-at-f0 gate on hand-edited ladders); resonance-preserving tamper (L×1.01, C÷1.01 — passes the structural gate, fails the re-analysis); describe family-aware, Butterworth string unchanged; CLI pins (BP load six values + verified line, BS current r0=600 edges 55.063/55.063 dB-ohm) + refusals (even rc=2, cap rc=2, G_T tools rc=2, bessel keeps the old Butterworth-only message).  Butterworth regression: 249 pre-existing ST tests unchanged. |

Design notes worth keeping: (a) the first `_band_target_db` draft called `chebval(n, x)` with the arguments backwards *and* the wrong semantics (chebval takes coefficients in T-basis, not an order) — caught on re-read before running; the shipped version uses the three-term recurrence, which is independent of every Chebyshev library in the dependency tree; (b) the even-N band story needed one correction before it went in the docstring: my first draft claimed the conflict shows up "at the band edges" — wrong, T_N(±1)² = 1 for every N, so the *exact* spec also sits at −rp dB there; the real statement is the multiplicative +rp shift surviving the element-wise transform (BP edges realize 0 dB, BS realizes H(0) = 1) — the probe pinned both numbers (5.7e-14 for the shift, 0.944061 for the demanded DC value) before the docstring claimed either; (c) the Hz-form Omega mappings in the tests ((f²−f0²)/((f2−f1)·f)) are worth the line they cost: the 2π's cancel in the band mapping, so an independent test can write the definition without touching `band_map_omega` — and the s-domain form (s²+w0²)/(B·s) for the grid-free identity stays in rad/s where the elements live; (d) with bands wired, the ST engine is complete for Butterworth **and** Chebyshev-I: three modes × four responses × two families (Chebyshev odd ≤ 17).  What remains of #16 is other families (Bessel/Legendre/Gaussian ST need their own spectral factors — unverified ground) and complex terminations (reactive source/load absorbed into the end reactance via classical impedance matching).

**Next:** Tier 2: asym-BP second half (#12), multi-band/diplexer proper (needs first-principles derivation of complementary reactance-compensation networks), active-stage SPICE export (needs MNA verifier), ST other families/complex terminations (rest of #16); separately, the pre-existing doubly-terminated Chebyshev `LCSynthesisError` at N=25 rp=0.5 deserves its own look.

### 2026-12-15 — asym-BP all-family legs: the stale gate, and the cascade engine was already family-agnostic (roadmap #12)

| Item | Commit | What shipped | Verification anchor |
|---|---|---|---|
| #12 asym-BP cheb2/elliptic legs | 1c763b3 | The spec-level family refusal ("asymmetric bandpass supports Butterworth / Chebyshev-I legs only (no stopband spec); cheb2/elliptic legs need per-leg stopband fields — future work") is **removed**.  It conflated two things: the auto-order search — which genuinely needs per-leg stopband specs, and which asym already refuses independently (explicit leg orders required) — and explicit-order synthesis, where every family's normalized prototype is fully determined by the leg orders plus the *shared* rp_db/rs_db (`_PROTO_FN`'s cheb2/elliptic entries read rs_db/rp_db only, never fstop_hz).  And the cascade engine is pole/zero-driven, so the transmission-zero families needed **no new synthesis at all**: the LP leg's jω zeros stay above w2, the HP leg's map below w1, and the origin-zero budget n_hi − m is consumed exactly by the FirstOrderHP / NotchSection / SallenKeyHP / MFB-BP assignment — the #13 machinery, untouched.  `describe()` grows the family parameters (cheb2 "Rs=40 dB (band edge = -Rs point)", elliptic "Rp=0.5 dB/leg, Rs=40 dB"); `_asym_bandpass` docstring, `--asym` help, and the GUI context help now carry the composite passband semantics: the composite in-band attenuation is the legs' **sum** — equiripple families (cheb1, elliptic) worst case 2·Rp (Rp/2 per leg holds Rp); cheb2's band edges ARE the −Rs points, so composite edges sit below −Rs by the other leg's in-band attenuation at the mapped frequency and the droop is inherent (monotonic legs — use Butterworth/Cheb-I for a flat composite). | **Probe-first, then pinned**: all five newly-opened families (cheb2, elliptic, bessel, gaussian, legendre) × leg orders {(3,3), (5,3), (5,5), (7,5), (3,7)} verified through `active_cascade` *before* the gate moved — coefficient identity ≤ 8e-16, pole/zero match ≤ 3e-15, response grid ≤ 6.5e-11 dB (elliptic 7+5 worst, 36× inside the test bound); digital `design_iir` asym for cheb2/elliptic/bessel: stable, order = n_lo+n_hi, prewarped-edge match ≤ 1e-9 relative.  **Tests (+44, 1729 total / 79 in test_asym_band.py)**: leg identity extended to all seven families (cascade = product of independently-designed legs, ≤ 1e-12 relative); scipy cross-checks — cheby2 / ellip / bessel(norm='mag') LP legs + their lp2hp HP images + the composite product, < 1e-9 dB; zero-structure pins for the jω-zero families: LP zeros > w2, HP mapped zeros < w1, the geometric-center pairing \|z_lp\|·\|z_hp\| = w1·w2 to 1e-12, n_hi − m origin zeros, all-LHP poles; **cheb2 edge semantics against the scipy leg product**: both edges −43.0539 dB (= −Rs + the other leg's −3.05 dB at the mapped frequency), equal by the mapping's symmetry, each leg's own edge exactly −Rs, composite strictly below −Rs, midband above the edges; elliptic + cheb1 in-band containment ≤ 2·Rp (measured −0.953 dB at rp=0.5, bound 1.0); active-cascade verification across all families × (3,3)/(5,3) (identity ≤ 1e-15, grid ≤ 1e-10); CLI pins — all five families rc=0 with "asym-bandpass" + realized order, cheb2 --components stage list (CR-HP + two notches at ±j866/±j3464 Hz + RC-LP + divider, verified 5.9e-16/2.1e-13); spec-validation refusals replaced by the genuinely-invalid ones (cheb2 rs=0, elliptic rs≤rp) + all-family acceptance; GUI: the refusal test repurposed to the elliptic rs≤rp red error, all-families design test (5 parametrized).  Two checker-bugs caught in-test before shipping, both mine: a double-counted zpk gain (zpk2tf already folds k into b — the reference sat 30.46 dB = 20·log10(k) low) and an `output="ba"` unpack (2 values, not 3) — the engine's numbers were right both times, a reminder that the reference path needs the same scrutiny as the engine. |

Design notes worth keeping: (a) the gate's *stated* reason was the tell — "no stopband spec" only binds the auto-order search, and asym refuses auto outright; whenever a refusal's rationale doesn't survive contact with the code path it guards (here: `_PROTO_FN` reading rs_db only), suspect the gate, not the math; (b) the composite-semantics documentation is the real deliverable of this increment — lifting a gate is two lines, but users must now know that a cheb2 asym bandpass has edges *below* −Rs and inherent droop (the legs' sums), so the caveat went into describe(), the `--asym` help, the GUI context help, and the `_asym_bandpass` docstring; (c) the geometric-center pairing |z_lp|·|z_hp| = w1·w2 is the LP→HP map's fingerprint (z_hp = w1/z_norm against z_lp = z_norm·w2) — pinning it makes the zero structure testable without re-deriving any family's zeros; (d) remaining on #12: **multi-band** (parallel responses) — needs a first-principles derivation of the complementary reactance-compensation networks.

**Next:** multi-band derivation (first principles, the blocked item), active-stage SPICE export (needs MNA verifier), ST other families/complex terminations (rest of #16), Tier 3 digital depth (#19 impulse-invariant/matched-z/step-invariant); separately, the pre-existing doubly-terminated Chebyshev `LCSynthesisError` at N=25 rp=0.5 deserves its own look.

### 2026-12-15 — Active-stage SPICE export: every shipped netlist simulated before it ships (roadmap #14)

| Item | Commit | What shipped | Verification anchor |
|---|---|---|---|
| #14 Active SPICE export | 9cfa9eb | `spice_sim.py` — a restricted linear-AC SPICE engine (MNA, phasor domain, `numpy.linalg.solve` per frequency): devices **R/C/L/V/I/E/G only**; semiconductors (Q/M/J), subcircuits (X), behavioral (B), dependent F/H, and every analysis but `.ac` (`.tran/.dc/.options/.model/.measure/…`) raise `SpiceParseError` naming the offending line — no silent drops.  The one genuinely dialect-sensitive corner, **source current direction**, is implemented to the cited convention (ngspice manual §4.1/§4.2.1: positive current flows from n+ *through* the source to n−, for both I and G) and the quote lives in the module docstring; E is a voltage constraint (polarity unambiguous across dialects); brace/behavioral `VALUE={…}` spellings refused, not half-parsed.  `.ac dec\|lin` (suffixed frequencies, MEG-before-M), `*`/`$` comments, `.print`/`.save` accepted-and-ignored, `.end` terminates, case-insensitive; singular systems raise `SpiceSingularError` naming the frequency — never pseudo-inverted.  `exports.py` — `active_spice_netlist(cascade)` (pure) + `write_active_spice(cascade, path, verify=True)` (write → **re-read from disk** → simulate → compare) + `verify_active_spice`; the verifier's grid mirrors `ActiveCascade.verify`'s third leg (feature frequencies spanned 1e-2..1e2, masked within 1e-6 of peak) and compares the **complex** V(vout)/V(in) against `cascade.transfer`.  Stage map (all static R/C/E/G, per-stage unique names, `describe()` lines as `*` comments): SK-LP/HP keep their physical connectivity (C1/R1 A→Vout, E at K); **inverting gain blocks = G+E pairs** (the VCCS control draws zero input current — exactly the ideal op-amp input — verified primitive: gm into R, −R·gm, unity E copy); **divider = real R's + unity buffer**; non-inverting = single E at its *hardware* gain (1+Rf/Rg from `_stage_poly`, never the derived `g`); notch = SK-LP + SK-HP + G+E summer (KCL at the summing node *is* the documented equation); **MFBBP slots = equivalent Tow-Thomas blocks** (3 op-amps: the physical MFB's virtual-ground/zero-input-current pair is an s-dependent nullor constraint static sources cannot express exactly — a pinned node sinks arbitrary current, a floating KCL row leaves V_out undetermined; TT R1 identical, bandwidth/w0²/centre gain identical); **passive CR/RC stages drive a unity buffer** — the product contract assumes ideal inter-stage drive, and raw chaining loads adjacent passive stages (measured at the engine's own values: two CR-HPs deviate 43% from the verified product, Q 0.43 → 31).  `_spice_value` grows a `sig` parameter (6 default — pinned for the LC writer; 17 = exact f64 round-trip for verified exports); `write_spice_netlist` passes it through.  CLI: `design --spice PATH` builds the cascade, writes, verifies, prints the measured deviation (rc 0); `--lc`/`--st` refusals rc 2 ("pick one export path"); GUI export affordance deferred (no hook exists in `main_window.py` — noted, not stubbed). | **Anchors, all pinned (55 new tests: 50 in `test_spice_export.py` + 5 in `test_topology.py`; 1784 passed / 14 skipped)**: simulator on hand-computed circuits — divider 0.5 exact, I-sign −1 V, E gains 5/−2.5, G+E inverting −10 and summer −3, RC LP/HP and series-RLC closed forms ≤3e-15 over 200-pt grids, −3 dB/−45° exactly at fc, AC-phase clause (AC 1 90 → j), DC-only source = AC short; refusals — singular parallel V sources (frequency named), 12 unsupported devices/directives, 8 malformed element lines, degenerate values (R=0, C≤0, L=0), bad `.ac` lines (points/f1/f2/duplicate/kind), invalid sweeps (0/negative/nan/inf/empty), `3MEG3` refused not mis-read; MEG≠M pinned; suffix table exact; grid conventions (dec endpoint-inclusive npts = pts/decade·decades; lin).  Export: 8 designs covering **every stage type and every gain mode** (bw 3+5 & 5+5 asym — adjacent CR-HP pair + MFB/TT + inverting gain; cheb2 3+3 — two notches + divider; elliptic 3+5 — three notches; bw LP5/HP5, bessel LP4, bw BP 1+1 — non-inverting) verify ≤1e-10 (measured worst 1.13e-12 @4001 pts, elliptic near notch edges — tol carries ~90× margin); per-mode gain-stage pins (−Rf/Rin, Rg2/(Rg+Rg2), 1+Rf/Rg realized exactly, including the Rf=0/g=1 case); bare SK-LP cascade; **TT≡MFB pinned twice** — nodal solve of the derived physical MFB circuit (2×2 complex system: virtual-ground row + node-A row) vs the closed form ≤1e-10, and `tow_thomas(w0,q,\|centre_gain\|,C).h_bp` vs `_stage_poly(MFBBP)` ≤1e-10 with R1/w0/Q/centre-gain identities; **the buffer justification is a test**: `test_passive_chain_is_buffered` simulates the raw unbuffered chain and *requires* deviation >1e-2 (the loading demo must keep demonstrating why the buffers exist); tamper — Rf2 +1% → `SpiceVerificationError` "refusing to ship"; foreign netlist (no in/vout) refused; write round-trip = pure emitter byte-identical; `verify=False` path.  **LC retro-verification** (the pre-existing passive family through the same engine): LP5/HP5/BP4/BS4 — tanks and composite arms included — at sig=17 simulate back to `ladder_transfer` ≤2.7e-14 (401 pts, resonance singularity masked); at the pinned 6-digit default the deviation is the formatting rounding, bounded <1e-3 (measured 1.6e-4).  CLI pins: cheb2 3+3 rc 0 + "wrote SPICE netlist" + "verified by simulation" (3.3e-13 @4001), bw 3+5 rc 0 (2.5e-15), `--components` + `--spice` together rc 0, `--lc`/`--st` refusals rc 2 with the message pinned. |

Design notes worth keeping: (a) the **voltage divider was the right first canary** — it went singular immediately, and the cause was a node-indexing off-by-one (`len(nodes)+1` with ground pre-seeded, leaving matrix column 0 untouched); the simplest circuit found it in one run, which is why the anchor suite starts there; (b) the adjacent-passive **loading discovery changed the export design** — the engine's product contract is correct as a transfer function, but literal passive chaining is not physically faithful (43%, Q 0.43→31 through shared coupling), so the buffers went in *before* any netlist was written, and the raw-chain deviation is now pinned as a test so the justification can't rot; (c) the **nullor argument** is the real reason MFB slots carry Tow-Thomas: "ideal inverting op-amp" = (V− = 0) **and** (zero input current), and a static-source model can have at most one of the two (pin the node → the source sinks arbitrary current; leave it floating → KCL can't determine V_out) — the G+E pattern works because the VCCS control *is* the zero-input-current sense and its output branch *is* the drive; (d) the G/I current direction was **settled by citation, not by guessing** (ngspice manual §4.1/§4.2.1, quoted in the module docstring) — no runtime oracle exists locally (ngspice not installed), so the contract is auditable against the ngspice manual and pinned by sign tests; (e) **precision is part of correctness**: the LC writer's 6-digit format made its own netlists deviate 1.6e-4 from the full-precision transfer in retro-verification — not a simulator bug, the file genuinely contains rounded values — hence the `sig` pass-through (17 for verified exports, exact f64 round-trip) and the two-tier test (sig=17 ≤1e-12; default <1e-3); (f) the `.ac` frequency tokens carry engineering suffixes too (`100k`) — the first probe run caught bare `float()` rejecting them; (g) suite arithmetic: 1729 → 1784 (+55), runtime ~45 s unchanged.

**Next:** GUI export affordance (the `--spice` CLI is the only path today — a button/menu hook in `main_window.py` when the GUI next grows), ST other families/complex terminations (rest of #16), multi-band/diplexer proper (needs first-principles derivation of complementary reactance-compensation networks), Tier 3 digital depth (#19 impulse-invariant/matched-z/step-invariant); separately, the pre-existing doubly-terminated Chebyshev `LCSynthesisError` at N=25 rp=0.5 deserves its own look.

### 2026-12-15 — GUI: Export SPICE… — the deferred affordance ships, same verify-before-ship contract (roadmap #14)

| Item | Commit | What shipped | Verification anchor |
|---|---|---|---|
| #14 GUI SPICE export | 4e2fa34 | `main_window.py` — "Export SPICE…" button beside Design, with the `?` help popup (the left-panel help contract covers it too; the HELP text carries the model disclosures — E-source op-amps, G+E inverting blocks, unity buffers behind passive stages with the 43% raw-chain loading measurement as the reason, Tow-Thomas MFB slots — not just the pitch).  `_build_export()` rebuilds the cascade from the **current widget state on every call** — never a stale cache — so the exported netlist always corresponds to what the window would design right now; analog domain only, digital domains refuse by name ("the export covers the analog active cascade — switch the domain"); synthesis refusals wrapped as "component synthesis: …" exactly like the CLI.  `_export_spice(path)` is the testable core (build + `write_active_spice`, returns the metrics dict, raises on any failure — never writes a file it cannot stand behind); `CAP = 10 nF` class constant (the CLI default, disclosed in the netlist header).  `_on_export_spice()`: save dialog with a predictable default name (`filterbench_<approx>_<type>_<order>.cir`; asym designs tag `<lo>x<hi>` — the realized order is their sum, recoverable from the legs); cancel writes nothing and claims nothing; a **failed verification lands in the status bar saying the file must not be used**; success reports the measured worst deviation, grid size, tol, and worst frequency.  `_spec_from_form()` extracted (the FilterSpec build was duplicated verbatim in the IIR and analog branches of `on_design` — now one source of truth, so design and export cannot drift apart); `on_design`'s error path untouched — the export button refuses digital domains through the same red caption + cleared charts, **before any dialog opens** (a save dialog for a digital design would be a lie). | **11 new GUI tests (34 in `test_gui.py`; suite 1784 → 1795 passed / 14 skipped)**: verified write through both the core and the button (dialog monkeypatched); the default-grid ship contract pinned against an explicit 4001-point run (masked-point counts must agree); asym-BP 3+5 netlist carries the Tow-Thomas disclosure and verifies ≤1e-10; digital-domain refusals create no file; invalid-form (elliptic rs≤rp) refuses with the same loud message the Design button shows and creates no file; dialog cancel → nothing written, status bar untouched; verification failure → status bar says "failed … refusing to ship … do not use"; digital refusal asserted to **never open the dialog** (monkeypatched `getSaveFileName` raises if reached); default-name helper pinned for plain and asym specs. |

Design notes worth keeping: (a) the rebuild-from-widgets choice is the whole honesty story — caching the cascade at design time would let a form edit after `on_design` export a netlist for a filter the window no longer shows; rebuilding costs ~50 ms and makes "what you see is what ships" structural rather than a convention; (b) the refusal ordering matters — domain check *before* the save dialog, because offering a file path for something that cannot be exported teaches the user the dialog is decorative; (c) `write_active_spice`'s failure contract (file stays on disk for inspection, caller must treat it as unusable) is surfaced verbatim in the status bar rather than silently deleting — the user can look, but is told not to use it.

**Next:** ST other families/complex terminations (rest of #16), multi-band/diplexer proper (needs first-principles derivation of complementary reactance-compensation networks), Tier 3 digital depth (#19 impulse-invariant/matched-z/step-invariant), GUI Touchstone export for LC ladders (the GUI has no LC design path today — the ladder netlist writer exists and retro-verifies, so this waits on an LC design affordance, not on the writer).

### 2026-12-15 — Chebyshev LC synthesis restructured: the N≥15 wall was a numerical artifact, never a realizability limit

| Item | Commit | What shipped | Verification anchor |
|---|---|---|---|
| Doubly-terminated Chebyshev-I order wall | 636adc2 | `lc_chebyshev.py` — the historical `LCSynthesisError` ("expected a pole at infinity") from N≈15 up was **diagnosed, not merely tolerated**: `np.poly`'s root round-trip loses accuracy fast at high order (6e-13 at N=14 → 1.9e-7 at N=25 → 4.3e-5 at N=30, rp=0.5) and the continued fraction consumes the polynomial's *exact structural cancellations*, so round-trip noise destroys them and the peel goes degenerate. Architecture inverted from "extraction primary" to **recursion-primary + artifact-gated**: `_recursion_g` (published Bowick/LibreTexts scalar recursion — O(N) arithmetic, no roots, machine-accurate at any order) is the primary computation; `_poly_from_poles` (pairwise conjugate-pair quadratics, ~2 orders better conditioned than `np.poly`: 1.1e-9 vs 1.9e-7 at N=25) feeds the Cauer extraction as a **cross-check** that must agree to 1e-8 relative wherever its arithmetic stays clean (measured ≤1.5e-11, ~N≤16–18, ripple-dependent) — a noise-floor breakdown downgrades it to "unavailable", it never refuses; `_artifact_gate` then re-analyzes the ladder the g-values denote (R_S=1, ω_c=1) via the ABCD engine against the defining G_T at **every order**, ≤1e-8 dB. Uniqueness makes it a vouching for the answer: a doubly-terminated PR LC ladder's g-values are uniquely determined by its characteristic function (what the Cauer extraction proves constructively at moderate order), so reproducing the spec over five decades *is* the Chebyshev ladder. Supporting: `_cauer_extract` gains an explicit strip tolerance (1e-9 for structural zeros; degree mismatch beyond it raised, never trimmed); `verify_chebyshev` nan-hardened (`nan > tol` is False — a nan deviation would pass silently, and a sweep that overflowed the comparison is not a verification); gate grid top capped where ε²·C_N² overflows float64 (`min(1e3, cosh(300/n))`). | **+60 tests (suite 1795 → 1852 passed / 14 skipped)**: reference anchors intact; both routes re-transcribed independently in the test-suite and pinned against each other at 1e-9 where the extraction runs; breakdown downgrade pinned deterministically by monkeypatch (the real N=25 raw breakdown is BLAS-dependent noise, so only the public half — synthesis + verify — is asserted there); wrong-g caught by the **cross-check** at N=4 *and* by the **artifact gate** at N=25 (guards proven not decorative); high-order synthesis+verify through N=64 × ripples {0.1, 0.5, 1, 3} (recursion-ladder ABCD error measured 2–5e-13 dB at every order); HP dual and band legs (`chebyshev_bandpass(15)` = 30 elements — the wall used to cap band designs at prototype N≈14); CLI e2e N=25 odd (equal terminations) and N=30 even (R_L=99.2028, "even order" note). |

Design notes worth keeping: (a) the gate is the honesty contract in its purest form — it verifies the *answer* (does the ladder reproduce the spec it claims?) rather than trusting the arithmetic that produced it, which is what lets synthesis run past the extraction's noise wall without weakening verification; (b) the cross-check deliberately distinguishes *disagreement* (loud refusal — two independent routes must agree where both run) from *breakdown* (downgrade to "unavailable" — the tool's polynomial arithmetic hit its noise floor, and the gate vouches instead); (c) the same `np.poly` ailment plausibly limits ST synthesis (`singly_terminated.py` documents a monomial-basis ceiling of 2.8e-9 dB at N=15 rising to 9.0e-3 at N=25 — different bottleneck, same family of fix: pairwise/balanced construction), left as an untried follow-up rather than folded into this increment; (d) mpmath was not available for an arbitrary-precision reference, so the recursion's correctness rests on the published N=4 anchor + closed-form load identity + gate, with the test-suite transcription as the independent transcription anchor.

### 2026-12-15 — Sampled transforms: impulse-invariant, step-invariant, matched-z — and the scipy zpk2sos trap that shaped the SOS path (roadmap #19)

| Item | Commit | What shipped | Verification anchor |
|---|---|---|---|
| #19 Sampled transforms | 308bdbf | `digital.py` — `design_iir(spec, fs, method=...)` with `DIGITAL_METHODS = (bilinear, impulse-invariant, step-invariant, matched-z)`; the bilinear default path is **byte-identical** (prewarp incl. fstop, scipy `zpk2sos` kept — bilinear preserves degree, so the trap below cannot bite it).  Sampled paths do **no prewarping** (a sampled transform has no exact frequency anchor — the analog prototype is the design), refuse every critical frequency at/above Nyquist or at zero ("aliases beyond recognition"), and refuse repeated analog poles (the residue expansion Π_{j≠i}(pᵢ−pⱼ) vanishes there); `info["method"]` + `info["gain_anchor_hz"]` and a method-aware `describe()` disclose what was used.  **Impulse-invariant**: `H_a(s) = k + Σ rᵢ/(s−pᵢ)` with rᵢ = k·Π(pᵢ−z)/Π_{j≠i}(pᵢ−pⱼ) by scalar products (never an `np.poly` round-trip — the LC-Chebyshev lesson), mapped term-wise to rᵢ·z/(z−e^{pT}); h_d[n] = h_a(nT) exactly, h_d[0] = k + h_a(0+) — relative-degree-aware (vanishes for rd≥2, carries the k jump for rd=1, the analog delta sampled as a discrete impulse for rd=0).  **Step-invariant**: standard ZOH partial-fraction route — the same residue machinery on G(s) = F̃(s)/s (F̃ = H_a − k, origin residue r₀ = F̃(0) iff ≠ 0), multiplied back by (1−z⁻¹); an analog pole at the origin collides with G's 1/s and is refused by name.  **Matched-z**: every analog pole *and zero* maps individually, z_d = e^{s_aT}; gain scaled so \|H_d\| at the analog filter's **maximum-gain** anchor equals it exactly — family-agnostic by construction (DC fails for bandpass where H(0)=H(∞)=0; Nyquist fails for interior peaks), found by a 20001-point log scan on the pole-magnitude scale + parabolic refinement in log-frequency; the anchor frequency (Hz) is returned and disclosed.  **SOS assembly — the increment's real find**: scipy's `zpk2sos`/`tf2sos` pad a degree-short numerator with zeros at the origin, and the factor (z−0) = z *vanishes* in the u = z⁻¹ domain — they silently return H(z)·z whenever H(∞) = 0, which **every strictly proper sampled transform produces** (hand-pinned: `zpk2sos(∅, [0.5], 1)` → `z/(z−0.5)`; `tf2sos([0,1], [1,−0.5])` → BadCoefficients + the same wrong section).  Each sampled transform therefore builds its own SOS: `_parallel_ba` (common-denominator assembly in ascending u, every Aᵢ built by *skipping* the i-th factor — exact synthetic construction, no polynomial division, no remainder to police), `_zpk_from_ba` (degree decision from the **analytic** leading coefficient H(∞) = direct + Σrᵢ, which vanishes exactly for strictly proper prototypes — the assembled coefficient's ~1e-16 noise would otherwise masquerade as a genuine z^N term and `np.roots` return a garbage far-away root; plus `np.real` denoising so roots come back conjugate-closed), `_real_den_sections`/`_num_pieces_from_roots`/`_pack_sos` (exact real denominator factors from the mapped poles — conjugate pairing, maximal real pairing leaves floor(N/2) quadratic slots which is never fewer than the numerator can ask for; first-fit packing — the cascade product is assignment-invariant), and `_sos_from_zpk_exact` for matched-z (every factor closed-form — zero root-finding noise). | **Smoke matrix (5 families × 3 methods, fs=20 kHz)**: butterworth LP/HP, cheb1 BP (N=10), bessel LP, elliptic LP — pole maps e^{pT} exact to 0.00e+00; SOS-vs-parallel-form-truth ≤ 6.4e-9; time identities ≤ 9.1e-9; matched-z gain anchor: \|H_d(z_a)\| = independent 60001-point analog max scan = \|H_a(j·2π·f_anchor)\| at 1.00e+00 print precision for all five families.  **Tests (+23; suite 1852 → 1875 passed / 14 skipped)**: II time identity vs the residue sum computed independently in-test (`_analog_pf` closed form, not the module's helper) with the n=0 convention pinned per relative degree — including the elliptic rd=1 jump h_d[0] = k = 319 and the HP discrete-impulse weight; **SI ≡ `cont2discrete(method='zoh')`** for all four cases (the defining equivalence, cross-checked against scipy's independent discretizer); sos-vs-parallel-form for both sampled forms (the exact thing zpk2sos gets wrong); MZ singularity map incl. HP's origin zeros landing at z=1 (DC block survives); anchor property vs an independent dense scan; refusals — Nyquist edges (cutoff/cutoff2/fstop × 3 methods, message pinned), repeated poles (II/SI refuse, MZ maps them fine — 3-pole hand case), origin-pole SI; bilinear default byte-identical + method/anchor disclosure in info/describe + stability (analog LHP → \|e^{pT}\|<1).  **Checker-bugs caught en route (all harness-side, none shipped)**: `sosfreqz` with complex `worN` casts to real in scipy 1.18 (evaluated at cos ω — a false 1.0 mismatch until the probe exposed it); `cont2discrete` returns a 3-tuple and a 2-D b for degree-0 numerators; and my own "strictly proper ⇒ h_d[0]=0" claim — wrong for elliptic (rd=1 ⇒ h_a(0+)=k), fixed to an explicit relative-degree decision; `_parallel_ba` needed term-alignment padding (impulse's u_factor=[1] makes every term one degree below A) — caught on the first run. |

Design notes worth keeping: (a) the zpk2sos trap is the kind of bug that *ships quietly* — the output looks like a plausible lowpass response, but it is H(z)·z: one extra origin zero, wrong h[0], wrong everything degree-short; it was caught only by comparing the SOS cascade against the parallel-form truth it is supposed to represent, never by eyeballing a plot.  The term-wise parallel partial-fraction form is the ground truth; the sectionizer serves it; (b) the analytic-lead degree decision is the same disease as the LC Chebyshev wall — float noise in a coefficient that is *analytically* zero, promoted by `np.roots` into a garbage root — the cure is the same: decide structure analytically, denoise, then root-find; (c) the matched-z anchor is disclosed rather than hidden because for monotone filters (LP/HP) the max-gain set is a plateau and the scan lands on its boundary (LP: ~DC at 1e-3 Hz; HP: the high-frequency plateau, possibly above Nyquist — the anchor *point* on the unit circle is what carries the gain, and \|H_d(z_a)\| = max\|H_a\| is exact regardless of where on the plateau it sits); (d) modified impulse/step-invariant (the cascade-biquad form) stays unimplemented — out of current scope, candidate follow-up; (e) the transforms are core-only: the CLI `iir` subcommand and the GUI still expose bilinear exclusively — a `--method` flag and a selector are the natural next affordances.

**Next:** CLI `--method` for `iir` + GUI method selector (the transforms ship core-only today), ST other families/complex terminations (rest of #16), multi-band/diplexer proper (needs first-principles derivation of complementary reactance-compensation networks), modified impulse/step-invariant variants; separately, the pre-existing doubly-terminated Chebyshev `LCSynthesisError` at N=25 rp=0.5 deserves its own look.

### 2026-12-15 — The #19 transforms get affordances: CLI `iir --method` + GUI Transform selector (code 729b165)

| Item | Commit | What shipped | Verification anchor |
|---|---|---|---|
| CLI method flag | 729b165 | `cli.py` — `iir --method {bilinear, impulse-invariant, step-invariant, matched-z}` (argparse `choices` gate: an unknown transform dies at parse time, never reaching the core); default bilinear untouched.  matched-z prints its **disclosed gain anchor** ("analog max gain matched at … Hz") right after the cutoff readout — the anchor is a contract, not an implementation detail.  Core refusals need no new plumbing: the existing `except (ValueError, NotImplementedError, …)` already turns the Nyquist/aliasing and repeated-pole refusals into `error: …` + rc 2. | +4 CLI pins: default tag "bilinear, prewarped" unchanged; each sampled method's `describe()` tag reaches stdout; matched-z anchor line present; Nyquist-edge refusal → rc 2 with "aliases beyond recognition" on stderr; unknown method → `SystemExit` from argparse. |
| GUI selector | 729b165 | `main_window.py` — "Transform" combobox on the IIR panel (row visible in the IIR domain only, `_ROWS_IIR` grows `method`; hidden in analog/FIR), per-transform help popup (`HELP["method"]` — the `?` convention, and `test_help_texts_cover_every_row_key` enforces its existence), method-aware chart caption via `_METHOD_BLURB`, and the matched-z gain anchor appended to the info line when present.  Domain entry renamed "Digital IIR (s-to-z)" with honest help text (only bilinear prewarps — the old text claimed prewarping unconditionally).  Sampled-transform refusals flow through the existing `_fail` red-caption path: no crash, no stale plot, the aliasing message verbatim. | +2 GUI pins: selector visibility across all three domains + bilinear default + matched-z info line carries "gain anchor"/"stable: True"; impulse-invariant with cutoff at fs/2 → red caption containing "aliases beyond recognition". |

Design notes worth keeping: (a) the disclosure travels with the method — `describe()` already carried the transform tag, so the CLI needed zero new formatting logic for it; the only *new* output is the matched-z anchor line, because that number is otherwise invisible and is the whole gain contract; (b) renaming the domain entry was the honesty fix — "Digital IIR (bilinear)" would have been a lie the moment the selector shipped; (c) no new error handling anywhere: both affordances reuse the refusal channels that already existed (rc 2 / red caption), which is why the diff is small — the core's named refusals are the affordance's error UX.

**Next:** ST other families/complex terminations (rest of #16), multi-band/diplexer proper (needs first-principles derivation of complementary reactance-compensation networks), modified impulse/step-invariant variants. [Later note: the "doubly-terminated Chebyshev N=25 LCSynthesisError" this line used to list was resolved by 636adc2 — recursion-primary + artifact-gated; the same `np.poly` lesson then lifted the ST Chebyshev ceiling, see the next entry.]

### 2026-12-15 — ST Chebyshev ceiling 17 → 33: the np.poly lesson, again — sorted factor-tree spectral factor (a5894fc)

| Item | Commit | What shipped | Verification anchor |
|---|---|---|---|
| Factor-tree spectral factor | a5894fc | `singly_terminated.py` — `_chebyshev1_poly` no longer expands ∏(1 − s/p_k) through np.poly's sequential convolution.  The diagnosis is the LC-Chebyshev wall's (636adc2), verbatim: the ellipse poles spread over \|p\| ∈ [sinh β, cosh β] (~20× at n=29, rp=0.5), and np.poly mixes tiny/huge reciprocal-root scales — measured relative error of the expanded factor at jω vs the root-product ground truth (accurate to 2.3e-13 at every order): 1.16e-3 at n=29, 1.23 at n=35 (**123% — the coefficient vector is garbage there**).  The fix is a balanced binary tree over the linear factors (1 − s/p_k), **sorted by descending \|1/p\|** so like scales meet like scales: measured 13× better than np.poly at n=17, 213× at n=21, 338× at n=25, 1128× at n=29; n=35 drops from 123% to 3.2e-4.  Sorting is the key, not the tree — the unsorted tree tracks np.poly (measured side by side, both columns in the experiment log).  P(0) = 1 exact by construction (every factor's constant term is 1.0). | Ground-truth comparison is a root-form product `np.prod(1 − s/p_k)` evaluated at jω — shares no polynomial arithmetic with either construction; 20001-point sweep over 1e-4…1e4. |
| Ceiling 17 → 33 | a5894fc | `_ST_CHEB_MAX_ORDER` 17 → 33; refusal message and module/tolerance docstrings carry the new measured numbers; CLI `--st` help + `cmd_design` docstring updated.  The cap is set by **absolute fidelity, not tolerance margin**: the order-aware tolerance grows with coefficient scale, so at n=41 a 252× "margin" coexists with 0.92 dB of error — *past the 0.5 dB ripple itself*.  Measured worst across rp ∈ [0.1, 3] (all shapes × all sides, bands included — the transform passes P's error through unchanged, as documented): 2.2e-4 dB at n=33, ≥ 1100× under tolerance; n=37 error ≥ 10% of the minimum ripple (1.0e-2 dB at rp=0.1); n=41 exceeds the ripple (0.92 dB).  Error growth ~30× per +4 orders. | Full-chain measurement ran the *real* engine (Cauer extraction + ABCD re-analysis via `verify(tol_db=inf)`) at n ∈ {17…41} × rp ∈ {0.1, 0.5, 1, 3} × LP/HP/BP/BS × load/source/current before the cap was chosen — the cap is the last order whose worst error stays ≤ 0.2% of the minimum ripple. |
| Tests | a5894fc | Cap/fidelity/band-cap/CLI-cap tests rebased to 33 with the new measured bounds; new pin `test_chebyshev1_poly_factor_tree_beats_np_poly` (tree vs root-product truth at n=25: rel < 1e-6 where np.poly measures 1.4e-5 — a regression to sequential accumulation fails with 200× margin); stale ≤17 references in module/test docstrings swept (grep-pinned). | Suite **1884 passed, 14 skipped**; CLI e2e `design --approx chebyshev1 --type lowpass --order 33 --rp 0.5 --lc --st load` → rc 0, verified 1.6e-4 dB, 33 elements out. |

Design notes worth keeping: (a) the experiment was the increment — four constructions (np.poly, unsorted tree, descending-sorted tree, ascending-sorted tree) measured against a ground truth that shares no arithmetic with any of them; the ranking (sorting ≫ tree ≫ np.poly) was not guessable from conditioning theory alone, and the unsorted-tree result killed the tempting "just use a tree" story; (b) the cap lesson generalizes: a *relative* margin over a scale-aware tolerance can be huge while the absolute error exceeds the spec's own ripple — fidelity caps must be set against the spec being approximated, which here meant comparing to rp, not to the tolerance law; (c) root-rescaling and longdouble failed under the old sequential construction (documented before this increment) — the basis *representation* was never the problem, the accumulation *order* was; (d) the docs' "Next:" pointers rot: the N=25 LC wall pointer in the previous entry's Next: line was already stale (resolved by 636adc2 two entries ago) — annotated in place with a later note rather than silently rewritten, keeping the append-only history honest.

**Next:** ST other families/complex terminations (rest of #16 — Bessel/Legendre/Gaussian ST need their own spectral factors; complex terminations absorb reactive source/load into the end reactance), multi-band/diplexer proper (needs first-principles derivation of complementary reactance-compensation networks), modified impulse/step-invariant variants. [Later note: ST other families shipped as f5f9b76 — see the next entry; complex terminations remain.]

### 2026-12-15 — ST other families: Bessel / Gaussian / Legendre (f5f9b76)

| Item | Commit | What shipped | Verification anchor |
|---|---|---|---|
| ST all-pole families | f5f9b76 | `singly_terminated.py` — `_APPROX` += bessel/gaussian/legendre; Cauer method I is family-agnostic (only P changes), so the side rules, J-dual current side, band transform, and verify chain carried over with zero new synthesis math.  Char polys built from the core families' LHP pole lists (Bessel/Gaussian rescaled to −3 dB @ 1 rad/s, Legendre exact by L_n(1)=1) through the `_factor_tree_poly` balanced tree (extracted from `_chebyshev1_poly`, numerically identical there).  **All three have P(0)=1 for every order** — the DC theorem is satisfied by construction, no parity constraint (unlike Chebyshev-I).  Verification target is the root product −10·Σ_k log10\|1 + x²/p_k²\| (`_allpole_spec_db`) — the strict generalization of the closed forms, never formed from coefficients (the LC-Chebyshev lesson); LP x = w/wc, HP x = wc/w, bands compose over Ω.  rp_db refused for non-Chebyshev families (the spec's default 0.5 must never masquerade as meaningful).  Tolerance law generalized: `_default_tol_db(n, poly)` scales by each family's own coefficient scale. | Full-chain measurement ran the real engine (Cauer + ABCD re-analysis) over all orders × all three sides × LP/HP before caps were set: worst Bessel 7.4e-12 dB, Gaussian 4.9e-13, Legendre 8.0e-8.  Worst tolerance margins over the full ranges: Bessel ≥ 135× (n=20 current HP), Gaussian ≥ 2040× (n=19 load LP), Legendre ≥ 76× (n=24 source LP) — the 25× floor is the design rule, and those measured numbers are in the docstrings.  `_allpole_spec_db` itself pinned against the Butterworth closed form −10·log10(1 + x^2N) fed the Butterworth poles (independent identity check of the helper). |
| Measured ceilings + structural walls | f5f9b76 | Caps Bessel ≤ 21, Gaussian ≤ 19, Legendre ≤ 25 in `_check_st_family`, refusal text carries the wall anatomy: Bessel n=23 CF mis-terminates (n=25 non-positive quotient), Gaussian n=21 CF wall (n=23 positivity), Legendre n≥26 core branch-cut regime.  **Walls proven structural, not numerical**: exact-Fraction cross-checks show the poles at those orders are exact — the failure is in the coefficient algebra (Cauer expansion / polynomial branch), so no root-finder upgrade lifts them; chebyshev2/elliptic stay refused with "roadmap" text (their Cauer targets are unverified ground). | Ceiling-refusal tests match the wall-note text (rc 2, phrase pinned per family); band-leg ceilings measured separately (Bessel 6.4e-12, Gaussian 4.9e-13, Legendre 4.8e-8 dB at cap order). |
| Core Bessel guard | f5f9b76 | `core/prototype.py` — `_bessel_lp` raises a named ValueError when np.roots returns fewer than n LHP roots.  Measured: orders ≤ 26 keep every root (residual ~1e-28 against the exact-Fraction theta recurrence); from 27 up the eigensolve silently loses roots to the coefficient dynamic range (~(2n−1)!! ~ 1e34 — measured 21 of 27 roots at n=27), which would have shipped a silently wrong lower-order filter.  ST cap 21 keeps ST clear of the wall; a balanced-variable root finder to lift the core wall is roadmap. | Guard pinned in `test_core.py`: refusal message at n=27, clean 26-root LHP build at n=26. |
| CLI | f5f9b76 | `cli.py` — **ST dispatch hoisted** to the very top of `_print_lc` (family-agnostic `_print_st_lc`): the old per-branch checks only looked for `st` inside the butterworth/chebyshev1 branches, so new families on LP/HP would have fallen through to "not implemented" text while rc stayed 0 — a latent bug class, caught by the CLI sweep before commit.  Pre-validation gate calls `_check_st_family` for every family (ceiling refusals + roadmap refusals surface as rc-2 errors with the full theorem/wall text); `--st` help updated with all caps; per-family verified lines (dB-ohm for current side).  GUI untouched — ST is core+CLI only and the GUI catches ValueError everywhere. | CLI e2e: 3 families × LP/HP × all sides + BP/BS all sides → rc 0 with real ladders; cap refusals (bessel 23 / gaussian 21 / legendre 27) → rc 2 with wall text; chebyshev2/elliptic → rc 2 "roadmap"; butterworth/chebyshev1 regression unchanged; auto-order flows for Legendre (stopband-driven) and stays refused for Bessel (delay-driven). |
| Tests | f5f9b76 | +41: per-family full-range fidelity pins across orders/sides/responses (worst-measured ceilings), mirror identity g_source == reverse(g_load) for every family, char-poly invariants (P(0)=1, low-order roots exact; every order the coef-vs-root-product spectral identity), grid-free Z_t(current) = r0·P(x)^-1 / H(load) = P(x)^-1 identities to 1e-15 at random complex s, band legs (BP/BS × all sides, resonator product w0² = 1), current-side J-duality (identical g-table, dualized kinds), cap/rp refusals, CLI pins per family.  Three stale "Butterworth-only" refusal tests rewritten to chebyshev2/elliptic.  Root check deliberately lives only at low orders: the coefficient→root round-trip is Wilkinson-ill-conditioned at high order (measured 2.4e-5 at Gaussian n=19) — that is a property of the test methodology, not of P (P itself confirmed exact to 1e-15 by the spectral identity). | Suite **1925 passed, 14 skipped** (baseline 1884 + 40 ST + 1 core).  Assertion trap pinned in-review: tests assert `'verified: ABCD'`, never `'verified' in out` (the refusal text "unverified ground" contains it). |

Design notes worth keeping: (a) the whole increment rode on one structural fact — Cauer method I never touches the *identity* of P, only its coefficients, so every side rule, duality, and band mapping carried over untouched; the new math was confined to pole-sourcing and the verification target; (b) caps must be measured against *where the algebra breaks*, and the break proven structural: the poles at Bessel n=23 / Gaussian n=21 / Legendre n=26 are exact (exact-Fraction cross-checks), so the walls are honest ceilings of this algorithm, not laziness — and the refusal text says so; (c) the root-product verification target is the same discipline as the LC-Chebyshev fix: never compare a construction against itself, compare it against ground truth that shares no arithmetic (here: the coefficient polynomial vs the root product — measured worst deviation Bessel 4.8e-12 / Gaussian 4.2e-13 / Legendre 6.9e-9 dB, the Legendre scale inherited from ~1e8 coefficients at n=25); (d) the CLI dispatch hoist was found by testing the *new* families against the *old* dispatch, not by reading it — per-branch capability checks rot silently, one top-level check is the family-agnostic fix; (e) np.roots' silent root loss (Bessel core, n≥27) is the mirror image of the np.poly lesson: when a library's numerical contract has a measured wall, the wall becomes a named refusal, not a quietly shorter filter.

**Next:** complex terminations (rest of #16 — absorb reactive source/load into the end reactance), multi-band/diplexer proper (needs first-principles derivation of complementary reactance-compensation networks), modified impulse/step-invariant variants.

---

### 2026-12-16..18 — Workbench, Real-World LC Depth & 6-Layer Audit (`2377` tests green)

| Area | What shipped | Verification anchor |
|---|---|---|
| **Coupled-Resonator & Equal-L BP + Balanced + Parasitics + Discrete Fit** | `lc_coupled.py` (shunt-C/series-C coupled-resonator BP, equal-inductor Norton BP), `lc_transforms.py` (`to_balanced_ladder`, parasitic-preserving Norton/π↔T/split/scale), `lc.py` (`with_parasitics` DCR/SRF/ESL, `LCLadder.approx` preservation), `lc_tuning.py` (Discrete Fit E-series optimizer with peak `|S11|` excess guard), unequal `R_S ≠ R_L` Darlington support in GUI & CLI | ABCD `< 1e-10 dB`, passive SPICE MNA cross-check `1.2e-11 .. 1.3e-9 dB`, passivity `≤ 1.0 + 1e-9`, float-ULP `r_source`/`r_load` Touchstone tolerance (`math.isclose(..., rel_tol=1e-9)`) |
| **Active Practicality & Time-Domain Ringing** | Ascending-Q active stage ordering, `100 kΩ` practical divider scaling & `> 200 kΩ` bench note in `active_cascade.py`; ringing cycle-count consistency (`cycles == duration / T_ring`) & aperiodic `0% 1st lobe` wording in `core/timedomain.py` | Active MNA SPICE round-trip `1.3e-15 .. 1.8e-11` across all 5 topologies + user notches; `test_active_cascade.py`, `test_audit_regressions.py` |
| **Bilingual EN/RU Workbench, Presets, Exports & Packaging** | Full EN/RU GUI, charts, logs, PDF reports (`pdf_report.py`), in-app handbook (`docs_dialog.py`), 34 grouped built-in presets (`presets.py`), `.ftr`/`.tfr` import (`ftr_import.py`), cross-platform Windows portable `.exe`/`.zip`, macOS `arm64`/`x86_64` `.dmg`, and Linux `.AppImage`/`.tar.gz` | 34/34 preset CLI ↔ GUI parity (`rc == 0`), 0 RU log leaks, EN/RU PDF tests (`test_i18n.py`, `test_presets.py`, `test_pdf_report.py`, `test_ftr_import.py`) |
| **6-Layer CLI & Calculations Audit + Proof Docs** | Unified `--lc-coupled` post-processing pipeline in `cli.py`, upfront finite/orphan/mutual-exclusion CLI validation (`35/35` adversarial fuzz cases `rc = 2`), permanent regression suite (`tests/test_cli_audit.py`), plus [AGENTS.md](../AGENTS.md) and [docs/VALIDATION_AND_PROOF.md](VALIDATION_AND_PROOF.md) | **2,377 passed, 0 failed** (`QT_QPA_PLATFORM=offscreen pytest -q`); all doc CLI/API examples verified live |
