# FilterBench — Complete Documentation Bundle

Welcome to the **FilterBench** engineering documentation package. Every document in this bundle is grounded directly in the shipped source code, verified by live CLI/API execution, and maintained under the self-verification rules in [AGENTS.md](../AGENTS.md).

---

## Documentation Index

| Document | Scope & Contents | Best For |
|---|---|---|
| **[ARCHITECTURE.md](ARCHITECTURE.md)** | Layered architecture diagrams, headless/GUI boundary, unified LC / Active SPICE / Digital pipelines, core data models, GUI variant architecture, and cross-platform packaging runtime. | Understanding how FilterBench fits together |
| **[MODULES_REFERENCE.md](MODULES_REFERENCE.md)** | Complete catalog of all modules across `core/` (8), top-level `filterbench/` (26), `ui/` (12), and `packaging/` — public classes, functions, invariants, and paired tests. | Navigating the codebase and Python API |
| **[MATH_REFERENCE.md](MATH_REFERENCE.md)** | Full mathematical formulas, normalization conventions, synthesis algorithms (7 analog families, LC/Darlington/Fujisawa/Coupled/ST, real-world Q & parasitics, transforms, active biquads & MNA SPICE, digital IIR/FIR, matching, all-pass, ringing) and structural realizability theorems. | Auditing equations, conventions & limits |
| **[CLI_REFERENCE.md](CLI_REFERENCE.md)** | Complete CLI specification for all 7 subcommands (`design`, `iir`, `fir`, `match`, `s2p`, `allpass`, `gui`), every flag, defaults, mutual-exclusion rules, exit codes (`0`/`2`), and verified recipes. | Automating synthesis from terminals & scripts |
| **[FILE_FORMATS.md](FILE_FORMATS.md)** | Native `.fbench.json` project schema, Touchstone v1.0 `.s1p`/`.s2p` read/write, MNA-verified SPICE netlists, `.ftr`/`.tfr` import, and CSV/SVG/PDF exports. | Authoring, parsing, or interoperating with files |
| **[BATCH_AND_PRODUCTION.md](BATCH_AND_PRODUCTION.md)** | Headless server tuning (`MPLBACKEND=Agg`, `OMP_NUM_THREADS=1`), parallel CSV/`xargs` pipelines, Python `ProcessPoolExecutor` orchestrator, `.fbench.json` CI checks, and GitHub Actions templates. | Scaling to 100s–10,000s of production filters |
| **[VALIDATION_AND_PROOF.md](VALIDATION_AND_PROOF.md)** | 5 core proof axioms, 6-layer validation pyramid (coverage, pairwise CLI matrix, independent SciPy/ABCD/SPICE MNA oracles, fuzzing, 34-preset CLI↔GUI parity, EN/RU leak scan), acceptance tolerances, and change-type matrix. | Proving correctness after every update |
| **[DEPENDENCIES.md](DEPENDENCIES.md)** & **[RELEASE.md](RELEASE.md)** | Complete dependency & license inventory (Apache-2.0, BSD, MIT, LGPL-3.0) and cross-platform release/packaging gates (Windows portable, macOS DMG, Linux AppImage, SignPath). | Auditing licenses & cutting verified releases |
| **[AGENTS.md](../AGENTS.md)** | Mandatory contributor & AI agent playbook: how to modify modules safely, synchronize CLI/GUI/EN-RU/exports, avoid known pitfalls, bump versions, and pass the sign-off gate. | Modifying or extending FilterBench |
| **[ROADMAP.md](ROADMAP.md)** & **[Track A2b Agent Plan](plans/v0.2.1_track_a2b/README.md)** | Strategic roadmap (`v0.2` → `v1.0`) plus audited agent specs for Track A2b (`FB-01` Biquad Cards/Auto-EQ/CWT & `FB-02` Crossover Alignment/Min-Phase). | Planning & implementing upcoming releases |
| **[FEATURE_TRACKING.md](FEATURE_TRACKING.md)** & **[CHANGELOG.md](../CHANGELOG.md)** | Shipped capability matrix, realizability proof history, engineering verification log, and versioned release changelog. | Tracking implemented status & release history |
| **[SECURITY.md](../SECURITY.md)** & **[CODE_SIGNING_POLICY.md](../CODE_SIGNING_POLICY.md)** | Vulnerability reporting, SHA-256 download verification, offline privacy policy, and SignPath code-signing provenance. | Security & compliance review |

---

## Recommended Reading Order by Role

- **RF / Analog / DSP Engineer:** [README.md](../README.md) → [MATH_REFERENCE.md](MATH_REFERENCE.md) → [CLI_REFERENCE.md](CLI_REFERENCE.md) → in-app **Docs (`F1`)**.
- **Production / DevOps / CI Engineer:** [CLI_REFERENCE.md](CLI_REFERENCE.md) → [BATCH_AND_PRODUCTION.md](BATCH_AND_PRODUCTION.md) → [VALIDATION_AND_PROOF.md](VALIDATION_AND_PROOF.md).
- **Contributor / Coding Agent:** [AGENTS.md](../AGENTS.md) → [ARCHITECTURE.md](ARCHITECTURE.md) → [MODULES_REFERENCE.md](MODULES_REFERENCE.md) → [VALIDATION_AND_PROOF.md](VALIDATION_AND_PROOF.md).
