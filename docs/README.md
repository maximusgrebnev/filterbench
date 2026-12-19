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
| **[BATCH_AND_PRODUCTION.md](BATCH_AND_PRODUCTION.md)** | Headless server tuning (`MPLBACKEND=Agg`, `OMP_NUM_THREADS=1`), parallel CSV/`xargs` pipelines, Python `ProcessPoolExecutor` orchestrator, `.fbench.json` CI checks, and GitHub Actions templates. | Scaling to 100s–10,000s of production filters |
| **[VALIDATION_AND_PROOF.md](VALIDATION_AND_PROOF.md)** | 5 core proof axioms, 6-layer validation pyramid (coverage, pairwise CLI matrix, independent SciPy/ABCD/SPICE MNA oracles, fuzzing, 34-preset CLI↔GUI parity, EN/RU leak scan), acceptance tolerances, and change-type matrix. | Proving correctness after every update |
| **[AGENTS.md](../AGENTS.md)** | Mandatory contributor & AI agent playbook: how to modify modules safely, synchronize CLI/GUI/EN-RU/exports, avoid known pitfalls, bump versions, and pass the sign-off gate. | Modifying or extending FilterBench |
| **[ROADMAP.md](ROADMAP.md)** | Strategic roadmap (`v0.2` → `v1.0`): commercial-grade filter CAD scorecard, approved Track A → B → C → Distributed RF execution sequence, verification oracles, and best-in-class differentiators. | Planning upcoming releases & milestones |
| **[FEATURE_TRACKING.md](FEATURE_TRACKING.md)** | Shipped capability matrix, realizability proof history, and chronological engineering verification log. | Implemented status & verification history |

---

## Recommended Reading Order by Role

- **RF / Analog / DSP Engineer:** [README.md](../README.md) → [MATH_REFERENCE.md](MATH_REFERENCE.md) → [CLI_REFERENCE.md](CLI_REFERENCE.md) → in-app **Docs (`F1`)**.
- **Production / DevOps / CI Engineer:** [CLI_REFERENCE.md](CLI_REFERENCE.md) → [BATCH_AND_PRODUCTION.md](BATCH_AND_PRODUCTION.md) → [VALIDATION_AND_PROOF.md](VALIDATION_AND_PROOF.md).
- **Contributor / Coding Agent:** [AGENTS.md](../AGENTS.md) → [ARCHITECTURE.md](ARCHITECTURE.md) → [MODULES_REFERENCE.md](MODULES_REFERENCE.md) → [VALIDATION_AND_PROOF.md](VALIDATION_AND_PROOF.md).
