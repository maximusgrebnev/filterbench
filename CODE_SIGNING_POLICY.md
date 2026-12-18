# Code Signing Policy

## Free Code Signing

Free code signing for Windows release binaries is provided by [SignPath.io](https://signpath.io/), using a certificate issued by the [SignPath Foundation](https://signpath.org/).

## Project & Licensing Scope

- **Project:** FilterBench — open-source electronic filter synthesis and Analog/RF EDA workbench (`https://filterbench.org`)
- **Repository:** `https://github.com/maximusgrebnev/filterbench`
- **License:** [Apache License, Version 2.0](LICENSE) (OSI-approved, no proprietary components, no dual-licensing restrictions)
- **Signed Artifacts:** Only FilterBench's own Windows executables built from this repository (`FilterBench-Portable-v*-win64.exe` and `FilterBench.exe` inside `FilterBench-Portable-v*-win64.zip`). No third-party standalone tools are bundled or signed.

## Team Roles & Access Controls

All maintainers, committers, reviewers, and release approvers secure their GitHub and SignPath accounts with multi-factor authentication (MFA / 2FA).

- **Committers & Maintainers:** [@maximusgrebnev](https://github.com/maximusgrebnev)
- **Reviewers & Release Approvers:** [@maximusgrebnev](https://github.com/maximusgrebnev)

## Build Integrity & Provenance

- All release artifacts submitted for code signing are built exclusively in public, reproducible **GitHub Actions** workflows running on **GitHub-hosted runners** (`windows-latest`) triggered from tagged release commits (`v*`) in `.github/workflows/build-windows-portable.yml`.
- Local developer builds are never submitted for signing.
- Every release build passes FilterBench's automated verification suite (self-verifying ABCD, linear-AC MNA SPICE, and frozen-executable smoke tests) before artifact upload.
- Every signing request requires explicit approver confirmation before the signed artifact is attached to the corresponding GitHub Release together with updated `SHA256SUMS.txt`.

## Privacy Policy

FilterBench runs **100% locally and offline**:

- It does **not** collect, transmit, or store telemetry, usage analytics, crash reports, or personal user data.
- It makes **zero** outbound network connections during synthesis, simulation, plotting, or export.
- All user settings, presets, and filter project files remain strictly on the user's local storage (`FilterBench_Data/`, `~/.filterbench/`, or user-selected folders).

## Security Reporting

To report a suspected security issue, compromised artifact, or signing policy concern, see [SECURITY.md](SECURITY.md).
