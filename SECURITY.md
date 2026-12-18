# Security Policy

## Supported Versions

Security fixes and integrity updates are provided for the latest release line:

| Version | Supported |
|---|---|
| `0.1.x` | Yes |

## Reporting a Vulnerability

Please report suspected security vulnerabilities, malicious behavior, or build/packaging integrity concerns privately via GitHub Security Advisories:

- https://github.com/maximusgrebnev/filterbench/security/advisories/new

Please include steps to reproduce, affected version/platform, and any relevant sample input files (`.fbench.json`, `.ftr`, `.s2p`). You will receive an initial acknowledgment within 72 hours.

## Verifying Official Downloads

Official binaries are published exclusively on GitHub Releases:

- https://github.com/maximusgrebnev/filterbench/releases

You can verify downloaded files against the `SHA256SUMS.txt` / `SHA256SUMS-linux.txt` files attached to each release:

- **Windows (PowerShell):** `Get-FileHash .\FilterBench-Portable-v0.1.4-win64.exe -Algorithm SHA256`
- **macOS / Linux:** `shasum -a 256 FilterBench-*`

## Code Signing

See [CODE_SIGNING_POLICY.md](CODE_SIGNING_POLICY.md) for FilterBench's code signing provenance, privacy, and approval policy.
