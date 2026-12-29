"""Headless MCP harness discovery, snippet builder, and one-click installer for FilterBench.

Pure-stdlib, headless module (no PySide6 / matplotlib).
Supports safely inspecting, installing, updating, and removing the
``filterbench`` MCP server entry across external AI harnesses:

- ``opencode`` — OpenCode (``~/.config/opencode/opencode.json``)
- ``claude_code`` — Claude Code (``~/.claude.json``)
- ``claude_desktop`` — Claude Desktop (``claude_desktop_config.json``)
- ``codex`` — OpenAI Codex CLI (``~/.codex/config.toml``)
- ``antigravity`` — Google Antigravity (``~/.gemini/antigravity/mcp_config.json``)
- ``cursor`` — Cursor (``~/.cursor/mcp.json``)
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import stat
import sys
import tempfile
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .config import resolve_mcp_command

__all__ = [
    "MCP_SERVER_KEY",
    "McpHarnessSpec",
    "McpHarnessStatus",
    "McpInstallResult",
    "MCP_HARNESS_SPECS",
    "MCP_HARNESS_IDS",
    "get_mcp_harness_spec",
    "resolve_harness_config_path",
    "build_harness_entry",
    "build_harness_mcp_snippet",
    "inspect_mcp_harness",
    "inspect_all_mcp_harnesses",
    "install_mcp_harness",
    "remove_mcp_harness",
]

MCP_SERVER_KEY = "filterbench"


@dataclass(frozen=True)
class McpHarnessSpec:
    """Static descriptor for a supported external MCP harness."""

    id: str
    name: str
    config_format: str  # "json" | "toml"
    section_key: str  # "mcp" | "mcpServers" | "mcp_servers"
    supports_http: bool = True
    cli_binary: str = ""


MCP_HARNESS_SPECS: tuple[McpHarnessSpec, ...] = (
    McpHarnessSpec(
        id="opencode",
        name="OpenCode",
        config_format="json",
        section_key="mcp",
        supports_http=True,
        cli_binary="opencode",
    ),
    McpHarnessSpec(
        id="claude_code",
        name="Claude Code",
        config_format="json",
        section_key="mcpServers",
        supports_http=True,
        cli_binary="claude",
    ),
    McpHarnessSpec(
        id="claude_desktop",
        name="Claude Desktop",
        config_format="json",
        section_key="mcpServers",
        supports_http=False,
        cli_binary="",
    ),
    McpHarnessSpec(
        id="codex",
        name="Codex CLI",
        config_format="toml",
        section_key="mcp_servers",
        supports_http=True,
        cli_binary="codex",
    ),
    McpHarnessSpec(
        id="antigravity",
        name="Antigravity",
        config_format="json",
        section_key="mcpServers",
        supports_http=True,
        cli_binary="agy",
    ),
    McpHarnessSpec(
        id="cursor",
        name="Cursor",
        config_format="json",
        section_key="mcpServers",
        supports_http=True,
        cli_binary="cursor",
    ),
)

_SPEC_BY_ID: dict[str, McpHarnessSpec] = {s.id: s for s in MCP_HARNESS_SPECS}
MCP_HARNESS_IDS: tuple[str, ...] = tuple(s.id for s in MCP_HARNESS_SPECS)


@dataclass(frozen=True)
class McpHarnessStatus:
    """Live inspection snapshot for one external MCP harness."""

    id: str
    name: str
    config_path: Path
    resolved_path: Path
    config_format: str
    supports_http: bool
    harness_detected: bool
    config_exists: bool
    installed: bool
    up_to_date: bool
    current_entry: dict[str, Any] | None = None
    error: str = ""


@dataclass(frozen=True)
class McpInstallResult:
    """Result returned by install/remove operations."""

    harness_id: str
    name: str
    action: str  # "installed" | "updated" | "removed" | "unchanged"
    config_path: Path
    resolved_path: Path
    entry: dict[str, Any] | None = None


def get_mcp_harness_spec(harness_id: str) -> McpHarnessSpec:
    key = str(harness_id or "").strip().lower()
    spec = _SPEC_BY_ID.get(key)
    if spec is None:
        allowed = ", ".join(MCP_HARNESS_IDS)
        raise ValueError(f"Unknown MCP harness {harness_id!r}; expected one of: {allowed}")
    return spec


def _normalize_http_url(http_url: str | None) -> str | None:
    if http_url is None:
        return None
    cleaned = str(http_url).strip()
    if not cleaned:
        return None
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(
            f"Invalid MCP HTTP URL {cleaned!r}; expected http(s)://host:port/mcp"
        )
    return cleaned


def resolve_harness_config_path(
    harness_id: str,
    *,
    home: Path | None = None,
    platform: str | None = None,
    env: dict[str, str] | None = None,
) -> Path:
    """Return the canonical MCP config file path for ``harness_id``."""
    spec = get_mcp_harness_spec(harness_id)
    h = Path(home) if home is not None else Path.home()
    plat = platform if platform is not None else sys.platform
    e = env if env is not None else os.environ

    if spec.id == "opencode":
        xdg = str(e.get("XDG_CONFIG_HOME") or "").strip()
        primary = (
            Path(xdg).expanduser() / "opencode" / "opencode.json"
            if xdg
            else h / ".config" / "opencode" / "opencode.json"
        )
        if primary.exists():
            return primary
        legacy = h / ".opencode.json"
        if legacy.exists():
            return legacy
        return primary

    if spec.id == "claude_code":
        return h / ".claude.json"

    if spec.id == "claude_desktop":
        if plat == "darwin":
            return (
                h
                / "Library"
                / "Application Support"
                / "Claude"
                / "claude_desktop_config.json"
            )
        if plat.startswith("win"):
            appdata = str(e.get("APPDATA") or "").strip()
            base = Path(appdata) if appdata else (h / "AppData" / "Roaming")
            return base / "Claude" / "claude_desktop_config.json"
        xdg = str(e.get("XDG_CONFIG_HOME") or "").strip()
        base = Path(xdg).expanduser() if xdg else (h / ".config")
        return base / "Claude" / "claude_desktop_config.json"

    if spec.id == "codex":
        codex_home = str(e.get("CODEX_HOME") or "").strip()
        base = Path(codex_home).expanduser() if codex_home else (h / ".codex")
        return base / "config.toml"

    if spec.id == "antigravity":
        primary = h / ".gemini" / "antigravity" / "mcp_config.json"
        if primary.exists() or primary.is_symlink():
            return primary
        shared = h / ".gemini" / "config" / "mcp_config.json"
        if shared.exists():
            return shared
        return primary

    if spec.id == "cursor":
        return h / ".cursor" / "mcp.json"

    raise ValueError(f"Unhandled MCP harness {spec.id!r}")  # pragma: no cover


def _detect_harness_present(
    spec: McpHarnessSpec,
    config_path: Path,
    *,
    home: Path | None = None,
    platform: str | None = None,
) -> bool:
    h = Path(home) if home is not None else Path.home()
    plat = platform if platform is not None else sys.platform
    if config_path.exists() or config_path.is_symlink():
        return True
    if spec.id != "claude_code" and config_path.parent != h and config_path.parent.exists():
        return True
    if spec.id == "claude_code" and (h / ".claude").exists():
        return True
    if spec.id == "antigravity" and (h / ".gemini" / "antigravity").exists():
        return True
    if plat == "darwin":
        if spec.id == "claude_desktop" and Path("/Applications/Claude.app").exists():
            return True
        if spec.id == "cursor" and Path("/Applications/Cursor.app").exists():
            return True
    return bool(spec.cli_binary and shutil.which(spec.cli_binary))


def _resolved_argv(
    command: str = "filterbench",
    *,
    resolve_command: bool = True,
    core_only: bool = False,
) -> list[str]:
    argv = resolve_mcp_command(command) if resolve_command else [command, "mcp"]
    if core_only and "--core-only" not in argv:
        argv = [*argv, "--core-only"]
    return argv


def build_harness_entry(
    harness_id: str,
    *,
    command: str = "filterbench",
    resolve_command: bool = True,
    core_only: bool = False,
    http_url: str | None = None,
) -> dict[str, Any]:
    """Build the per-server configuration entry dict for ``harness_id``."""
    spec = get_mcp_harness_spec(harness_id)
    url = _normalize_http_url(http_url)

    if url is not None:
        if not spec.supports_http:
            raise ValueError(
                f"{spec.name} config file only supports local stdio MCP servers "
                f"(use stdio mode for {spec.name}, or connect via a remote MCP bridge)."
            )
        if spec.id == "opencode":
            return {"type": "remote", "url": url, "enabled": True}
        if spec.id == "claude_code":
            return {"type": "http", "url": url}
        if spec.id == "codex":
            return {"url": url, "enabled": True}
        if spec.id == "antigravity":
            return {"serverUrl": url}
        if spec.id == "cursor":
            return {"url": url}
        return {"url": url}  # pragma: no cover

    argv = _resolved_argv(
        command, resolve_command=resolve_command, core_only=core_only
    )
    if spec.id == "opencode":
        return {"type": "local", "command": argv, "enabled": True}
    if spec.id == "codex":
        return {"command": argv[0], "args": argv[1:], "enabled": True}
    return {"command": argv[0], "args": argv[1:]}


def _format_toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, list):
        return "[" + ", ".join(_format_toml_value(item) for item in value) + "]"
    raise TypeError(f"Unsupported TOML value type: {type(value).__name__}")


def _format_codex_toml_block(entry: dict[str, Any]) -> str:
    lines = [f"[mcp_servers.{MCP_SERVER_KEY}]"]
    for key, val in entry.items():
        lines.append(f"{key} = {_format_toml_value(val)}")
    return "\n".join(lines) + "\n"


def build_harness_mcp_snippet(
    harness_id: str,
    *,
    command: str = "filterbench",
    resolve_command: bool = True,
    core_only: bool = False,
    http_url: str | None = None,
) -> str:
    """Render a copy-pasteable JSON or TOML configuration snippet for ``harness_id``."""
    spec = get_mcp_harness_spec(harness_id)
    entry = build_harness_entry(
        spec.id,
        command=command,
        resolve_command=resolve_command,
        core_only=core_only,
        http_url=http_url,
    )
    if spec.config_format == "toml":
        return _format_codex_toml_block(entry)
    payload = {spec.section_key: {MCP_SERVER_KEY: entry}}
    return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"


def _resolve_write_target(config_path: Path) -> Path:
    if config_path.is_symlink():
        try:
            return config_path.resolve(strict=False)
        except OSError:
            return config_path
    return config_path


def _atomic_write_text(target: Path, text: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    orig_mode: int | None = None
    if target.exists():
        with contextlib.suppress(OSError):
            orig_mode = stat.S_IMODE(target.stat().st_mode)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        if orig_mode is not None:
            with contextlib.suppress(OSError):
                os.chmod(tmp_name, orig_mode)
        os.replace(tmp_name, target)
    except Exception:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise


_TOML_HEADER_RE = re.compile(r"^\s*\[(\[)?\s*([^\]]+?)\s*(\])?\]\s*(?:#.*)?$")
_TOML_INLINE_KEY_RE = re.compile(
    rf"^\s*(?:{re.escape(MCP_SERVER_KEY)}|\"{re.escape(MCP_SERVER_KEY)}\"|'{re.escape(MCP_SERVER_KEY)}')\s*="
)


def _toml_header_parts(header_body: str) -> list[str]:
    parts: list[str] = []
    for seg in header_body.split("."):
        s = seg.strip()
        if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"'):
            s = s[1:-1]
        parts.append(s)
    return parts


def _is_target_codex_header(parts: list[str]) -> bool:
    return (
        len(parts) >= 2
        and parts[0] == "mcp_servers"
        and parts[1] == MCP_SERVER_KEY
    )


def _strip_from_codex_toml(raw_text: str) -> tuple[str, int | None, bool]:
    lines = raw_text.splitlines(keepends=True)
    out: list[str] = []
    in_target_table = False
    in_mcp_servers_root = False
    insert_idx: int | None = None
    existed = False

    for line in lines:
        m = _TOML_HEADER_RE.match(line)
        if m:
            parts = _toml_header_parts(m.group(2))
            if _is_target_codex_header(parts):
                existed = True
                if insert_idx is None:
                    insert_idx = len(out)
                in_target_table = True
                in_mcp_servers_root = False
                continue
            in_target_table = False
            in_mcp_servers_root = parts == ["mcp_servers"]
            out.append(line)
            continue

        if in_target_table:
            continue

        if in_mcp_servers_root and _TOML_INLINE_KEY_RE.match(line):
            existed = True
            continue

        out.append(line)

    text = "".join(out)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text, insert_idx, existed


def _patch_codex_toml(
    raw_text: str, entry: dict[str, Any] | None
) -> tuple[str, bool]:
    if raw_text.strip():
        try:
            tomllib.loads(raw_text)
        except tomllib.TOMLDecodeError as exc:
            raise ValueError(f"Malformed TOML config: {exc}") from exc

    cleaned, insert_idx, existed = _strip_from_codex_toml(raw_text)
    if entry is None:
        result = cleaned.rstrip("\n") + ("\n" if cleaned.strip() else "")
    else:
        block = _format_codex_toml_block(entry)
        if not cleaned.strip():
            result = block
        elif insert_idx is not None:
            out_lines = cleaned.splitlines(keepends=True)
            pos = min(insert_idx, len(out_lines))
            before = "".join(out_lines[:pos]).rstrip("\n")
            after = "".join(out_lines[pos:]).lstrip("\n")
            parts: list[str] = []
            if before:
                parts.append(before + "\n\n")
            parts.append(block)
            if after:
                parts.append("\n" + after)
            result = "".join(parts)
            if not result.endswith("\n"):
                result += "\n"
        else:
            result = cleaned.rstrip("\n") + "\n\n" + block

    if result.strip():
        try:
            parsed = tomllib.loads(result)
        except tomllib.TOMLDecodeError as exc:  # pragma: no cover
            raise ValueError(f"Generated invalid TOML: {exc}") from exc
        if entry is not None:
            got = (parsed.get("mcp_servers") or {}).get(MCP_SERVER_KEY)
            if got != entry:  # pragma: no cover
                raise ValueError("TOML verification mismatch after patch")
    return result, existed


def _entries_match(
    spec: McpHarnessSpec, current: dict[str, Any], expected: dict[str, Any]
) -> bool:
    if spec.id == "opencode":
        if current.get("enabled") is False:
            return False
        if "url" in expected:
            return (
                current.get("type") == "remote"
                and str(current.get("url") or "").strip() == expected["url"]
            )
        return (
            current.get("type", "local") == "local"
            and list(current.get("command") or []) == list(expected["command"])
        )
    if spec.id == "codex":
        if current.get("enabled") is False:
            return False
        if "url" in expected:
            return str(current.get("url") or "").strip() == expected["url"]
        return (
            str(current.get("command") or "") == expected["command"]
            and list(current.get("args") or []) == list(expected["args"])
        )
    if "url" in expected:
        return str(current.get("url") or "").strip() == expected["url"]
    if "serverUrl" in expected:
        return (
            str(current.get("serverUrl") or current.get("url") or "").strip()
            == expected["serverUrl"]
        )
    return (
        str(current.get("command") or "") == expected["command"]
        and list(current.get("args") or []) == list(expected["args"])
    )


def inspect_mcp_harness(
    harness_id: str,
    *,
    command: str = "filterbench",
    core_only: bool = False,
    http_url: str | None = None,
    config_path: Path | None = None,
    home: Path | None = None,
    platform: str | None = None,
    env: dict[str, str] | None = None,
) -> McpHarnessStatus:
    """Inspect whether ``filterbench`` is configured in ``harness_id``."""
    spec = get_mcp_harness_spec(harness_id)
    cfg_path = (
        Path(config_path)
        if config_path is not None
        else resolve_harness_config_path(
            spec.id, home=home, platform=platform, env=env
        )
    )
    resolved = _resolve_write_target(cfg_path)
    detected = _detect_harness_present(spec, cfg_path, home=home, platform=platform)
    exists = resolved.is_file()

    expected: dict[str, Any] | None = None
    norm_url = _normalize_http_url(http_url)
    if norm_url is None or spec.supports_http:
        expected = build_harness_entry(
            spec.id,
            command=command,
            resolve_command=True,
            core_only=core_only,
            http_url=norm_url,
        )

    if not exists:
        return McpHarnessStatus(
            id=spec.id,
            name=spec.name,
            config_path=cfg_path,
            resolved_path=resolved,
            config_format=spec.config_format,
            supports_http=spec.supports_http,
            harness_detected=detected,
            config_exists=False,
            installed=False,
            up_to_date=False,
            current_entry=None,
            error="",
        )

    try:
        raw_text = resolved.read_text(encoding="utf-8")
        if spec.config_format == "toml":
            data: Any = tomllib.loads(raw_text) if raw_text.strip() else {}
        else:
            data = json.loads(raw_text) if raw_text.strip() else {}
        if not isinstance(data, dict):
            raise ValueError("top-level config is not a mapping")
        section = data.get(spec.section_key)
        entry = (
            section.get(MCP_SERVER_KEY)
            if isinstance(section, dict)
            else None
        )
    except (
        OSError,
        UnicodeDecodeError,
        json.JSONDecodeError,
        tomllib.TOMLDecodeError,
        ValueError,
    ) as exc:
        return McpHarnessStatus(
            id=spec.id,
            name=spec.name,
            config_path=cfg_path,
            resolved_path=resolved,
            config_format=spec.config_format,
            supports_http=spec.supports_http,
            harness_detected=detected,
            config_exists=True,
            installed=False,
            up_to_date=False,
            current_entry=None,
            error=str(exc),
        )

    installed = isinstance(entry, dict)
    up_to_date = bool(
        installed and expected is not None and _entries_match(spec, entry, expected)
    )
    return McpHarnessStatus(
        id=spec.id,
        name=spec.name,
        config_path=cfg_path,
        resolved_path=resolved,
        config_format=spec.config_format,
        supports_http=spec.supports_http,
        harness_detected=detected,
        config_exists=True,
        installed=installed,
        up_to_date=up_to_date,
        current_entry=dict(entry) if isinstance(entry, dict) else None,
        error="",
    )


def inspect_all_mcp_harnesses(
    *,
    command: str = "filterbench",
    core_only: bool = False,
    http_url: str | None = None,
    home: Path | None = None,
    platform: str | None = None,
    env: dict[str, str] | None = None,
) -> list[McpHarnessStatus]:
    return [
        inspect_mcp_harness(
            spec.id,
            command=command,
            core_only=core_only,
            http_url=http_url,
            home=home,
            platform=platform,
            env=env,
        )
        for spec in MCP_HARNESS_SPECS
    ]


def install_mcp_harness(
    harness_id: str,
    *,
    command: str = "filterbench",
    core_only: bool = False,
    http_url: str | None = None,
    config_path: Path | None = None,
    home: Path | None = None,
    platform: str | None = None,
    env: dict[str, str] | None = None,
) -> McpInstallResult:
    """Safely add or update ``filterbench`` inside ``harness_id``'s MCP config."""
    spec = get_mcp_harness_spec(harness_id)
    entry = build_harness_entry(
        spec.id,
        command=command,
        resolve_command=True,
        core_only=core_only,
        http_url=http_url,
    )
    cfg_path = (
        Path(config_path)
        if config_path is not None
        else resolve_harness_config_path(
            spec.id, home=home, platform=platform, env=env
        )
    )
    target = _resolve_write_target(cfg_path)

    if spec.config_format == "toml":
        existing_text = target.read_text(encoding="utf-8") if target.is_file() else ""
        updated_text, existed = _patch_codex_toml(existing_text, entry)
        _atomic_write_text(target, updated_text)
        return McpInstallResult(
            harness_id=spec.id,
            name=spec.name,
            action="updated" if existed else "installed",
            config_path=cfg_path,
            resolved_path=target,
            entry=entry,
        )

    data: dict[str, Any] = {}
    if target.is_file():
        raw_text = target.read_text(encoding="utf-8")
        if raw_text.strip():
            try:
                loaded = json.loads(raw_text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSON in {target}: {exc}") from exc
            if not isinstance(loaded, dict):
                raise ValueError(f"Expected a JSON object in {target}")
            data = loaded

    section = data.get(spec.section_key)
    if section is None:
        section = {}
        data[spec.section_key] = section
    elif not isinstance(section, dict):
        raise ValueError(
            f"Expected {spec.section_key!r} to be a JSON object in {target}"
        )

    existed = MCP_SERVER_KEY in section
    section[MCP_SERVER_KEY] = entry
    payload = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    _atomic_write_text(target, payload)
    return McpInstallResult(
        harness_id=spec.id,
        name=spec.name,
        action="updated" if existed else "installed",
        config_path=cfg_path,
        resolved_path=target,
        entry=entry,
    )


def remove_mcp_harness(
    harness_id: str,
    *,
    config_path: Path | None = None,
    home: Path | None = None,
    platform: str | None = None,
    env: dict[str, str] | None = None,
) -> McpInstallResult:
    """Safely remove ``filterbench`` from ``harness_id``'s MCP config."""
    spec = get_mcp_harness_spec(harness_id)
    cfg_path = (
        Path(config_path)
        if config_path is not None
        else resolve_harness_config_path(
            spec.id, home=home, platform=platform, env=env
        )
    )
    target = _resolve_write_target(cfg_path)
    if not target.is_file():
        return McpInstallResult(
            harness_id=spec.id,
            name=spec.name,
            action="unchanged",
            config_path=cfg_path,
            resolved_path=target,
            entry=None,
        )

    if spec.config_format == "toml":
        existing_text = target.read_text(encoding="utf-8")
        updated_text, existed = _patch_codex_toml(existing_text, None)
        if existed:
            _atomic_write_text(target, updated_text)
        return McpInstallResult(
            harness_id=spec.id,
            name=spec.name,
            action="removed" if existed else "unchanged",
            config_path=cfg_path,
            resolved_path=target,
            entry=None,
        )

    raw_text = target.read_text(encoding="utf-8")
    if not raw_text.strip():
        return McpInstallResult(
            harness_id=spec.id,
            name=spec.name,
            action="unchanged",
            config_path=cfg_path,
            resolved_path=target,
            entry=None,
        )
    try:
        loaded = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed JSON in {target}: {exc}") from exc
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected a JSON object in {target}")
    section = loaded.get(spec.section_key)
    if not isinstance(section, dict) or MCP_SERVER_KEY not in section:
        return McpInstallResult(
            harness_id=spec.id,
            name=spec.name,
            action="unchanged",
            config_path=cfg_path,
            resolved_path=target,
            entry=None,
        )
    del section[MCP_SERVER_KEY]
    payload = json.dumps(loaded, indent=2, ensure_ascii=False) + "\n"
    _atomic_write_text(target, payload)
    return McpInstallResult(
        harness_id=spec.id,
        name=spec.name,
        action="removed",
        config_path=cfg_path,
        resolved_path=target,
        entry=None,
    )
