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
- ``deepseek_harness`` — DeepSeek Harness (``~/.dsh/profiles/desktop/cordis.patch.yml``)
- ``zcode`` — ZCode / Z.ai (``~/.zcode/cli/config.json``)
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
    config_format: str  # "json" | "toml" | "yaml"
    section_key: str  # "mcp" | "mcpServers" | "mcp_servers" | "mcp.servers" | "insert"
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
    McpHarnessSpec(
        id="deepseek_harness",
        name="DeepSeek Harness",
        config_format="yaml",
        section_key="insert",
        supports_http=True,
        cli_binary="dsh",
    ),
    McpHarnessSpec(
        id="zcode",
        name="ZCode (Z.ai)",
        config_format="json",
        section_key="mcp.servers",
        supports_http=True,
        cli_binary="zcode",
    ),
)

_SPEC_BY_ID: dict[str, McpHarnessSpec] = {s.id: s for s in MCP_HARNESS_SPECS}
_HARNESS_ALIASES: dict[str, str] = {
    "deepseek": "deepseek_harness",
    "dsh": "deepseek_harness",
    "zai": "zcode",
    "z.ai": "zcode",
    "z_ai": "zcode",
}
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
    key = _HARNESS_ALIASES.get(key, key)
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

    if spec.id == "deepseek_harness":
        dsh_home_raw = str(e.get("DSH_HOME") or "").strip()
        dsh_home = Path(dsh_home_raw).expanduser() if dsh_home_raw else (h / ".dsh")
        desktop_patch = dsh_home / "profiles" / "desktop" / "cordis.patch.yml"
        if desktop_patch.exists() or desktop_patch.is_symlink():
            return desktop_patch
        for fallback in (
            dsh_home / "profiles" / "web" / "cordis.patch.yml",
            dsh_home / "cordis.patch.yml",
        ):
            if fallback.exists() or fallback.is_symlink():
                return fallback
        return desktop_patch

    if spec.id == "zcode":
        zcode_home_raw = str(e.get("ZCODE_HOME") or "").strip()
        zcode_home = Path(zcode_home_raw).expanduser() if zcode_home_raw else (h / ".zcode")
        return zcode_home / "cli" / "config.json"

    raise ValueError(f"Unhandled MCP harness {spec.id!r}")  # pragma: no cover


def _detect_harness_present(
    spec: McpHarnessSpec,
    config_path: Path,
    *,
    home: Path | None = None,
    platform: str | None = None,
    env: dict[str, str] | None = None,
) -> bool:
    h = Path(home) if home is not None else Path.home()
    plat = platform if platform is not None else sys.platform
    e = env if env is not None else os.environ
    if config_path.exists() or config_path.is_symlink():
        return True
    if spec.id != "claude_code" and config_path.parent != h and config_path.parent.exists():
        return True
    if spec.id == "claude_code" and (h / ".claude").exists():
        return True
    if spec.id == "antigravity" and (h / ".gemini" / "antigravity").exists():
        return True
    if spec.id == "deepseek_harness":
        dsh_home_raw = str(e.get("DSH_HOME") or "").strip()
        dsh_home = Path(dsh_home_raw).expanduser() if dsh_home_raw else (h / ".dsh")
        if dsh_home.exists():
            return True
        if plat == "darwin" and (
            (h / "Library" / "Application Support" / "DeepSeek Harness").exists()
            or (h / "Library" / "Application Support" / "@deepseek-ai" / "dsh-desktop").exists()
            or Path("/Applications/DeepSeek Harness.app").exists()
        ):
            return True
    if spec.id == "zcode":
        zcode_home_raw = str(e.get("ZCODE_HOME") or "").strip()
        zcode_home = Path(zcode_home_raw).expanduser() if zcode_home_raw else (h / ".zcode")
        if zcode_home.exists():
            return True
        if plat == "darwin" and (
            (h / "Library" / "Application Support" / "ZCode").exists()
            or Path("/Applications/ZCode.app").exists()
        ):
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
        if spec.id == "deepseek_harness":
            return {
                "serverName": MCP_SERVER_KEY,
                "transport": "streamable-http",
                "url": url,
            }
        if spec.id == "zcode":
            return {"type": "http", "url": url}
        return {"url": url}  # pragma: no cover

    argv = _resolved_argv(
        command, resolve_command=resolve_command, core_only=core_only
    )
    if spec.id == "opencode":
        return {"type": "local", "command": argv, "enabled": True}
    if spec.id == "codex":
        return {"command": argv[0], "args": argv[1:], "enabled": True}
    if spec.id == "deepseek_harness":
        return {
            "serverName": MCP_SERVER_KEY,
            "transport": "stdio",
            "command": argv[0],
            "args": argv[1:],
        }
    if spec.id == "zcode":
        return {"type": "stdio", "command": argv[0], "args": argv[1:]}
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


_DSH_SERVER_ROW_PLUGIN = "@deepseek-ai/dsh-mcp-manager/server"
_DSH_LEGACY_CLIENT_PLUGIN = "@deepseek-ai/dsh-mcp-client"
_DSH_ROW_ID = f"mcp-server-{MCP_SERVER_KEY}"
_DSH_MATCH_IDS = frozenset({_DSH_ROW_ID, f"mcp-{MCP_SERVER_KEY}"})


def _format_dsh_yaml_block(entry: dict[str, Any]) -> str:
    """Format one ``@deepseek-ai/dsh-mcp-manager/server`` Cordis patch insert block."""
    lines = [
        "- insert:",
        f"    - id: {_DSH_ROW_ID}",
        f'      name: "{_DSH_SERVER_ROW_PLUGIN}"',
        "      config:",
        f"        serverName: {entry['serverName']}",
        f"        transport: {entry['transport']}",
    ]
    if entry.get("transport") == "streamable-http":
        lines.append(f"        url: {json.dumps(str(entry['url']), ensure_ascii=False)}")
    else:
        lines.append(f"        command: {json.dumps(str(entry['command']), ensure_ascii=False)}")
        args = [str(a) for a in (entry.get("args") or [])]
        if args:
            lines.append("        args:")
            for arg in args:
                lines.append(f"          - {json.dumps(arg, ensure_ascii=False)}")
        else:
            lines.append("        args: []")
    return "\n".join(lines) + "\n"


def _build_nested_section_payload(
    section_key: str, server_key: str, entry: dict[str, Any]
) -> dict[str, Any]:
    parts = [p for p in section_key.split(".") if p]
    payload: dict[str, Any] = {server_key: entry}
    for part in reversed(parts):
        payload = {part: payload}
    return payload


def _get_nested_section(
    data: dict[str, Any], section_key: str, *, target: Path | None = None
) -> dict[str, Any] | None:
    cur: Any = data
    for part in [p for p in section_key.split(".") if p]:
        if not isinstance(cur, dict):
            loc = f" in {target}" if target is not None else ""
            raise ValueError(f"Expected {section_key!r} to be a JSON object{loc}")
        cur = cur.get(part)
        if cur is None:
            return None
    if not isinstance(cur, dict):
        loc = f" in {target}" if target is not None else ""
        raise ValueError(f"Expected {section_key!r} to be a JSON object{loc}")
    return cur


def _ensure_nested_section(
    data: dict[str, Any], section_key: str, *, target: Path
) -> dict[str, Any]:
    cur: dict[str, Any] = data
    for part in [p for p in section_key.split(".") if p]:
        nxt = cur.get(part)
        if nxt is None:
            nxt = {}
            cur[part] = nxt
        elif not isinstance(nxt, dict):
            raise ValueError(f"Expected {section_key!r} to be a JSON object in {target}")
        cur = nxt
    return cur


def build_harness_mcp_snippet(
    harness_id: str,
    *,
    command: str = "filterbench",
    resolve_command: bool = True,
    core_only: bool = False,
    http_url: str | None = None,
) -> str:
    """Render a copy-pasteable JSON, TOML, or YAML configuration snippet for ``harness_id``."""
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
    if spec.config_format == "yaml":
        return _format_dsh_yaml_block(entry)
    payload = _build_nested_section_payload(spec.section_key, MCP_SERVER_KEY, entry)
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


# ---------------------------------------------------------------------------
# Surgical DeepSeek Harness YAML patcher (preserves comments, siblings & !!js)
# ---------------------------------------------------------------------------


def _yaml_strip_comment(raw: str) -> str:
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(raw):
        if escaped:
            escaped = False
            continue
        if in_double:
            if ch == "\\":
                escaped = True
            elif ch == '"':
                in_double = False
            continue
        if in_single:
            if ch == "'":
                in_single = False
            continue
        if ch == '"':
            in_double = True
        elif ch == "'":
            in_single = True
        elif ch == "#" and (idx == 0 or raw[idx - 1].isspace()):
            return raw[:idx].rstrip()
    return raw.strip()


def _parse_yaml_scalar(raw: str) -> Any:
    s = _yaml_strip_comment(raw)
    if not s:
        return ""
    if s.startswith('"') and s.endswith('"') and len(s) >= 2:
        try:
            return json.loads(s)
        except json.JSONDecodeError:
            return s[1:-1]
    if s.startswith("'") and s.endswith("'") and len(s) >= 2:
        return s[1:-1].replace("''", "'")
    low = s.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        if not inner:
            return []
        try:
            parsed = json.loads(s)
            if isinstance(parsed, list):
                return parsed
        except json.JSONDecodeError:
            pass
        items: list[Any] = []
        buf: list[str] = []
        in_s = False
        in_d = False
        esc = False
        for ch in inner:
            if esc:
                buf.append(ch)
                esc = False
                continue
            if in_d:
                buf.append(ch)
                if ch == "\\":
                    esc = True
                elif ch == '"':
                    in_d = False
                continue
            if in_s:
                buf.append(ch)
                if ch == "'":
                    in_s = False
                continue
            if ch == '"':
                in_d = True
                buf.append(ch)
            elif ch == "'":
                in_s = True
                buf.append(ch)
            elif ch == ",":
                items.append(_parse_yaml_scalar("".join(buf)))
                buf = []
            else:
                buf.append(ch)
        if buf:
            items.append(_parse_yaml_scalar("".join(buf)))
        return items
    return s


def _validate_dsh_yaml_text(raw_text: str) -> None:
    """Verify ``raw_text`` is empty, ``[]``, or a valid top-level YAML sequence."""
    first_meaningful: str | None = None
    for idx, line in enumerate(raw_text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if line.startswith("\t") or re.match(r"^ *\t", line):
            raise ValueError(
                f"Malformed YAML patch (line {idx}): tabs are not allowed for indentation"
            )
        if first_meaningful is None:
            if stripped == "---":
                continue
            first_meaningful = stripped
            if not (
                stripped == "[]"
                or stripped == "-"
                or stripped.startswith("- ")
            ):
                raise ValueError(
                    "Malformed YAML patch: expected a top-level YAML sequence "
                    "(list of patch entries)"
                )


def _parse_dsh_item_lines(item_lines: list[str]) -> dict[str, Any]:
    """Extract ``id``, ``name``, ``disabled``, and ``config`` from one DSH YAML item."""
    meta: dict[str, Any] = {"id": "", "name": "", "disabled": False, "config": {}}
    if not item_lines:
        return meta
    first = item_lines[0]
    m_first = re.match(r"^( *)-\s*(.*)$", first)
    if not m_first:
        return meta
    item_indent = len(m_first.group(1))
    prop_indent: int | None = None
    in_config = False
    cfg_indent: int | None = None
    in_args = False
    args_indent: int | None = None
    cfg: dict[str, Any] = {}

    normalized: list[tuple[int, str]] = []
    if m_first.group(2).strip():
        normalized.append((item_indent + 2, m_first.group(2).strip()))
    for raw_line in item_lines[1:]:
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            continue
        ind = len(raw_line) - len(raw_line.lstrip(" "))
        normalized.append((ind, raw_line.strip()))

    for ind, text in normalized:
        if prop_indent is None:
            prop_indent = ind
        if in_args:
            if args_indent is None and text.startswith("-"):
                args_indent = ind
            if args_indent is not None and ind >= args_indent and text.startswith("-"):
                val_part = text[1:].strip()
                cfg.setdefault("args", []).append(str(_parse_yaml_scalar(val_part)))
                continue
            in_args = False
            args_indent = None

        if in_config:
            if ind <= prop_indent:
                in_config = False
                cfg_indent = None
            else:
                if cfg_indent is None:
                    cfg_indent = ind
                if ind == cfg_indent and ":" in text:
                    k, v = text.split(":", 1)
                    key = k.strip()
                    val_s = _yaml_strip_comment(v)
                    if key == "args":
                        if not val_s:
                            cfg["args"] = []
                            in_args = True
                            args_indent = None
                        else:
                            parsed_v = _parse_yaml_scalar(val_s)
                            cfg["args"] = (
                                [str(x) for x in parsed_v]
                                if isinstance(parsed_v, list)
                                else [str(parsed_v)]
                            )
                    else:
                        cfg[key] = _parse_yaml_scalar(val_s)
                continue

        if ind == prop_indent and ":" in text:
            k, v = text.split(":", 1)
            key = k.strip()
            val_s = _yaml_strip_comment(v)
            if key == "id":
                meta["id"] = str(_parse_yaml_scalar(val_s))
            elif key == "name":
                meta["name"] = str(_parse_yaml_scalar(val_s))
            elif key == "disabled":
                meta["disabled"] = _parse_yaml_scalar(val_s) is True
            elif key == "config":
                in_config = True
                cfg_indent = None

    meta["config"] = cfg
    return meta


def _dsh_item_matches_target(meta: dict[str, Any]) -> bool:
    if str(meta.get("id") or "").strip() in _DSH_MATCH_IDS:
        return True
    name = str(meta.get("name") or "").strip()
    cfg = meta.get("config") or {}
    return (
        name in (_DSH_SERVER_ROW_PLUGIN, _DSH_LEGACY_CLIENT_PLUGIN)
        and str(cfg.get("serverName") or "").strip() == MCP_SERVER_KEY
    )


def _dsh_meta_to_entry(meta: dict[str, Any]) -> dict[str, Any]:
    cfg = dict(meta.get("config") or {})
    entry: dict[str, Any] = {
        "serverName": str(cfg.get("serverName") or MCP_SERVER_KEY),
        "transport": str(cfg.get("transport") or "stdio"),
    }
    if entry["transport"] == "streamable-http" or "url" in cfg:
        entry["url"] = str(cfg.get("url") or "")
    if "command" in cfg:
        entry["command"] = str(cfg.get("command") or "")
        entry["args"] = [str(a) for a in (cfg.get("args") or [])]
    if meta.get("disabled"):
        entry["disabled"] = True
    return entry


def _scan_and_strip_dsh_yaml(
    raw_text: str,
) -> tuple[str, int | None, dict[str, Any] | None]:
    """Scan ``cordis.patch.yml`` and return ``(cleaned, insert_idx, found_entry)``."""
    _validate_dsh_yaml_text(raw_text)
    lines = raw_text.splitlines(keepends=True)

    chunks: list[tuple[str, list[str]]] = []
    cur_kind = "raw"
    cur_lines: list[str] = []

    for line in lines:
        if re.match(r"^-(?:\s|$)", line):
            if cur_lines:
                chunks.append((cur_kind, cur_lines))
            cur_kind = "item"
            cur_lines = [line]
        else:
            cur_lines.append(line)
    if cur_lines:
        chunks.append((cur_kind, cur_lines))

    out_lines: list[str] = []
    insert_idx: int | None = None
    found_entry: dict[str, Any] | None = None

    for kind, ch_lines in chunks:
        if kind != "item":
            out_lines.extend(ch_lines)
            continue

        head = _yaml_strip_comment(ch_lines[0])
        if re.match(r"^-\s+insert\s*:\s*$", head):
            body = ch_lines[1:]
            child_indent: int | None = None
            for bl in body:
                m_c = re.match(r"^( +)-(?:\s|$)", bl)
                if m_c:
                    child_indent = len(m_c.group(1))
                    break
            if child_indent is None:
                out_lines.extend(ch_lines)
                continue

            prefix_lines: list[str] = []
            children: list[list[str]] = []
            cur_child: list[str] | None = None
            child_re = re.compile(rf"^{' ' * child_indent}-(?:\s|$)")
            for bl in body:
                if child_re.match(bl):
                    if cur_child is not None:
                        children.append(cur_child)
                    cur_child = [bl]
                elif cur_child is None:
                    prefix_lines.append(bl)
                else:
                    cur_child.append(bl)
            if cur_child is not None:
                children.append(cur_child)

            kept_children: list[list[str]] = []
            matched_here = False
            for child in children:
                meta = _parse_dsh_item_lines(child)
                if _dsh_item_matches_target(meta):
                    matched_here = True
                    if found_entry is None:
                        found_entry = _dsh_meta_to_entry(meta)
                else:
                    kept_children.append(child)

            if not matched_here:
                out_lines.extend(ch_lines)
            elif not kept_children:
                if insert_idx is None:
                    insert_idx = len(out_lines)
            else:
                out_lines.append(ch_lines[0])
                out_lines.extend(prefix_lines)
                for kc in kept_children:
                    out_lines.extend(kc)
                if insert_idx is None:
                    insert_idx = len(out_lines)
            continue

        meta = _parse_dsh_item_lines(ch_lines)
        if _dsh_item_matches_target(meta):
            if found_entry is None:
                found_entry = _dsh_meta_to_entry(meta)
            if insert_idx is None:
                insert_idx = len(out_lines)
            continue

        out_lines.extend(ch_lines)

    cleaned = "".join(out_lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned, insert_idx, found_entry


def _inspect_dsh_yaml(raw_text: str) -> dict[str, Any] | None:
    if not raw_text.strip():
        return None
    _, _, found = _scan_and_strip_dsh_yaml(raw_text)
    return found


def _patch_dsh_yaml(
    raw_text: str, entry: dict[str, Any] | None
) -> tuple[str, bool]:
    """Upsert or remove our ``@deepseek-ai/dsh-mcp-manager/server`` row in ``cordis.patch.yml``."""
    cleaned, insert_idx, found = _scan_and_strip_dsh_yaml(raw_text)
    existed = found is not None

    if entry is None:
        result = cleaned.rstrip("\n") + ("\n" if cleaned.strip() else "")
    else:
        cleaned_no_empty = re.sub(r"(?m)^\s*\[\]\s*(?:#.*)?\n?", "", cleaned)
        block = _format_dsh_yaml_block(entry)
        if not cleaned_no_empty.strip():
            result = block
        elif insert_idx is not None:
            out_lines = cleaned_no_empty.splitlines(keepends=True)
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
            result = cleaned_no_empty.rstrip("\n") + "\n\n" + block

    if result.strip():
        _validate_dsh_yaml_text(result)
        if entry is not None:
            got = _inspect_dsh_yaml(result)
            if got != entry:  # pragma: no cover
                raise ValueError("YAML verification mismatch after patch")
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
    if spec.id == "deepseek_harness":
        if current.get("disabled") is True:
            return False
        if str(current.get("serverName") or "") != expected["serverName"]:
            return False
        if str(current.get("transport") or "") != expected["transport"]:
            return False
        if expected["transport"] == "streamable-http":
            return str(current.get("url") or "").strip() == expected["url"]
        return (
            str(current.get("command") or "") == expected["command"]
            and list(current.get("args") or []) == list(expected["args"])
        )
    if spec.id == "zcode":
        if current.get("enabled") is False or current.get("enable") is False:
            return False
        if "url" in expected:
            return (
                current.get("type", "http") in ("http", "streamable-http")
                and str(current.get("url") or "").strip() == expected["url"]
            )
        return (
            current.get("type", "stdio") == "stdio"
            and str(current.get("command") or "") == expected["command"]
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
    detected = _detect_harness_present(
        spec, cfg_path, home=home, platform=platform, env=env
    )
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
        if spec.config_format == "yaml":
            entry = _inspect_dsh_yaml(raw_text)
        else:
            if spec.config_format == "toml":
                data: Any = tomllib.loads(raw_text) if raw_text.strip() else {}
            else:
                data = json.loads(raw_text) if raw_text.strip() else {}
            if not isinstance(data, dict):
                raise ValueError("top-level config is not a mapping")
            section = _get_nested_section(data, spec.section_key)
            entry = section.get(MCP_SERVER_KEY) if isinstance(section, dict) else None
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

    if spec.config_format == "yaml":
        existing_text = target.read_text(encoding="utf-8") if target.is_file() else ""
        updated_text, existed = _patch_dsh_yaml(existing_text, entry)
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

    section = _ensure_nested_section(data, spec.section_key, target=target)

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

    if spec.config_format == "yaml":
        existing_text = target.read_text(encoding="utf-8")
        updated_text, existed = _patch_dsh_yaml(existing_text, None)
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
    section = _get_nested_section(loaded, spec.section_key, target=target)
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
