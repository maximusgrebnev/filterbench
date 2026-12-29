"""Headless permission policy & resource classification for FilterBench AI Copilot.

Pure-stdlib module (zero PySide6 / matplotlib imports).
"""

from __future__ import annotations

import ipaddress
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from ..settings import (
    AI_PERMISSION_SCOPES as PERMISSION_SCOPES,
)
from ..settings import (
    VALID_AI_PERMISSION_MODES as VALID_PERMISSION_MODES,
)
from ..settings import (
    default_ai_permissions,
    normalize_ai_permissions,
)

__all__ = [
    "PERMISSION_SCOPES",
    "VALID_PERMISSION_MODES",
    "default_ai_permissions",
    "normalize_ai_permissions",
    "classify_endpoint_scope",
    "is_path_within",
    "classify_tool_permissions",
    "evaluate_permission",
]

_MUTATING_TOOLS: frozenset[str] = frozenset(
    {
        "fb_design_analog",
        "fb_design_digital",
        "fb_load_preset",
        "fb_discrete_fit",
        "fb_sequence_zeros",
        "fb_export_artifact",
        "fb_write_text_file",
        "fb_open_project",
    }
)

_WRITE_PATH_KEYS: tuple[str, ...] = (
    "out_path",
    "apply_out_path",
    "output_path",
    "dest_path",
    "target_path",
)

_ALL_PATH_KEYS: tuple[str, ...] = (
    "project_path",
    "source_path",
    "s2p_path",
    "path",
    *_WRITE_PATH_KEYS,
)


def classify_endpoint_scope(base_url: str) -> str:
    """Classify an HTTP endpoint URL as ``local_network`` or ``internet``."""
    raw = str(base_url or "").strip()
    if not raw:
        return "local_network"
    parsed = urlparse(raw if "://" in raw else f"http://{raw}")
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host or host in ("localhost", "localhost.localdomain"):
        return "local_network"
    if host.endswith(".local") or host.endswith(".localhost") or host.endswith(".lan"):
        return "local_network"
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        if "." not in host:
            return "local_network"
        return "internet"
    if ip.is_loopback or ip.is_private or ip.is_link_local:
        return "local_network"
    return "internet"


def _safe_resolve(path: str | Path) -> Path:
    return Path(path).expanduser().resolve(strict=False)


def is_path_within(path: str | Path, root: str | Path | None) -> bool:
    """Return True if ``path`` resolves inside ``root`` (safe against ``..``)."""
    if not root:
        return False
    try:
        target = _safe_resolve(path)
        base = _safe_resolve(root)
        return target.is_relative_to(base)
    except (OSError, ValueError):
        return False


def classify_tool_permissions(
    tool_name: str,
    arguments: dict[str, Any],
    *,
    artifacts_dir: str | None = None,
    active_project_path: str | None = None,
) -> list[dict[str, str]]:
    """Return ordered permission checks required before running ``tool_name``."""
    if not isinstance(arguments, dict):
        return []
    checks: list[dict[str, str]] = []
    seen: set[tuple[str, str, str]] = set()
    active_resolved = _safe_resolve(active_project_path) if active_project_path else None

    path_items: list[tuple[str, str]] = []
    for key in _ALL_PATH_KEYS:
        raw_val = arguments.get(key)
        if isinstance(raw_val, str) and raw_val.strip():
            path_items.append((key, raw_val.strip()))

    for key, raw_str in path_items:
        p = _safe_resolve(raw_str)
        is_write = key in _WRITE_PATH_KEYS or (
            key == "project_path"
            and tool_name in _MUTATING_TOOLS
            and not any(
                isinstance(arguments.get(wk), str) and str(arguments.get(wk)).strip()
                for wk in ("out_path", "apply_out_path")
            )
        )
        inside_ws = is_path_within(p, artifacts_dir)
        if inside_ws:
            if is_write:
                rec_key = ("workspace_write", "write", str(p))
                if rec_key not in seen:
                    seen.add(rec_key)
                    checks.append(
                        {
                            "scope": "workspace_write",
                            "action": "write",
                            "target": str(p),
                            "tool": tool_name,
                            "detail": f"Write inside thread folder ({tool_name})",
                        }
                    )
            continue

        is_same_as_active = active_resolved is not None and p == active_resolved
        if is_write:
            action = "write"
            detail = f"Modify external file ({tool_name})"
        elif is_same_as_active:
            action = "read_active"
            detail = f"Read open project ({tool_name})"
        else:
            action = "read"
            detail = f"Read external file ({tool_name})"

        rec_key = ("external_files", action, str(p))
        if rec_key not in seen:
            seen.add(rec_key)
            checks.append(
                {
                    "scope": "external_files",
                    "action": action,
                    "target": str(p),
                    "tool": tool_name,
                    "detail": detail,
                }
            )

    if tool_name == "fb_web_search":
        q_preview = str(arguments.get("query") or "").strip()[:120]
        target = "https://html.duckduckgo.com/html/"
        rec_key = ("internet", "network", target)
        if rec_key not in seen:
            seen.add(rec_key)
            checks.append(
                {
                    "scope": "internet",
                    "action": "network",
                    "target": target,
                    "tool": tool_name,
                    "detail": (
                        f"Web search: {q_preview}"
                        if q_preview
                        else "Web search (fb_web_search)"
                    ),
                }
            )

    for url_key in ("url", "endpoint", "base_url"):
        raw_url = arguments.get(url_key)
        if isinstance(raw_url, str) and raw_url.strip():
            scope = classify_endpoint_scope(raw_url)
            rec_key = (scope, "network", raw_url.strip())
            if rec_key not in seen:
                seen.add(rec_key)
                checks.append(
                    {
                        "scope": scope,
                        "action": "network",
                        "target": raw_url.strip(),
                        "tool": tool_name,
                        "detail": f"Network request ({tool_name})",
                    }
                )

    return checks


def evaluate_permission(
    policy: dict[str, str] | None,
    scope: str,
    target: str,
    *,
    action: str = "",
    session_grants: set[tuple[str, str]] | None = None,
) -> str:
    """Resolve effective decision ``'allow' | 'ask' | 'deny'`` for a check."""
    norm = normalize_ai_permissions(policy)
    mode = norm.get(scope, "ask")
    if mode == "deny":
        return "deny"
    if action == "read_active" and scope == "external_files":
        return "allow"
    if mode == "auto":
        return "allow"
    if session_grants is not None and (
        (scope, target) in session_grants or (scope, "*") in session_grants
    ):
        return "allow"
    return "ask"
