"""Headless MCP server for FilterBench.

Pure headless: no PySide6 / matplotlib imports.
The ``mcp`` package is optional (``ai`` extra); when missing, :func:`main`
prints the install hint to stderr and returns exit code 2.
"""

from __future__ import annotations

import argparse
import sys
from typing import Any

from filterbench.ai.guides import (
    MCP_GUIDE_RESOURCES,
    MCP_WORKFLOW_PROMPTS,
    audit_filter,
    design_filter,
    design_match,
    equalize_delay,
    optimize_discrete,
    run_montecarlo,
)

__all__ = [
    "DEFAULT_MCP_HTTP_HOST",
    "DEFAULT_MCP_HTTP_PATH",
    "DEFAULT_MCP_HTTP_PORT",
    "MCP_INSTALL_HINT",
    "VALID_MCP_TRANSPORTS",
    "_import_mcp_server_cls",
    "audit_filter",
    "create_mcp_server",
    "design_filter",
    "design_match",
    "equalize_delay",
    "main",
    "optimize_discrete",
    "run_mcp_server",
    "run_montecarlo",
]

MCP_INSTALL_HINT = "MCP support requires the 'ai' extra: uv sync --extra ai (or pip install 'filterbench[ai]')"
VALID_MCP_TRANSPORTS: tuple[str, ...] = ("stdio", "streamable-http", "sse")
DEFAULT_MCP_HTTP_HOST = "127.0.0.1"
DEFAULT_MCP_HTTP_PORT = 8766
DEFAULT_MCP_HTTP_PATH = "/mcp"
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def _import_mcp_server_cls() -> Any:
    first_exc: ImportError | None = None
    try:
        from mcp.server.mcpserver import MCPServer

        return MCPServer
    except ImportError as exc:
        first_exc = exc
    try:
        from mcp.server.fastmcp import FastMCP

        return FastMCP
    except ImportError as exc:
        missing = getattr(first_exc, "name", None)
        if first_exc is not None and missing not in (
            "mcp",
            "mcp.server",
            "mcp.server.mcpserver",
        ):
            raise ImportError(
                f"{MCP_INSTALL_HINT} (underlying ImportError: {first_exc})"
            ) from first_exc
        raise ImportError(MCP_INSTALL_HINT) from exc


def _register_tool(srv: Any, fn: Any) -> None:
    add_tool = getattr(srv, "add_tool", None)
    if callable(add_tool):
        add_tool(fn)
        return
    tool_decorator = getattr(srv, "tool", None)
    if callable(tool_decorator):
        tool_decorator()(fn)
        return
    raise TypeError(f"{type(srv).__name__} supports neither add_tool nor tool()")


def _register_prompt(srv: Any, fn: Any) -> None:
    prompt_decorator = getattr(srv, "prompt", None)
    if callable(prompt_decorator):
        prompt_decorator()(fn)
        return
    add_prompt = getattr(srv, "add_prompt", None)
    if callable(add_prompt):
        add_prompt(fn)


def _register_resource(
    srv: Any,
    uri: str,
    *,
    name: str,
    title: str,
    description: str,
    fn: Any,
) -> None:
    res_decorator = getattr(srv, "resource", None)
    if not callable(res_decorator):
        return
    try:
        res_decorator(
            uri,
            name=name,
            title=title,
            description=description,
            mime_type="text/markdown",
        )(fn)
    except TypeError:
        try:
            res_decorator(
                uri,
                name=name,
                description=description,
                mime_type="text/markdown",
            )(fn)
        except TypeError:
            res_decorator(uri)(fn)


def create_mcp_server(*, include_extended: bool = True) -> Any:
    """Create an MCP server exposing FilterBench tools, guide resources, and workflow prompts."""
    from filterbench import __version__
    from filterbench.ai.client import FILTER_COPILOT_SYSTEM_PROMPT
    from filterbench.ai.tools import EXTENDED_TOOL_NAMES, REQUIRED_TOOL_NAMES

    server_cls = _import_mcp_server_cls()
    try:
        srv = server_cls(
            "FilterBench",
            instructions=FILTER_COPILOT_SYSTEM_PROMPT,
            version=__version__,
        )
    except TypeError:
        try:
            srv = server_cls("FilterBench", instructions=FILTER_COPILOT_SYSTEM_PROMPT)
        except TypeError:
            srv = server_cls("FilterBench")

    import filterbench.ai.tools as tools_module

    for name in REQUIRED_TOOL_NAMES:
        _register_tool(srv, getattr(tools_module, name))
    if include_extended:
        for name in EXTENDED_TOOL_NAMES:
            _register_tool(srv, getattr(tools_module, name))

    for uri, r_name, r_title, r_desc, r_fn in MCP_GUIDE_RESOURCES:
        _register_resource(
            srv,
            uri,
            name=r_name,
            title=r_title,
            description=r_desc,
            fn=r_fn,
        )

    for prompt_fn in MCP_WORKFLOW_PROMPTS:
        _register_prompt(srv, prompt_fn)

    return srv


def _normalize_http_path(path: str) -> str:
    cleaned = str(path or DEFAULT_MCP_HTTP_PATH).strip() or DEFAULT_MCP_HTTP_PATH
    if not cleaned.startswith("/"):
        cleaned = "/" + cleaned
    return cleaned


def run_mcp_server(
    srv: Any,
    *,
    transport: str = "stdio",
    host: str = DEFAULT_MCP_HTTP_HOST,
    port: int = DEFAULT_MCP_HTTP_PORT,
    path: str = DEFAULT_MCP_HTTP_PATH,
    stateless_http: bool = False,
) -> None:
    """Run ``srv`` over stdio, Streamable HTTP, or legacy SSE."""
    tr = str(transport or "stdio").strip().lower()
    if tr not in VALID_MCP_TRANSPORTS:
        allowed = ", ".join(VALID_MCP_TRANSPORTS)
        raise ValueError(f"Unknown MCP transport {transport!r}; expected one of: {allowed}")
    if tr == "stdio":
        srv.run(transport="stdio")
        return

    port_i = int(port)
    if not (1 <= port_i <= 65535):
        raise ValueError(f"MCP port must be in 1..65535, got {port_i}")
    host_s = str(host or DEFAULT_MCP_HTTP_HOST).strip() or DEFAULT_MCP_HTTP_HOST
    norm_path = _normalize_http_path(path)
    endpoint = (
        f"http://{host_s}:{port_i}{norm_path}"
        if tr == "streamable-http"
        else f"http://{host_s}:{port_i}/sse"
    )
    print(f"FilterBench MCP ({tr}) listening on {endpoint}", file=sys.stderr, flush=True)
    if host_s.lower() not in _LOOPBACK_HOSTS:
        print(
            "Warning: FilterBench MCP HTTP has no built-in authentication — "
            "bind only on a trusted LAN, VPN, or SSH tunnel.",
            file=sys.stderr,
            flush=True,
        )

    if tr == "streamable-http":
        try:
            srv.run(
                transport="streamable-http",
                host=host_s,
                port=port_i,
                streamable_http_path=norm_path,
                stateless_http=bool(stateless_http),
            )
            return
        except TypeError:
            settings = getattr(srv, "settings", None)
            if settings is not None:
                for attr, val in (
                    ("host", host_s),
                    ("port", port_i),
                    ("streamable_http_path", norm_path),
                    ("stateless_http", bool(stateless_http)),
                ):
                    if hasattr(settings, attr):
                        setattr(settings, attr, val)
            srv.run(transport="streamable-http")
            return

    try:
        srv.run(transport="sse", host=host_s, port=port_i)
    except TypeError:
        settings = getattr(srv, "settings", None)
        if settings is not None:
            for attr, val in (("host", host_s), ("port", port_i)):
                if hasattr(settings, attr):
                    setattr(settings, attr, val)
        srv.run(transport="sse")


def _run_harness_cli_action(args: argparse.Namespace) -> int:
    from filterbench.ai.mcp_install import (
        MCP_HARNESS_IDS,
        inspect_all_mcp_harnesses,
        install_mcp_harness,
        remove_mcp_harness,
    )

    http_url = str(getattr(args, "http_url", "") or "").strip() or None
    core_only = bool(getattr(args, "core_only", False))

    if getattr(args, "status", False):
        rows = inspect_all_mcp_harnesses(core_only=core_only, http_url=http_url)
        for st in rows:
            if st.error:
                state = f"error ({st.error})"
            elif st.installed and st.up_to_date:
                state = "connected"
            elif st.installed:
                state = "installed (update available)"
            elif st.harness_detected:
                state = "detected (not added)"
            else:
                state = "not detected"
            print(f"{st.id:15s} {st.name:15s} [{state}]  {st.config_path}")
        return 0

    install_target = getattr(args, "install", None)
    if install_target:
        targets = (
            list(MCP_HARNESS_IDS)
            if str(install_target).strip().lower() == "all"
            else [str(install_target).strip().lower()]
        )
        rc = 0
        for hid in targets:
            try:
                res = install_mcp_harness(hid, core_only=core_only, http_url=http_url)
                print(f"{res.action}: {res.name} -> {res.config_path}")
            except (ValueError, OSError) as exc:
                print(f"error ({hid}): {exc}", file=sys.stderr)
                rc = 2
        return rc

    remove_target = getattr(args, "remove", None)
    if remove_target:
        targets = (
            list(MCP_HARNESS_IDS)
            if str(remove_target).strip().lower() == "all"
            else [str(remove_target).strip().lower()]
        )
        rc = 0
        for hid in targets:
            try:
                res = remove_mcp_harness(hid)
                print(f"{res.action}: {res.name} ({res.config_path})")
            except (ValueError, OSError) as exc:
                print(f"error ({hid}): {exc}", file=sys.stderr)
                rc = 2
        return rc

    return -1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="filterbench-mcp")
    parser.add_argument(
        "--core-only",
        action="store_true",
        help="expose only the 8 core tools (default: all 13)",
    )
    parser.add_argument(
        "--transport",
        default="stdio",
        choices=VALID_MCP_TRANSPORTS,
        help="MCP transport protocol (default: stdio)",
    )
    parser.add_argument(
        "--host",
        default=DEFAULT_MCP_HTTP_HOST,
        help=f"bind host for HTTP/SSE transport (default: {DEFAULT_MCP_HTTP_HOST})",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_MCP_HTTP_PORT,
        help=f"bind port for HTTP/SSE transport (default: {DEFAULT_MCP_HTTP_PORT})",
    )
    parser.add_argument(
        "--path",
        default=DEFAULT_MCP_HTTP_PATH,
        help=f"URL path for streamable-http transport (default: {DEFAULT_MCP_HTTP_PATH})",
    )
    parser.add_argument(
        "--stateless",
        action="store_true",
        help="enable stateless JSON-RPC mode on streamable-http transport",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="list detected external MCP harnesses and FilterBench registration status",
    )
    parser.add_argument(
        "--install",
        metavar="HARNESS",
        default=None,
        help="add/update FilterBench MCP in a harness config (opencode|claude_code|claude_desktop|codex|antigravity|cursor|deepseek_harness|zcode|all)",
    )
    parser.add_argument(
        "--remove",
        metavar="HARNESS",
        default=None,
        help="remove FilterBench MCP from a harness config (or 'all')",
    )
    parser.add_argument(
        "--http-url",
        default=None,
        help="register remote streamable-http URL with --install",
    )
    args = parser.parse_args(argv)
    action_rc = _run_harness_cli_action(args)
    if action_rc >= 0:
        return action_rc
    try:
        _import_mcp_server_cls()
    except ImportError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    srv = create_mcp_server(include_extended=not args.core_only)
    try:
        run_mcp_server(
            srv,
            transport=args.transport,
            host=args.host,
            port=args.port,
            path=args.path,
            stateless_http=bool(args.stateless),
        )
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
