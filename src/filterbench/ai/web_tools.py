"""Permission-gated headless web & filesystem tools for FilterBench AI Copilot.

Pure-stdlib module (zero PySide6 / matplotlib / third-party HTTP dependencies).
"""

from __future__ import annotations

import contextlib
import html
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

__all__ = [
    "ALLOWED_WRITE_TEXT_EXTENSIONS",
    "INTERACTIVE_EXTRA_TOOL_NAMES",
    "INTERACTIVE_EXTRA_TOOL_SCHEMAS",
    "fb_list_folder",
    "fb_open_project",
    "fb_read_text_file",
    "fb_write_text_file",
    "fb_web_fetch",
    "fb_web_search",
    "dispatch_interactive_tool",
]

INTERACTIVE_EXTRA_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "fb_web_search",
        "fb_web_fetch",
        "fb_list_folder",
        "fb_read_text_file",
        "fb_write_text_file",
        "fb_open_project",
    }
)

ALLOWED_WRITE_TEXT_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".md",
        ".markdown",
        ".txt",
        ".csv",
        ".tsv",
        ".json",
        ".yaml",
        ".yml",
        ".log",
        ".cir",
        ".sp",
        ".net",
        ".s1p",
        ".s2p",
    }
)
_MAX_WRITE_BYTES = 2 * 1024 * 1024

_USER_AGENT = "FilterBench/0.1 (+https://github.com/grebnev-m/FilterBench)"
_MAX_FETCH_BYTES = 262_144


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._in_title = False
        self.title_parts: list[str] = []
        self.parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in ("script", "style", "noscript", "svg"):
            self._skip_depth += 1
        elif t == "title":
            self._in_title = True
        elif t in ("p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "section"):
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("script", "style", "noscript", "svg"):
            self._skip_depth = max(0, self._skip_depth - 1)
        elif t == "title":
            self._in_title = False

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._in_title:
            self.title_parts.append(data)
        self.parts.append(data)

    def extracted(self) -> tuple[str, str]:
        title = " ".join("".join(self.title_parts).split()).strip()
        raw = "".join(self.parts)
        lines = [" ".join(ln.split()) for ln in raw.splitlines()]
        text = "\n".join(ln for ln in lines if ln)
        return title, text


def _http_get_text(url: str, *, timeout_s: float = 15.0) -> tuple[str, str, str]:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": _USER_AGENT,
            "Accept": "text/html,application/json,text/plain;q=0.9,*/*;q=0.5",
        },
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        final_url = str(resp.geturl() or url)
        ctype = str(resp.headers.get("Content-Type") or "")
        raw = resp.read(_MAX_FETCH_BYTES)
    charset = "utf-8"
    m_cs = re.search(r"charset=([A-Za-z0-9._-]+)", ctype, flags=re.I)
    if m_cs:
        charset = m_cs.group(1)
    try:
        text = raw.decode(charset, errors="replace")
    except LookupError:
        text = raw.decode("utf-8", errors="replace")
    return final_url, ctype, text


def _parse_ddg_html(body: str, limit: int) -> list[dict[str, str]]:
    results: list[dict[str, str]] = []
    link_re = re.compile(
        r'<a[^>]*class="[^"]*result__a[^"]*"[^>]*href="([^"]+)"[^>]*>(.*?)</a>',
        flags=re.I | re.S,
    )
    snip_re = re.compile(
        r'<a[^>]*class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</a>|'
        r'<div[^>]*class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</div>',
        flags=re.I | re.S,
    )
    links = list(link_re.finditer(body))
    snips = [
        re.sub(r"<[^>]+>", "", html.unescape(m.group(1) or m.group(2) or "")).strip()
        for m in snip_re.finditer(body)
    ]
    for idx, m in enumerate(links[:limit]):
        raw_href = html.unescape(m.group(1))
        if raw_href.startswith("//"):
            raw_href = "https:" + raw_href
        parsed = urllib.parse.urlparse(raw_href)
        qs = urllib.parse.parse_qs(parsed.query)
        url = qs["uddg"][0] if "uddg" in qs and qs["uddg"] else raw_href
        title = re.sub(r"<[^>]+>", "", html.unescape(m.group(2))).strip()
        title = " ".join(title.split())
        snippet = " ".join(snips[idx].split()) if idx < len(snips) else ""
        if title and url:
            results.append({"title": title, "url": url, "snippet": snippet})
    return results


def _wikipedia_search_fallback(query: str, limit: int) -> list[dict[str, str]]:
    enc = urllib.parse.urlencode(
        {
            "action": "query",
            "list": "search",
            "srsearch": query,
            "srlimit": max(1, min(limit, 8)),
            "format": "json",
            "utf8": "1",
        }
    )
    url = f"https://en.wikipedia.org/w/api.php?{enc}"
    _final, _ct, body = _http_get_text(url, timeout_s=12.0)
    data = json.loads(body)
    hits = ((data.get("query") or {}).get("search") or []) if isinstance(data, dict) else []
    out: list[dict[str, str]] = []
    for item in hits[:limit]:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or "").strip()
        snip = re.sub(r"<[^>]+>", "", html.unescape(str(item.get("snippet") or "")))
        snip = " ".join(snip.split())
        if title:
            slug = urllib.parse.quote(title.replace(" ", "_"))
            out.append(
                {
                    "title": title,
                    "url": f"https://en.wikipedia.org/wiki/{slug}",
                    "snippet": snip,
                }
            )
    return out


def fb_web_search(query: str, max_results: int = 5) -> dict[str, Any]:
    """Search the public web for RF/filter/component specs (titles, URLs, snippets)."""
    q = str(query or "").strip()
    if not q:
        return {"ok": False, "error": "query must be non-empty", "error_type": "ValueError"}
    limit = max(1, min(10, int(max_results or 5)))
    ddg_url = f"https://html.duckduckgo.com/html/?{urllib.parse.urlencode({'q': q})}"
    errors: list[str] = []
    results: list[dict[str, str]] = []
    source = "duckduckgo"
    try:
        _final, _ct, body = _http_get_text(ddg_url, timeout_s=15.0)
        low = body.lower()
        if "anomaly-modal" in low or "challenge-form" in low or "captcha" in low:
            errors.append("search engine presented an anti-bot challenge")
        else:
            results = _parse_ddg_html(body, limit)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        errors.append(f"duckduckgo request failed: {exc}")

    if not results:
        try:
            wiki_hits = _wikipedia_search_fallback(q, limit)
            if wiki_hits:
                results = wiki_hits
                source = "wikipedia"
        except Exception as exc:  # noqa: BLE001
            errors.append(f"wikipedia fallback failed: {exc}")

    if not results and errors:
        return {
            "ok": False,
            "query": q,
            "error": "; ".join(errors),
            "error_type": "NetworkError",
        }
    return {
        "ok": True,
        "query": q,
        "source": source,
        "count": len(results),
        "results": results,
    }


def fb_web_fetch(url: str, max_chars: int = 8000) -> dict[str, Any]:
    """Fetch an HTTP or HTTPS web page / API response and return clean plain text."""
    raw_url = str(url or "").strip()
    parsed = urllib.parse.urlparse(raw_url)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        return {
            "ok": False,
            "error": f"url must be a valid http:// or https:// URL, got {url!r}",
            "error_type": "ValueError",
        }
    cap = max(200, min(20_000, int(max_chars or 8000)))
    try:
        final_url, ctype, body = _http_get_text(raw_url, timeout_s=15.0)
    except urllib.error.HTTPError as exc:
        return {
            "ok": False,
            "url": raw_url,
            "error": f"HTTP {exc.code} fetching {raw_url}",
            "error_type": "HTTPError",
        }
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return {
            "ok": False,
            "url": raw_url,
            "error": f"request failed: {exc}",
            "error_type": "NetworkError",
        }

    title = ""
    if "html" in ctype.lower() or "<html" in body[:500].lower():
        parser = _TextExtractor()
        parser.feed(body)
        title, text = parser.extracted()
    else:
        text = body.strip()
    truncated = len(text) > cap
    return {
        "ok": True,
        "url": final_url,
        "content_type": ctype,
        "title": title,
        "content": text[:cap],
        "truncated": truncated,
    }


def fb_list_folder(path: str, max_entries: int = 80) -> dict[str, Any]:
    """List files and subfolders inside a local directory."""
    raw = str(path or "").strip()
    if not raw:
        return {"ok": False, "error": "path must be non-empty", "error_type": "ValueError"}
    target = Path(raw).expanduser()
    if not target.exists():
        return {
            "ok": False,
            "path": str(target),
            "error": f"folder not found: {target}",
            "error_type": "FileNotFoundError",
        }
    if not target.is_dir():
        return {
            "ok": False,
            "path": str(target),
            "error": f"not a directory: {target}",
            "error_type": "NotADirectoryError",
        }
    cap = max(1, min(200, int(max_entries or 80)))
    entries: list[dict[str, Any]] = []
    try:
        children = sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
        for child in children[:cap]:
            info: dict[str, Any] = {
                "name": child.name,
                "kind": "dir" if child.is_dir() else "file",
            }
            if child.is_file():
                with contextlib.suppress(OSError):
                    info["size_bytes"] = int(child.stat().st_size)
            entries.append(info)
        truncated = len(children) > cap
    except OSError as exc:
        return {"ok": False, "path": str(target), "error": str(exc), "error_type": "OSError"}
    return {
        "ok": True,
        "path": str(target),
        "count": len(entries),
        "truncated": truncated,
        "entries": entries,
    }


def fb_read_text_file(path: str, max_chars: int = 8000) -> dict[str, Any]:
    """Read a UTF-8 text, CSV, JSON, SPICE, Touchstone (.s2p/.s1p), or .ftr file."""
    raw = str(path or "").strip()
    if not raw:
        return {"ok": False, "error": "path must be non-empty", "error_type": "ValueError"}
    target = Path(raw).expanduser()
    if not target.is_file():
        return {
            "ok": False,
            "path": str(target),
            "error": f"file not found: {target}",
            "error_type": "FileNotFoundError",
        }
    cap = max(200, min(24_000, int(max_chars or 8000)))
    try:
        raw_bytes = target.read_bytes()[: cap * 4 + 1024]
    except OSError as exc:
        return {"ok": False, "path": str(target), "error": str(exc), "error_type": "OSError"}
    if b"\x00" in raw_bytes[:1024]:
        return {
            "ok": False,
            "path": str(target),
            "error": "file appears to be binary (contains NUL bytes)",
            "error_type": "ValueError",
        }
    text = raw_bytes.decode("utf-8", errors="replace")
    truncated = len(text) > cap
    return {
        "ok": True,
        "path": str(target),
        "content": text[:cap],
        "truncated": truncated,
    }


def fb_write_text_file(
    out_path: str,
    content: str,
    overwrite: bool = True,
) -> dict[str, Any]:
    """Write a downloadable UTF-8 Markdown, text, CSV, JSON, or RF note file to disk."""
    from .tools import _normalize_new_output_path

    raw = str(out_path or "").strip()
    if not raw:
        return {"ok": False, "error": "out_path must be non-empty", "error_type": "ValueError"}
    if not isinstance(content, str):
        return {"ok": False, "error": "content must be a UTF-8 string", "error_type": "TypeError"}
    if "\x00" in content:
        return {
            "ok": False,
            "error": "content must be plain text (NUL bytes are not allowed)",
            "error_type": "ValueError",
        }
    target = Path(raw).expanduser()
    suffix = target.suffix.lower()
    if not suffix:
        target = target.with_name(target.name + ".md")
        suffix = ".md"
    if suffix not in ALLOWED_WRITE_TEXT_EXTENSIONS:
        allowed_s = ", ".join(sorted(ALLOWED_WRITE_TEXT_EXTENSIONS))
        return {
            "ok": False,
            "path": str(target),
            "error": f"unsupported file extension {suffix!r}; allowed: {allowed_s}",
            "error_type": "ValueError",
        }
    target = _normalize_new_output_path(target)
    if target.exists() and not overwrite:
        return {
            "ok": False,
            "path": str(target),
            "error": f"file already exists and overwrite=False: {target}",
            "error_type": "FileExistsError",
        }
    text = content if (not content or content.endswith("\n")) else (content + "\n")
    encoded = text.encode("utf-8")
    if len(encoded) > _MAX_WRITE_BYTES:
        return {
            "ok": False,
            "path": str(target),
            "error": f"content exceeds max size ({_MAX_WRITE_BYTES} bytes)",
            "error_type": "ValueError",
        }
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(encoded)
    except OSError as exc:
        return {"ok": False, "path": str(target), "error": str(exc), "error_type": "OSError"}
    return {
        "ok": True,
        "path": str(target),
        "filename": target.name,
        "size_bytes": len(encoded),
        "lines": text.count("\n"),
        "downloadable": True,
    }


def fb_open_project(
    source_path: str,
    target_path: str | None = None,
) -> dict[str, Any]:
    """Load a local FilterBench project (.fbench.json/.json) or legacy .ftr/.tfr file."""
    from ..ftr_import import is_ftr_path, load_ftr_file
    from ..project import load_project, save_project

    src_raw = str(source_path or "").strip()
    if not src_raw:
        return {"ok": False, "error": "source_path must be non-empty", "error_type": "ValueError"}
    dst_raw = str(target_path or "").strip()
    if not dst_raw:
        return {
            "ok": False,
            "error": "target_path (active workbench project path) is required",
            "error_type": "ValueError",
        }
    src = Path(src_raw).expanduser()
    if not src.is_file():
        return {
            "ok": False,
            "source_path": str(src),
            "error": f"project file not found: {src}",
            "error_type": "FileNotFoundError",
        }
    try:
        warnings: list[str] = []
        if is_ftr_path(src):
            imp = load_ftr_file(src)
            proj = imp.project
            warnings = list(imp.warnings)
        else:
            proj = load_project(src)
        saved = save_project(proj, dst_raw)
        p = proj.params
        return {
            "ok": True,
            "source_path": str(src),
            "path": str(saved),
            "name": proj.name,
            "domain": p.get("domain"),
            "approx": p.get("approx"),
            "ftype": p.get("ftype"),
            "order": p.get("order"),
            "cutoff_hz": p.get("cutoff_hz"),
            "analog_mode": p.get("analog_mode"),
            "warnings": warnings,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "source_path": str(src),
            "error": str(exc),
            "error_type": type(exc).__name__,
        }


INTERACTIVE_EXTRA_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "fb_web_search",
            "description": (
                "Search the Internet for RF filter, component, inductor Q/SRF, or "
                "specification data (gated by Internet permission policy)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query string."},
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum search results to return (1-10, default 5).",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fb_web_fetch",
            "description": (
                "Fetch plain text from an HTTP/HTTPS URL (public Internet or local LAN; "
                "gated by Internet / Local Network permission policy)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "http:// or https:// URL to fetch."},
                    "max_chars": {
                        "type": "integer",
                        "description": "Max characters of extracted text (default 8000).",
                    },
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fb_list_folder",
            "description": (
                "List files and subfolders in a local directory (requests External Files "
                "permission if outside the active thread folder)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Directory path to list."},
                    "max_entries": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fb_read_text_file",
            "description": (
                "Read a local text/CSV/JSON/SPICE/Touchstone (.s2p/.s1p)/.ftr file "
                "(requests External Files permission if outside the active thread folder)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path to read."},
                    "max_chars": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fb_write_text_file",
            "description": (
                "Write a downloadable Markdown (.md), text (.txt), CSV (.csv), JSON (.json), "
                "or RF note file (e.g. comparison summary, design report, BOM notes, dialog "
                "transcript) into the thread folder so the user can download or open it."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "out_path": {
                        "type": "string",
                        "description": (
                            "Destination filename or path using English ASCII characters "
                            "(e.g. 'summary.md', 'comparison_report.md', 'dialog.md'). "
                            "Relative paths are placed in the active thread folder."
                        ),
                    },
                    "content": {
                        "type": "string",
                        "description": "Full UTF-8 text or Markdown content to write.",
                    },
                    "overwrite": {
                        "type": "boolean",
                        "description": "Overwrite if the file already exists (default true).",
                    },
                },
                "required": ["out_path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fb_open_project",
            "description": (
                "Load an existing local FilterBench project (.fbench.json/.json) or legacy "
                ".ftr/.tfr file completely into the active workbench."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "source_path": {
                        "type": "string",
                        "description": "Path to the local .fbench.json / .json / .ftr file.",
                    },
                    "target_path": {
                        "type": "string",
                        "description": "Destination path (defaults to active_project_path).",
                    },
                },
                "required": ["source_path"],
            },
        },
    },
]

_EXTRA_DISPATCH = {
    "fb_web_search": fb_web_search,
    "fb_web_fetch": fb_web_fetch,
    "fb_list_folder": fb_list_folder,
    "fb_read_text_file": fb_read_text_file,
    "fb_write_text_file": fb_write_text_file,
    "fb_open_project": fb_open_project,
}


def dispatch_interactive_tool(
    name: str, arguments: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Execute one of the interactive web/file tools safely."""
    fn = _EXTRA_DISPATCH.get(str(name or "").strip())
    if fn is None:
        return {
            "ok": False,
            "error": f"unknown interactive tool {name!r}",
            "error_type": "KeyError",
        }
    try:
        return fn(**dict(arguments or {}))
    except TypeError as exc:
        return {
            "ok": False,
            "error": f"invalid arguments for {name}: {exc}",
            "error_type": "TypeError",
        }
