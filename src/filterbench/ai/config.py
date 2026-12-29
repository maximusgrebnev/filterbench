"""OpenCode-compatible provider/model config and persistent chat threads for FilterBench.

Pure-stdlib, headless module: no PySide6 / matplotlib and no third-party HTTP
dependencies.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import sys
import tempfile
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from ..settings import (
    VALID_AI_EFFORT_LEVELS,
    default_ai_workspace_dir,
    default_settings_path,
    normalize_ai_effort,
)

__all__ = [
    "DEFAULT_OPENCODE_CONFIG_JSON",
    "EXAMPLE_MODELS_CONFIG_JSON",
    "PROVIDER_PRESETS",
    "VALID_AI_EFFORT_LEVELS",
    "ProviderPreset",
    "ModelEndpoint",
    "ParsedOpenCodeConfig",
    "ChatThread",
    "ThreadStore",
    "expand_env_tokens",
    "is_example_models_config",
    "strip_example_models_from_config",
    "normalize_ai_effort",
    "normalize_openai_base_url",
    "slugify_provider_id",
    "fetch_openai_models",
    "upsert_provider_models_in_config",
    "import_models_json",
    "parse_opencode_config",
    "default_opencode_config_paths",
    "resolve_ai_workspace_root",
    "resolve_mcp_command",
    "sanitize_english_folder_segment",
    "format_thread_markdown",
    "thread_artifacts_dir",
    "build_opencode_mcp_snippet",
    "build_claude_cursor_mcp_snippet",
]

_ENV_TOKEN_RE = re.compile(r"\{env:([A-Za-z_][A-Za-z0-9_]*)\}")

_DEFAULT_CONTEXT_LIMIT = 32768
_DEFAULT_MAX_OUTPUT_TOKENS = 4096

DEFAULT_OPENCODE_CONFIG_JSON: str = json.dumps(
    {
        "$schema": "https://opencode.ai/config.json",
        "model": "local/my-local-model",
        "provider": {
            "local": {
                "name": "Local (Ollama / llama.cpp)",
                "options": {
                    "baseURL": "http://127.0.0.1:8080/v1",
                    "apiKey": "not-needed",
                    "headers": {},
                },
                "models": {
                    "my-local-model": {
                        "name": "Local Model",
                        "limit": {"context": 32768, "output": 4096},
                    },
                },
            },
            "openai": {
                "name": "OpenAI",
                "options": {
                    "baseURL": "https://api.openai.com/v1",
                    "apiKey": "{env:OPENAI_API_KEY}",
                    "headers": {},
                },
                "models": {
                    "gpt-4o": {
                        "name": "GPT-4o",
                        "limit": {"context": 128000, "output": 16384},
                    },
                },
            },
        },
    },
    indent=2,
    ensure_ascii=False,
) + "\n"

#: Alias clarifying that the shipped JSON is a visual placeholder example only.
EXAMPLE_MODELS_CONFIG_JSON: str = DEFAULT_OPENCODE_CONFIG_JSON


def _is_example_local_entry(prov: Any) -> bool:
    if not isinstance(prov, dict):
        return False
    opts = prov.get("options") if isinstance(prov.get("options"), dict) else {}
    url = str(opts.get("baseURL") or opts.get("base_url") or prov.get("baseURL") or "").rstrip("/")
    key = str(opts.get("apiKey") or opts.get("api_key") or prov.get("apiKey") or "").strip()
    mods = prov.get("models")
    return (
        url == "http://127.0.0.1:8080/v1"
        and key in ("not-needed", "")
        and isinstance(mods, dict)
        and set(mods.keys()) in ({"my-local-model"}, {"basalt-ada"})
    )


def _is_example_openai_entry(prov: Any) -> bool:
    if not isinstance(prov, dict):
        return False
    opts = prov.get("options") if isinstance(prov.get("options"), dict) else {}
    url = str(opts.get("baseURL") or opts.get("base_url") or prov.get("baseURL") or "").rstrip("/")
    key = str(opts.get("apiKey") or opts.get("api_key") or prov.get("apiKey") or "").strip()
    mods = prov.get("models")
    return (
        url == "https://api.openai.com/v1"
        and key == "{env:OPENAI_API_KEY}"
        and isinstance(mods, dict)
        and set(mods.keys()) == {"gpt-4o"}
    )


def is_example_models_config(raw_json: str | dict[str, Any]) -> bool:
    """Return True if ``raw_json`` is empty or only contains untouched shipped examples."""
    if isinstance(raw_json, str):
        if not raw_json.strip():
            return True
        try:
            data = json.loads(raw_json)
        except json.JSONDecodeError:
            return False
    elif isinstance(raw_json, dict):
        data = raw_json
    else:
        return False
    if not isinstance(data, dict):
        return False
    provs = data.get("provider")
    if not isinstance(provs, dict):
        provs = data.get("providers")
    if not isinstance(provs, dict) or not provs:
        return True
    for pid, pdata in provs.items():
        if pid == "local" and _is_example_local_entry(pdata):
            continue
        if pid == "openai" and _is_example_openai_entry(pdata):
            continue
        return False
    return True


def strip_example_models_from_config(raw_json: str) -> str:
    """Remove untouched shipped example providers.

    Returns ``""`` if no user-configured providers remain.
    """
    if not raw_json or not raw_json.strip():
        return ""
    try:
        data = json.loads(raw_json)
    except json.JSONDecodeError:
        return raw_json
    if not isinstance(data, dict):
        return raw_json
    pkey = "provider" if isinstance(data.get("provider"), dict) else (
        "providers" if isinstance(data.get("providers"), dict) else None
    )
    if pkey is None:
        return ""
    provs = dict(data[pkey])
    changed = False
    if "local" in provs and _is_example_local_entry(provs["local"]):
        del provs["local"]
        changed = True
    if "openai" in provs and _is_example_openai_entry(provs["openai"]):
        del provs["openai"]
        changed = True
    if not changed:
        return raw_json
    if not provs:
        return ""
    data[pkey] = provs
    cur_model = str(data.get("model") or "").strip()
    if cur_model in ("local/my-local-model", "local/basalt-ada", "openai/gpt-4o"):
        data.pop("model", None)
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


def _now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _as_int(value: Any, default: int) -> int:
    try:
        if isinstance(value, bool):
            return default
        return int(value)
    except (TypeError, ValueError):
        return default


def expand_env_tokens(value: str) -> str:
    """Replace ``{env:VAR_NAME}`` tokens with ``os.environ`` values."""
    if not isinstance(value, str) or "{env:" not in value:
        return value if isinstance(value, str) else ""
    return _ENV_TOKEN_RE.sub(lambda m: os.environ.get(m.group(1), ""), value)


@dataclass(frozen=True)
class ProviderPreset:
    """Quick-fill preset for adding any local or cloud OpenAI-compatible provider."""

    id: str
    name: str
    base_url: str
    default_model: str = ""
    api_key_placeholder: str = ""
    requires_api_key: bool = False
    context_limit: int = _DEFAULT_CONTEXT_LIMIT
    max_output_tokens: int = _DEFAULT_MAX_OUTPUT_TOKENS


PROVIDER_PRESETS: tuple[ProviderPreset, ...] = (
    ProviderPreset(
        id="custom",
        name="Custom OpenAI-Compatible",
        base_url="",
        default_model="",
        api_key_placeholder="Optional for local · or sk-... / {env:API_KEY}",
        requires_api_key=False,
        context_limit=32768,
        max_output_tokens=4096,
    ),
    ProviderPreset(
        id="ollama",
        name="Ollama (Local)",
        base_url="http://127.0.0.1:11434/v1",
        default_model="qwen2.5-coder:14b",
        api_key_placeholder="Not required for local Ollama",
        requires_api_key=False,
        context_limit=32768,
        max_output_tokens=4096,
    ),
    ProviderPreset(
        id="lmstudio",
        name="LM Studio (Local)",
        base_url="http://127.0.0.1:1234/v1",
        default_model="",
        api_key_placeholder="Not required for local LM Studio",
        requires_api_key=False,
        context_limit=32768,
        max_output_tokens=4096,
    ),
    ProviderPreset(
        id="local_server",
        name="llama.cpp / vLLM / Local Server",
        base_url="http://127.0.0.1:8080/v1",
        default_model="",
        api_key_placeholder="Optional API key (leave blank if none)",
        requires_api_key=False,
        context_limit=65536,
        max_output_tokens=8192,
    ),
    ProviderPreset(
        id="openai",
        name="OpenAI",
        base_url="https://api.openai.com/v1",
        default_model="gpt-4o",
        api_key_placeholder="sk-... or {env:OPENAI_API_KEY}",
        requires_api_key=True,
        context_limit=128000,
        max_output_tokens=16384,
    ),
    ProviderPreset(
        id="deepseek",
        name="DeepSeek",
        base_url="https://api.deepseek.com/v1",
        default_model="deepseek-chat",
        api_key_placeholder="sk-... or {env:DEEPSEEK_API_KEY}",
        requires_api_key=True,
        context_limit=65536,
        max_output_tokens=8192,
    ),
    ProviderPreset(
        id="zai",
        name="Z.ai (GLM)",
        base_url="https://api.z.ai/api/paas/v4",
        default_model="glm-4.7",
        api_key_placeholder="API key or {env:ZAI_API_KEY}",
        requires_api_key=True,
        context_limit=128000,
        max_output_tokens=8192,
    ),
    ProviderPreset(
        id="openrouter",
        name="OpenRouter",
        base_url="https://openrouter.ai/api/v1",
        default_model="anthropic/claude-sonnet-4",
        api_key_placeholder="sk-or-... or {env:OPENROUTER_API_KEY}",
        requires_api_key=True,
        context_limit=128000,
        max_output_tokens=8192,
    ),
    ProviderPreset(
        id="gemini",
        name="Google Gemini (OpenAI API)",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        default_model="gemini-2.5-pro",
        api_key_placeholder="AIza... or {env:GEMINI_API_KEY}",
        requires_api_key=True,
        context_limit=1000000,
        max_output_tokens=16384,
    ),
    ProviderPreset(
        id="groq",
        name="Groq",
        base_url="https://api.groq.com/openai/v1",
        default_model="llama-3.3-70b-versatile",
        api_key_placeholder="gsk_... or {env:GROQ_API_KEY}",
        requires_api_key=True,
        context_limit=128000,
        max_output_tokens=8192,
    ),
)


def normalize_openai_base_url(base_url: str) -> str:
    """Validate and normalize an OpenAI-compatible provider base URL."""
    raw = str(base_url or "").strip()
    if not raw:
        raise ValueError("Base URL is required (e.g. http://127.0.0.1:11434/v1)")
    expanded = expand_env_tokens(raw).strip()
    parsed = urlparse(expanded)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(
            f"Invalid base URL {raw!r}; expected http://... or https://..."
        )
    cleaned = raw.rstrip("/")
    for suffix in ("/chat/completions", "/completions", "/models"):
        if cleaned.lower().endswith(suffix):
            cleaned = cleaned[: -len(suffix)].rstrip("/")
    return cleaned


def slugify_provider_id(name: str, base_url: str = "") -> str:
    """Derive a clean provider key from a display name or base URL host."""
    src = str(name or "").strip().lower()
    if not src and base_url:
        host = (urlparse(expand_env_tokens(base_url)).hostname or "").lower()
        src = host.replace("api.", "").split(".")[0] if host else "custom"
    slug = re.sub(r"[^a-z0-9]+", "-", src).strip("-")
    return slug[:32] or "custom"


def _first_str(*values: Any) -> str:
    for value in values:
        if isinstance(value, str) and value.strip():
            return value
    return ""


def _extract_model_record(item: Any) -> dict[str, Any] | None:
    if isinstance(item, str):
        mid = item.strip()
        return {"id": mid, "name": mid} if mid else None
    if not isinstance(item, dict):
        return None
    mid = _first_str(item.get("id"), item.get("model"), item.get("name"))
    if not mid:
        return None
    display = _first_str(item.get("display_name"), item.get("name"), mid)
    rec: dict[str, Any] = {"id": mid, "name": display}
    meta = item.get("meta") if isinstance(item.get("meta"), dict) else {}
    ctx = _as_int(
        item.get("context_length")
        or item.get("max_context_length")
        or item.get("context_window")
        or item.get("n_ctx_train")
        or meta.get("n_ctx_train"),
        0,
    )
    if ctx > 0:
        rec["context_limit"] = ctx
    out_tok = _as_int(
        item.get("max_output_tokens") or item.get("max_completion_tokens"),
        0,
    )
    if out_tok > 0:
        rec["max_output_tokens"] = out_tok
    return rec


def fetch_openai_models(
    base_url: str,
    api_key: str = "",
    *,
    headers: dict[str, str] | None = None,
    timeout_s: float = 8.0,
) -> list[dict[str, Any]]:
    """Query ``GET <base_url>/models`` and return discovered model dicts."""
    norm = normalize_openai_base_url(base_url)
    resolved_url = expand_env_tokens(norm).rstrip("/")
    resolved_key = expand_env_tokens(str(api_key or "")).strip()
    url = f"{resolved_url}/models"
    req_headers: dict[str, str] = {
        "Accept": "application/json",
        "User-Agent": "FilterBench/0.1",
    }
    if resolved_key and resolved_key.lower() not in ("not-needed", "none", "local"):
        req_headers["Authorization"] = f"Bearer {resolved_key}"
    if headers:
        for hk, hv in headers.items():
            if hk and hv is not None:
                req_headers[str(hk)] = expand_env_tokens(str(hv))

    req = urllib.request.Request(url, headers=req_headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=float(timeout_s)) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        body = ""
        with contextlib.suppress(Exception):
            body = exc.read().decode("utf-8", errors="replace").strip()[:160]
        detail = f": {body}" if body else ""
        raise RuntimeError(f"HTTP {exc.code} from {url}{detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Could not reach {url}: {exc.reason}") from exc
    except OSError as exc:
        raise RuntimeError(f"Connection failed for {url}: {exc}") from exc

    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Invalid JSON from {url}: {exc}") from exc

    raw_items: Any = None
    if isinstance(payload, dict):
        raw_items = payload.get("data")
        if raw_items is None:
            raw_items = payload.get("models")
    elif isinstance(payload, list):
        raw_items = payload

    if not isinstance(raw_items, list):
        raise RuntimeError(f"Unexpected /models response structure from {url}")

    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for item in raw_items:
        rec = _extract_model_record(item)
        if rec is None or rec["id"] in seen:
            continue
        seen.add(rec["id"])
        out.append(rec)
    return out


def upsert_provider_models_in_config(
    raw_json: str,
    *,
    base_url: str,
    models: list[dict[str, Any]] | list[str],
    provider_id: str = "",
    provider_name: str = "",
    api_key: str = "",
    set_default: bool = False,
    headers: dict[str, str] | None = None,
) -> tuple[str, str]:
    """Non-destructively add or update a provider and its models in JSON config."""
    norm_url = normalize_openai_base_url(base_url)
    norm_models: list[dict[str, Any]] = []
    for item in models:
        if isinstance(item, str):
            mid = item.strip()
            if mid:
                norm_models.append({"id": mid, "name": mid})
        elif isinstance(item, dict):
            mid = str(item.get("id") or "").strip()
            if not mid:
                continue
            entry: dict[str, Any] = {
                "id": mid,
                "name": str(item.get("name") or mid).strip() or mid,
            }
            ctx = _as_int(item.get("context_limit"), 0)
            out_tok = _as_int(item.get("max_output_tokens"), 0)
            if ctx > 0:
                entry["context_limit"] = ctx
            if out_tok > 0:
                entry["max_output_tokens"] = out_tok
            norm_models.append(entry)
    if not norm_models:
        raise ValueError("Enter or select at least one model ID")

    cleaned_existing = strip_example_models_from_config(raw_json)
    data: dict[str, Any] = {}
    if cleaned_existing and cleaned_existing.strip():
        try:
            loaded = json.loads(cleaned_existing)
            if isinstance(loaded, dict):
                data = loaded
        except json.JSONDecodeError:
            data = {}

    if "provider" not in data or not isinstance(data.get("provider"), dict):
        if isinstance(data.get("providers"), dict):
            data["provider"] = dict(data.pop("providers"))
        else:
            data["provider"] = {}

    pid = slugify_provider_id(provider_id or provider_name, norm_url)
    pname = str(provider_name or "").strip() or pid
    providers_map: dict[str, Any] = data["provider"]
    existing_prov = providers_map.get(pid)
    prov_obj: dict[str, Any] = (
        dict(existing_prov) if isinstance(existing_prov, dict) else {}
    )
    prov_obj["name"] = pname

    opts = prov_obj.get("options")
    opts_dict: dict[str, Any] = dict(opts) if isinstance(opts, dict) else {}
    opts_dict["baseURL"] = norm_url
    key_clean = str(api_key or "").strip()
    opts_dict["apiKey"] = key_clean if key_clean else "not-needed"
    if headers is not None:
        opts_dict["headers"] = dict(headers)
    elif "headers" not in opts_dict:
        opts_dict["headers"] = {}
    prov_obj["options"] = opts_dict

    existing_models = prov_obj.get("models")
    models_dict: dict[str, Any] = {}
    if isinstance(existing_models, dict):
        models_dict = dict(existing_models)
    elif isinstance(existing_models, list):
        for item in existing_models:
            rec = _extract_model_record(item)
            if rec:
                models_dict[rec["id"]] = {"name": rec["name"]}

    for m in norm_models:
        mid = m["id"]
        m_obj: dict[str, Any] = {"name": m["name"]}
        ctx = int(m.get("context_limit") or _DEFAULT_CONTEXT_LIMIT)
        out_tok = int(m.get("max_output_tokens") or _DEFAULT_MAX_OUTPUT_TOKENS)
        m_obj["limit"] = {"context": ctx, "output": out_tok}
        models_dict[mid] = m_obj

    prov_obj["models"] = models_dict
    providers_map[pid] = prov_obj

    primary_key = f"{pid}/{norm_models[0]['id']}"
    if set_default or not str(data.get("model") or "").strip():
        data["model"] = primary_key

    formatted = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    parsed = parse_opencode_config(formatted)
    if parsed.error:  # pragma: no cover
        raise ValueError(f"Generated invalid model config: {parsed.error}")
    return formatted, primary_key


def import_models_json(
    raw_text: str,
    existing_raw_json: str = "",
    *,
    merge: bool = True,
) -> tuple[str, int]:
    """Import providers/models from OpenCode JSON OR simple URL/API-key JSON."""
    try:
        loaded = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON: {exc}") from exc

    cleaned_existing = strip_example_models_from_config(existing_raw_json) if merge else ""

    if isinstance(loaded, dict) and (
        isinstance(loaded.get("provider"), dict)
        or isinstance(loaded.get("providers"), dict)
    ):
        parsed_in = parse_opencode_config(loaded)
        if parsed_in.error:
            raise ValueError(parsed_in.error)
        if not merge or not cleaned_existing.strip():
            formatted = json.dumps(loaded, indent=2, ensure_ascii=False) + "\n"
            return formatted, len(parsed_in.models)
        cur = cleaned_existing
        by_pid: dict[str, list[ModelEndpoint]] = {}
        for ep in parsed_in.models:
            by_pid.setdefault(ep.provider_id, []).append(ep)
        for pid, eps in by_pid.items():
            raw_prov = (
                (loaded.get("provider") or loaded.get("providers") or {}).get(pid) or {}
            )
            raw_opts = raw_prov.get("options") if isinstance(raw_prov, dict) else {}
            raw_opts = raw_opts if isinstance(raw_opts, dict) else {}
            raw_key = _first_str(
                raw_opts.get("apiKey"),
                raw_opts.get("api_key"),
                raw_prov.get("apiKey") if isinstance(raw_prov, dict) else "",
                raw_prov.get("api_key") if isinstance(raw_prov, dict) else "",
            )
            cur, _ = upsert_provider_models_in_config(
                cur,
                provider_id=pid,
                provider_name=eps[0].provider_name,
                base_url=eps[0].base_url,
                api_key=raw_key,
                headers=eps[0].headers,
                models=[
                    {
                        "id": ep.model_id,
                        "name": ep.model_name,
                        "context_limit": ep.context_limit,
                        "max_output_tokens": ep.max_output_tokens,
                    }
                    for ep in eps
                ],
                set_default=False,
            )
        return cur, len(parsed_in.models)

    items = loaded if isinstance(loaded, list) else [loaded] if isinstance(loaded, dict) else []
    if not items:
        raise ValueError(
            "Expected a JSON object with 'provider', a '{baseURL, apiKey, model}' "
            "object, or a list of endpoints"
        )

    cur = cleaned_existing if merge else ""
    total_added = 0
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        url = _first_str(
            item.get("baseURL"),
            item.get("base_url"),
            item.get("url"),
            item.get("endpoint"),
        )
        if not url:
            continue
        key = _first_str(item.get("apiKey"), item.get("api_key"), item.get("key"))
        pname = _first_str(item.get("name"), item.get("provider"), item.get("id"))
        raw_models = item.get("models")
        models_list: list[dict[str, Any]] = []
        if isinstance(raw_models, list):
            for rm in raw_models:
                rec = _extract_model_record(rm)
                if rec:
                    models_list.append(rec)
        elif isinstance(raw_models, dict):
            for mk, mv in raw_models.items():
                if isinstance(mv, dict):
                    rec = _extract_model_record({"id": mk, **mv})
                else:
                    rec = {"id": str(mk), "name": str(mk)}
                if rec:
                    models_list.append(rec)
        else:
            single_m = _first_str(item.get("model"), item.get("model_id"))
            if single_m:
                rec = {
                    "id": single_m,
                    "name": _first_str(item.get("model_name"), single_m),
                }
                ctx = _as_int(item.get("context_limit") or item.get("context"), 0)
                out_tok = _as_int(item.get("max_output_tokens") or item.get("output"), 0)
                if ctx > 0:
                    rec["context_limit"] = ctx
                if out_tok > 0:
                    rec["max_output_tokens"] = out_tok
                models_list.append(rec)
        if not models_list:
            continue
        cur, _ = upsert_provider_models_in_config(
            cur,
            provider_id=_first_str(item.get("id"), pname),
            provider_name=pname,
            base_url=url,
            api_key=key,
            models=models_list,
            set_default=(not merge and idx == 0),
        )
        total_added += len(models_list)

    if total_added == 0:
        raise ValueError(
            "No valid endpoints found (need baseURL/url and model/models)"
        )
    return cur, total_added


_DEFAULT_EFFORT_CHOICES: tuple[str, ...] = (
    "auto",
    "none",
    "low",
    "medium",
    "high",
    "xhigh",
)
_EFFORT_SORT_RANK: dict[str, int] = {
    lvl: idx for idx, lvl in enumerate(VALID_AI_EFFORT_LEVELS)
}


@dataclass(frozen=True)
class ModelEndpoint:
    """A single provider/model endpoint resolved from an OpenCode config."""

    key: str
    provider_id: str
    provider_name: str
    model_id: str
    model_name: str
    base_url: str
    api_key: str = ""
    headers: dict[str, str] = field(default_factory=dict)
    context_limit: int = _DEFAULT_CONTEXT_LIMIT
    max_output_tokens: int = _DEFAULT_MAX_OUTPUT_TOKENS
    reasoning_effort: str = ""
    effort_variants: dict[str, dict[str, Any]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "base_url", str(self.base_url or "").rstrip("/"))
        object.__setattr__(self, "api_key", expand_env_tokens(str(self.api_key or "")))
        if not isinstance(self.headers, dict):
            object.__setattr__(self, "headers", {})
        if not isinstance(self.effort_variants, dict):
            object.__setattr__(self, "effort_variants", {})

    @property
    def display_label(self) -> str:
        return f"{self.provider_name} / {self.model_name}"

    def available_effort_levels(self) -> list[str]:
        if self.effort_variants:
            ordered = sorted(
                self.effort_variants.keys(),
                key=lambda k: (_EFFORT_SORT_RANK.get(k, 99), k),
            )
            return ["auto", *[k for k in ordered if k != "auto"]]
        return list(_DEFAULT_EFFORT_CHOICES)

    def resolve_effort_payload(self, effort: str = "") -> dict[str, Any]:
        eff = normalize_ai_effort(effort)
        if eff == "auto":
            default_eff = str(self.reasoning_effort or "").strip().lower()
            if default_eff and default_eff != "auto":
                return {"reasoning_effort": default_eff}
            return {}
        if eff in self.effort_variants:
            raw_var = self.effort_variants[eff]
            out: dict[str, Any] = {}
            for k, v in raw_var.items():
                if k in ("reasoningEffort", "reasoning_effort"):
                    out["reasoning_effort"] = str(v)
                else:
                    out[k] = v
            if "reasoning_effort" not in out and not out:
                out["reasoning_effort"] = eff
            return out
        return {"reasoning_effort": eff}


@dataclass
class ParsedOpenCodeConfig:
    """Result of parsing an OpenCode-style config; never raises."""

    default_model: str = ""
    models: list[ModelEndpoint] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)
    error: str = ""

    def resolve_model(self, preferred_key: str = "") -> ModelEndpoint | None:
        if preferred_key:
            for model in self.models:
                if model.key == preferred_key:
                    return model
            return None
        if self.default_model:
            for model in self.models:
                if model.key == self.default_model:
                    return model
        return self.models[0] if self.models else None


def _parse_model_entry(
    provider_id: str,
    provider_name: str,
    model_id: str,
    model_data: Any,
    base_url: str,
    api_key: str,
    headers: dict[str, str],
) -> ModelEndpoint | None:
    if not model_id:
        return None
    name = model_id
    context_limit = _DEFAULT_CONTEXT_LIMIT
    max_output = _DEFAULT_MAX_OUTPUT_TOKENS
    reasoning_effort = ""
    effort_variants: dict[str, dict[str, Any]] = {}
    if isinstance(model_data, dict):
        name = _first_str(model_data.get("name"), model_data.get("label"), model_id)
        limit = model_data.get("limit")
        if isinstance(limit, dict):
            context_limit = _as_int(
                limit.get("context", limit.get("input", limit.get("context_limit"))),
                _DEFAULT_CONTEXT_LIMIT,
            )
            max_output = _as_int(
                limit.get("output", limit.get("max_output", limit.get("max_tokens"))),
                _DEFAULT_MAX_OUTPUT_TOKENS,
            )
        context_limit = _as_int(
            model_data.get("context_limit", model_data.get("context")),
            context_limit,
        )
        max_output = _as_int(
            model_data.get("max_output_tokens", model_data.get("max_output")),
            max_output,
        )
        reasoning_effort = _first_str(
            model_data.get("reasoning_effort"),
            model_data.get("reasoningEffort"),
        ).strip().lower()
        raw_variants = model_data.get("variants")
        if isinstance(raw_variants, dict):
            for vkey, vval in raw_variants.items():
                vk = normalize_ai_effort(vkey)
                if not vk or vk == "auto":
                    continue
                if isinstance(vval, dict):
                    effort_variants[vk] = dict(vval)
                elif isinstance(vval, str) and vval.strip():
                    effort_variants[vk] = {"reasoning_effort": vval.strip()}
    return ModelEndpoint(
        key=f"{provider_id}/{model_id}",
        provider_id=provider_id,
        provider_name=provider_name or provider_id,
        model_id=model_id,
        model_name=name,
        base_url=base_url,
        api_key=api_key,
        headers=dict(headers),
        context_limit=context_limit,
        max_output_tokens=max_output,
        reasoning_effort=reasoning_effort,
        effort_variants=effort_variants,
    )


def parse_opencode_config(raw_json: str | dict[str, Any]) -> ParsedOpenCodeConfig:
    """Parse an OpenCode config from JSON text or an already-decoded dict; never crashes."""
    if isinstance(raw_json, str):
        try:
            raw: Any = json.loads(raw_json)
        except (json.JSONDecodeError, ValueError) as exc:
            return ParsedOpenCodeConfig(
                default_model="", models=[], raw={}, error=f"invalid JSON: {exc}"
            )
    else:
        raw = raw_json

    if not isinstance(raw, dict):
        return ParsedOpenCodeConfig(
            default_model="", models=[], raw={}, error="config must be a JSON object"
        )

    default_model = raw.get("model") if isinstance(raw.get("model"), str) else ""
    providers = raw.get("provider")
    if not isinstance(providers, dict):
        providers = raw.get("providers")
    if not isinstance(providers, dict) or not providers:
        return ParsedOpenCodeConfig(
            default_model=default_model,
            models=[],
            raw=dict(raw),
            error="missing providers: expected a non-empty 'provider' object",
        )

    models: list[ModelEndpoint] = []
    for provider_id, provider_data in providers.items():
        try:
            if not isinstance(provider_data, dict):
                continue
            options = provider_data.get("options")
            if not isinstance(options, dict):
                options = {}
            base_url = expand_env_tokens(
                _first_str(
                    options.get("baseURL"),
                    options.get("base_url"),
                    provider_data.get("baseURL"),
                    provider_data.get("base_url"),
                )
            ).rstrip("/")
            api_key = expand_env_tokens(
                _first_str(
                    options.get("apiKey"),
                    options.get("api_key"),
                    provider_data.get("apiKey"),
                    provider_data.get("api_key"),
                )
            )
            raw_headers = options.get("headers") or provider_data.get("headers") or {}
            headers: dict[str, str] = {}
            if isinstance(raw_headers, dict):
                for hk, hv in raw_headers.items():
                    if isinstance(hk, str) and hv is not None:
                        headers[hk] = str(hv)
            provider_name = _first_str(provider_data.get("name"), str(provider_id))
            raw_models = provider_data.get("models")
            if isinstance(raw_models, dict):
                for model_id, model_data in raw_models.items():
                    endpoint = _parse_model_entry(
                        str(provider_id), provider_name, str(model_id),
                        model_data, base_url, api_key, headers,
                    )
                    if endpoint is not None:
                        models.append(endpoint)
            elif isinstance(raw_models, list):
                for item in raw_models:
                    if isinstance(item, str):
                        endpoint = _parse_model_entry(
                            str(provider_id), provider_name, item,
                            None, base_url, api_key, headers,
                        )
                    elif isinstance(item, dict):
                        mid = _first_str(item.get("id"), item.get("model"), item.get("key"))
                        endpoint = _parse_model_entry(
                            str(provider_id), provider_name, mid,
                            item, base_url, api_key, headers,
                        )
                    else:
                        continue
                    if endpoint is not None:
                        models.append(endpoint)
        except Exception:  # noqa: BLE001
            continue

    if not models:
        return ParsedOpenCodeConfig(
            default_model=default_model,
            models=[],
            raw=dict(raw),
            error="no models found in providers",
        )
    return ParsedOpenCodeConfig(
        default_model=default_model, models=models, raw=dict(raw), error=""
    )


def default_opencode_config_paths() -> list[Path]:
    """Standard OpenCode config locations, de-duplicated, in search order."""
    home = Path.home()
    candidates: list[Path] = [
        home / ".config" / "opencode" / "opencode.json",
        home / ".opencode.json",
    ]
    xdg = os.environ.get("XDG_CONFIG_HOME")
    if xdg:
        candidates.append(Path(xdg) / "opencode" / "opencode.json")
    seen: set[Path] = set()
    result: list[Path] = []
    for path in candidates:
        if path not in seen:
            seen.add(path)
            result.append(path)
    return result


def resolve_mcp_command(command: str = "filterbench") -> list[str]:
    """Return an executable argv list for launching ``filterbench mcp``."""
    cmd = str(command or "filterbench").strip() or "filterbench"
    if Path(cmd).is_file():
        return [cmd, "mcp"]
    if getattr(sys, "frozen", False) and cmd.lower() in ("filterbench", "filterbench.exe"):
        appimage = str(os.environ.get("APPIMAGE") or "").strip()
        if appimage and Path(appimage).is_file():
            return [appimage, "mcp"]
        return [sys.executable, "mcp"]
    found = shutil.which(cmd)
    if found:
        return [found, "mcp"]
    names = (f"{cmd}.exe", cmd) if os.name == "nt" else (cmd,)
    for exe_dir in (Path(sys.executable).parent, Path(sys.executable).resolve().parent):
        for name in names:
            cand = exe_dir / name
            if cand.is_file() and os.access(cand, os.X_OK):
                return [str(cand), "mcp"]
    return [sys.executable, "-m", "filterbench.mcp_server"]


def build_opencode_mcp_snippet(
    command: str = "filterbench",
    *,
    full_opencode_json: bool = False,
    resolve_command: bool = False,
) -> str:
    """Return a formatted JSON snippet for OpenCode's ``mcp`` block."""
    argv = resolve_mcp_command(command) if resolve_command else [command, "mcp"]
    payload: dict[str, Any] = {}
    if full_opencode_json:
        payload["$schema"] = "https://opencode.ai/config.json"
    payload["mcp"] = {
        "filterbench": {
            "type": "local",
            "command": argv,
            "enabled": True,
        }
    }
    return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"


def build_claude_cursor_mcp_snippet(
    command: str = "filterbench",
    *,
    resolve_command: bool = False,
) -> str:
    """Return a formatted ``mcpServers`` snippet for Claude Desktop / Cursor."""
    argv = resolve_mcp_command(command) if resolve_command else [command, "mcp"]
    payload = {
        "mcpServers": {
            "filterbench": {"command": argv[0], "args": argv[1:]}
        }
    }
    return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"


@dataclass
class ChatThread:
    """A persistent, JSON-safe chat thread (OpenAI-compatible messages)."""

    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    title: str = "New Chat"
    model_key: str = ""
    pinned: bool = False
    artifacts_dir: str = ""
    last_prompt_tokens: int = 0
    last_total_tokens: int = 0
    compactions: int = 0
    created_at: str = field(default_factory=_now_iso)
    updated_at: str = field(default_factory=_now_iso)
    messages: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        out = {
            "id": self.id,
            "title": self.title,
            "model_key": self.model_key,
            "pinned": bool(self.pinned),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "messages": [dict(m) if isinstance(m, dict) else m for m in self.messages],
        }
        if self.artifacts_dir:
            out["artifacts_dir"] = self.artifacts_dir
        if self.last_prompt_tokens > 0:
            out["last_prompt_tokens"] = int(self.last_prompt_tokens)
        if self.last_total_tokens > 0:
            out["last_total_tokens"] = int(self.last_total_tokens)
        if self.compactions > 0:
            out["compactions"] = int(self.compactions)
        return out

    @classmethod
    def from_dict(cls, raw: Any) -> ChatThread:
        if not isinstance(raw, dict):
            return cls()
        messages = raw.get("messages")
        if not isinstance(messages, list):
            messages = []
        messages = [m for m in messages if isinstance(m, dict)]
        return cls(
            id=str(raw.get("id") or uuid.uuid4().hex[:12]),
            title=str(raw.get("title") or "New Chat"),
            model_key=str(raw.get("model_key") or ""),
            pinned=bool(raw.get("pinned", False)),
            artifacts_dir=str(raw.get("artifacts_dir") or "").strip(),
            last_prompt_tokens=max(0, _as_int(raw.get("last_prompt_tokens"), 0)),
            last_total_tokens=max(0, _as_int(raw.get("last_total_tokens"), 0)),
            compactions=max(0, _as_int(raw.get("compactions"), 0)),
            created_at=str(raw.get("created_at") or _now_iso()),
            updated_at=str(raw.get("updated_at") or _now_iso()),
            messages=messages,
        )


_RU_TO_EN_SLUG_STEMS: tuple[tuple[str, str], ...] = (
    ("эллиптич", "elliptic"),
    ("элиптич", "elliptic"),
    ("чебыш", "chebyshev"),
    ("баттерворт", "butterworth"),
    ("батерворт", "butterworth"),
    ("бессел", "bessel"),
    ("бесел", "bessel"),
    ("гаусс", "gaussian"),
    ("лежандр", "legendre"),
    ("полосовой", "bandpass"),
    ("полосов", "bandpass"),
    ("режектор", "bandstop"),
    ("загражда", "bandstop"),
    ("фнч", "lowpass"),
    ("фвч", "highpass"),
    ("пф", "bandpass"),
    ("рф", "bandstop"),
    ("низких", "lowpass"),
    ("высоких", "highpass"),
    ("активн", "active"),
    ("пассивн", "passive"),
    ("цифров", "digital"),
    ("аналогов", "analog"),
    ("фильтр", "filter"),
    ("схем", "circuit"),
    ("согласов", "match"),
    ("эквалайз", "equalizer"),
    ("проект", "project"),
    ("расчет", "design"),
    ("расчёт", "design"),
    ("ггц", "ghz"),
    ("мгц", "mhz"),
    ("кгц", "khz"),
    ("гц", "hz"),
)


def _slugify_folder_name(title: str, *, max_len: int = 32) -> str:
    """Return a clean, strictly English ASCII folder slug (``[a-z0-9-]``)."""
    import unicodedata

    raw = unicodedata.normalize("NFKD", str(title or "").strip().lower())
    tokens: list[str] = []
    seen: set[str] = set()
    for chunk in re.split(r"[^0-9a-zA-Z\u0400-\u04FF]+", raw):
        if not chunk:
            continue
        ascii_tok = "".join(ch for ch in chunk if ("a" <= ch <= "z") or ("0" <= ch <= "9"))
        if ascii_tok and len(ascii_tok) == len(chunk):
            if ascii_tok not in seen or ascii_tok.isdigit():
                tokens.append(ascii_tok)
                seen.add(ascii_tok)
            continue
        matched = False
        for prefix, en_word in _RU_TO_EN_SLUG_STEMS:
            if chunk.startswith(prefix):
                if en_word not in seen:
                    tokens.append(en_word)
                    seen.add(en_word)
                matched = True
                break
        if not matched and ascii_tok:
            if ascii_tok not in seen or ascii_tok.isdigit():
                tokens.append(ascii_tok)
                seen.add(ascii_tok)

    slug = "-".join(tokens).strip("-")[:max_len].strip("-")
    if not slug or slug in ("new-chat", "chat", "thread"):
        return "filter"
    return slug


def sanitize_english_folder_segment(segment: str, *, max_len: int = 40) -> str:
    """Convert any non-ASCII folder name segment into a safe English ASCII slug."""
    s = str(segment or "").strip()
    if s and s.isascii():
        return s
    m = re.match(r"^(.*?)(_[0-9a-fA-F]{6,12})$", s)
    if m:
        stem, suffix = m.group(1), m.group(2).lower()
        return f"{_slugify_folder_name(stem, max_len=max(8, max_len - len(suffix)))}{suffix}"
    return _slugify_folder_name(s, max_len=max_len)


def resolve_ai_workspace_root(configured_dir: str | Path | None = None) -> Path:
    """Return the active AI workspace root directory (expanding ``~``)."""
    raw = str(configured_dir or "").strip()
    if raw:
        return Path(raw).expanduser()
    return default_ai_workspace_dir()


def thread_artifacts_dir(
    thread: ChatThread,
    workspace_root: str | Path | None = None,
    *,
    create: bool = False,
) -> Path:
    """Resolve the persistent per-thread artifact folder inside ``workspace_root``."""
    existing = str(getattr(thread, "artifacts_dir", "") or "").strip()
    if existing:
        dest = Path(existing).expanduser()
    else:
        root = resolve_ai_workspace_root(workspace_root)
        slug = _slugify_folder_name(thread.title)
        short_id = str(thread.id or "00000000")[:8]
        dest = root / f"{slug}_{short_id}"
    if create:
        dest.mkdir(parents=True, exist_ok=True)
    return dest


def format_thread_markdown(
    thread: ChatThread, *, app_name: str = "FilterBench"
) -> str:
    """Render a :class:`ChatThread` as a clean, downloadable Markdown document."""
    title = str(thread.title or "Untitled Chat").strip() or "Untitled Chat"
    lines: list[str] = [f"# {title}", ""]
    meta: list[str] = [f"- **App:** {app_name}"]
    if thread.model_key:
        meta.append(f"- **Model:** `{thread.model_key}`")
    if thread.updated_at or thread.created_at:
        meta.append(f"- **Updated:** `{thread.updated_at or thread.created_at}`")
    if thread.artifacts_dir:
        meta.append(f"- **Folder:** `{thread.artifacts_dir}`")
    lines.extend(meta)
    lines.append("")

    for m in thread.messages:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or "")
        if role == "user":
            if m.get("_compacted"):
                lines.append("## Context Summary (Compacted)")
                lines.append("")
                lines.append(str(m.get("content") or "").strip())
                lines.append("")
                continue
            disp = str(m.get("_display_text") or m.get("content") or "").strip()
            if not disp:
                continue
            lines.append("## User")
            lines.append("")
            lines.append(disp)
            lines.append("")
        elif role == "assistant":
            txt = str(m.get("content") or "").strip()
            tool_calls = m.get("tool_calls")
            if isinstance(tool_calls, list) and tool_calls:
                names = [
                    str((tc.get("function") or {}).get("name") or "")
                    for tc in tool_calls
                    if isinstance(tc, dict)
                ]
                names = [n for n in names if n and n != "fb_ask_user"]
                if txt:
                    lines.append(f"> {txt}")
                    lines.append("")
                if names:
                    lines.append(f"*Tools:* {', '.join(f'`{n}`' for n in names)}")
                    lines.append("")
                continue
            if txt:
                lines.append("## Assistant")
                lines.append("")
                lines.append(txt)
                lines.append("")
        elif role == "tool":
            tname = str(m.get("name") or "")
            if not tname or tname == "fb_ask_user":
                continue
            try:
                res = json.loads(str(m.get("content") or "{}"))
            except Exception:
                res = {}
            if isinstance(res, dict) and res.get("ok") is True:
                out_p = res.get("path") or res.get("out_path")
                if isinstance(out_p, str) and out_p.strip():
                    lines.append(f"- `{tname}` → `{Path(out_p).name}`")
                    lines.append("")

    return "\n".join(lines).rstrip() + "\n"


class ThreadStore:
    """File-backed store of :class:`ChatThread` JSON files."""

    def __init__(self, root_dir: str | Path | None = None) -> None:
        if root_dir is None:
            self.root_dir = default_settings_path().parent / "ai_threads"
        else:
            self.root_dir = Path(root_dir)

    def _path_for(self, thread_id: str) -> Path | None:
        if not thread_id or "/" in thread_id or "\\" in thread_id or ".." in thread_id:
            return None
        return self.root_dir / f"{thread_id}.json"

    def list_threads(self) -> list[ChatThread]:
        if not self.root_dir.is_dir():
            return []
        threads: list[ChatThread] = []
        for path in sorted(self.root_dir.glob("*.json")):
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                continue
            threads.append(ChatThread.from_dict(raw))
        threads.sort(key=lambda t: t.updated_at, reverse=True)
        threads.sort(key=lambda t: not t.pinned)
        return threads

    def load_thread(self, thread_id: str) -> ChatThread | None:
        path = self._path_for(thread_id)
        if path is None or not path.is_file():
            return None
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return None
        return ChatThread.from_dict(raw)

    def save_thread(self, thread: ChatThread) -> Path:
        self.root_dir.mkdir(parents=True, exist_ok=True)
        dest = self.root_dir / f"{thread.id}.json"
        payload = json.dumps(thread.to_dict(), indent=2, ensure_ascii=False, allow_nan=False) + "\n"
        fd, tmp_name = tempfile.mkstemp(prefix=".fb_thread_", suffix=".tmp", dir=str(self.root_dir))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, dest)
        except Exception:
            with contextlib.suppress(OSError):
                os.unlink(tmp_name)
            raise
        return dest

    def create_thread(self, title: str = "New Chat", model_key: str = "") -> ChatThread:
        now = _now_iso()
        thread = ChatThread(
            id=uuid.uuid4().hex[:12],
            title=title or "New Chat",
            model_key=model_key,
            created_at=now,
            updated_at=now,
            messages=[],
        )
        self.save_thread(thread)
        return thread

    def rename_thread(self, thread_id: str, new_title: str) -> ChatThread | None:
        thread = self.load_thread(thread_id)
        if thread is None:
            return None
        cleaned = str(new_title or "").strip()
        if not cleaned:
            return thread
        thread.title = cleaned[:80]
        self.save_thread(thread)
        return thread

    def set_pinned(self, thread_id: str, pinned: bool) -> ChatThread | None:
        thread = self.load_thread(thread_id)
        if thread is None:
            return None
        thread.pinned = bool(pinned)
        self.save_thread(thread)
        return thread

    def set_artifacts_dir(
        self, thread_id: str, artifacts_dir: str | Path
    ) -> ChatThread | None:
        thread = self.load_thread(thread_id)
        if thread is None:
            return None
        thread.artifacts_dir = str(artifacts_dir or "").strip()
        self.save_thread(thread)
        return thread

    def delete_thread(self, thread_id: str) -> bool:
        path = self._path_for(thread_id)
        if path is None or not path.is_file():
            return False
        try:
            path.unlink()
        except OSError:
            return False
        return True
