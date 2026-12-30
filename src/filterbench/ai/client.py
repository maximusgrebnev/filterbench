"""Headless OpenAI-compatible copilot client for FilterBench.

Pure-stdlib (``urllib.request`` only): no PySide6 / matplotlib and no
third-party HTTP dependencies.
"""

from __future__ import annotations

import contextlib
import json
import re
import time as _time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import ModelEndpoint
from .context import (
    AUTO_COMPACT_THRESHOLD,
    compact_thread_messages,
    compute_context_usage,
    extract_usage_tokens,
)
from .guides import FILTER_METHODOLOGY_INSTRUCTIONS
from .permissions import (
    classify_endpoint_scope,
    classify_tool_permissions,
    evaluate_permission,
)
from .web_tools import (
    INTERACTIVE_EXTRA_TOOL_NAMES,
    INTERACTIVE_EXTRA_TOOL_SCHEMAS,
    dispatch_interactive_tool,
)

__all__ = [
    "FILTER_COPILOT_SYSTEM_PROMPT",
    "INTERACTIVE_ASK_USER_SCHEMA",
    "CopilotClientError",
    "CopilotTurnResult",
    "MUTATING_TOOLS",
    "build_system_prompt",
    "chat_completion_request",
    "normalize_ask_user_payload",
    "parse_inline_question_options",
    "run_copilot_turn",
]

FILTER_COPILOT_SYSTEM_PROMPT = (
    """You are the FilterBench AI Copilot, an expert RF, analog, and digital
filter engineering assistant. You help users design, analyze, tune, optimize,
match, equalize, and export filters through FilterBench's verified headless
tools -- never by guessing component values or inventing solver metrics.

Closed-loop workflow:
1. Understand the user's specs (domain, filter type, approximation, cutoff/band
   edges, passband ripple Rp, stopband attenuation Rs, R0/R_L, Q_L/Q_C, E-series,
   ringing or group-delay targets).
2. Inspect the active project with `fb_inspect_project` before making changes, or
   browse starting points with `fb_list_presets` / `fb_load_preset`.
3. Synthesize with `fb_design_analog` or `fb_design_digital`, then verify across
   frequency with `fb_analyze_sweep` and time/ringing with `fb_time_and_ringing`.
4. Optimize real-world passive LC ladders with `fb_sequence_zeros`,
   `fb_discrete_fit`, and `fb_monte_carlo`; design matching networks with
   `fb_impedance_match` and all-pass equalizers with `fb_delay_equalizer`.
5. Export verified Touchstone `.s2p`, SPICE `.cir`, or `.csv` via
   `fb_export_artifact`.

Honesty rules: report component values, S21/S11, VSWR, overshoot, ringing,
yield, and verification residuals exactly as returned by the tools. If a tool
returns `ok: false`, report the error verbatim and self-correct -- never
fabricate numbers.

`active_project_path` is the currently open filter in the workbench. When set,
treat it as the default `project_path` for inspecting, modifying, and analyzing
unless the user names a different file. For exploratory side-by-side comparisons,
write candidate designs to separate files (e.g. `cand_cheb.fbench.json`) in the
artifacts folder so `active_project_path` is only overwritten when applying the
selected design.

"""
    + FILTER_METHODOLOGY_INSTRUCTIONS
)

MUTATING_TOOLS = frozenset(
    {
        "fb_design_analog",
        "fb_design_digital",
        "fb_load_preset",
        "fb_discrete_fit",
        "fb_sequence_zeros",
        "fb_open_project",
    }
)

_PATH_ARG_KEYS = (
    "out_path",
    "project_path",
    "apply_out_path",
    "path",
    "output_path",
    "dest_path",
    "target_path",
)
_PATH_RESULT_KEYS = (
    "out_path",
    "project_path",
    "path",
    "output_path",
    "dest_path",
    "target_path",
    "saved_path",
    "applied_path",
)

INTERACTIVE_ASK_USER_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "fb_ask_user",
        "description": (
            "Present interactive clickable multiple-choice options inside the "
            "chat dialog whenever clarifying filter requirements (domain, "
            "topology, frequency/band, impedance, Q/E-series, or goals) instead "
            "of writing a plain numbered list of questions."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "Short heading for the selection card."},
                "intro": {"type": "string", "description": "Optional brief context sentence."},
                "default_summary": {
                    "type": "string",
                    "description": "Optional quick default spec summary for a 1-click 'Use defaults' button.",
                },
                "questions": {
                    "type": "array",
                    "description": "1 to 6 concise clarifying questions with clickable options.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "string"},
                            "question": {"type": "string"},
                            "options": {"type": "array", "items": {"type": "string"}},
                            "multi_select": {"type": "boolean"},
                            "allow_custom": {"type": "boolean"},
                            "recommended": {"type": "string"},
                        },
                        "required": ["question", "options"],
                    },
                },
            },
            "required": ["questions"],
        },
    },
}


def normalize_ask_user_payload(raw_args: dict[str, Any]) -> dict[str, Any] | None:
    """Validate and normalize a ``fb_ask_user`` argument payload."""
    if not isinstance(raw_args, dict):
        return None
    raw_qs = raw_args.get("questions")
    if (not isinstance(raw_qs, list) or not raw_qs) and (
        raw_args.get("question") or raw_args.get("label")
    ):
        raw_qs = [raw_args]
    if not isinstance(raw_qs, list) or not raw_qs:
        return None
    norm_qs: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_qs[:6]):
        if not isinstance(item, dict):
            continue
        q_text = str(item.get("question") or item.get("label") or "").strip()
        if not q_text:
            continue
        raw_opts = item.get("options")
        opts: list[str] = []
        if isinstance(raw_opts, list):
            for opt in raw_opts[:8]:
                s = str(opt or "").strip()
                if s and s not in opts:
                    opts.append(s)
        rec = str(item.get("recommended") or "").strip()
        if rec and rec not in opts:
            opts.insert(0, rec)
        allow_custom = bool(item.get("allow_custom", True))
        if not opts and not allow_custom:
            continue
        norm_qs.append(
            {
                "id": str(item.get("id") or f"q{idx + 1}").strip() or f"q{idx + 1}",
                "question": q_text,
                "options": opts,
                "multi_select": bool(item.get("multi_select", False)),
                "allow_custom": allow_custom,
                "recommended": rec or (opts[0] if opts else ""),
            }
        )
    if not norm_qs:
        return None
    return {
        "title": str(raw_args.get("title") or "").strip(),
        "intro": str(raw_args.get("intro") or "").strip(),
        "default_summary": str(raw_args.get("default_summary") or "").strip(),
        "questions": norm_qs,
    }


def _split_inline_choices(body: str) -> list[str]:
    clean = body.strip().lstrip("* ").rstrip("?.!* ").strip()
    clean = re.sub(r"\*\*([^*]+)\*\*", r"\1", clean)
    clean = re.sub(r"`([^`]+)`", r"\1", clean)
    clean = clean.replace("**", "").strip()
    low = clean.lower()

    m_is = re.match(r"^(?:is it|should it be|use)\s+(.+?),\s+or\s+(.+)$", clean, flags=re.I)
    if m_is:
        a = m_is.group(1).strip(" ?.")
        b = m_is.group(2).strip(" ?.")
        b = re.sub(r"^(?:a|an)\s+", "", b, flags=re.I)
        if b:
            b = b[0].upper() + b[1:]
        opts = [x for x in (a, b) if 1 <= len(x) <= 48]
        if len(opts) == 2:
            return opts

    if not re.search(r"\b(?:or|или|vs\.?)\b", low):
        return []

    slots: list[str] = []

    def _stash(m: re.Match[str]) -> str:
        slots.append(m.group(0))
        return f"\x00P{len(slots) - 1}\x00"

    masked = re.sub(r"\([^)]*\)", _stash, clean)
    parts = re.split(r",\s*(?:or|или)\s+|\s+(?:or|или|vs\.?)\s+|,\s+", masked, flags=re.I)
    opts = []
    for raw_p in parts:
        p = raw_p.strip(" ?.;:")
        for idx, val in enumerate(slots):
            p = p.replace(f"\x00P{idx}\x00", val)
        p = re.sub(r"^(?:a|an)\s+", "", p, flags=re.I).strip()
        if not p or len(p) > 48:
            continue
        p = p[0].upper() + p[1:] if p[0].islower() else p
        if p not in opts:
            opts.append(p)
    return opts[:6] if 2 <= len(opts) <= 6 else []


def parse_inline_question_options(text: str) -> dict[str, Any] | None:
    if not text or "?" not in text:
        return None
    lines = text.replace("\r\n", "\n").split("\n")
    questions: list[dict[str, Any]] = []
    option_count = 0
    for line in lines:
        m = re.match(
            r"^\s*(\d+)[.)]\s+(?:\*\*)?([^:*?\n]{2,42}?)(?:\*\*)?:(?:\*\*)?\s*(.+)$",
            line,
        )
        if not m:
            continue
        label = m.group(2).strip("* ")
        body = m.group(3).strip("* ")
        if "?" not in body:
            continue
        opts = _split_inline_choices(body)
        if opts:
            option_count += 1
        questions.append(
            {
                "id": f"q{m.group(1)}",
                "question": label,
                "hint": body.rstrip("?").strip() if not opts else "",
                "options": opts,
                "multi_select": False,
                "allow_custom": True,
                "recommended": "",
            }
        )
    if len(questions) < 2 or option_count < 1:
        return None
    default_summary = ""
    m_def = re.search(
        r"(?:default to|по умолчанию)[:\s]+(?:\*\*)?([^\n—–]+)",
        text,
        flags=re.I,
    )
    if m_def:
        default_summary = re.sub(r"\*\*|`", "", m_def.group(1)).strip(" .—–-")
    return {
        "title": "",
        "intro": "",
        "default_summary": default_summary,
        "questions": questions[:6],
        "inferred": True,
    }


class CopilotClientError(RuntimeError):
    """Raised when a chat-completion request fails in a readable way."""


def build_system_prompt(
    active_project_path: str | None = None,
    active_summary: str = "",
    lang: str = "en",
    *,
    artifacts_dir: str | None = None,
    interactive_ask: bool = False,
    interactive_tools: bool = False,
) -> str:
    parts = [FILTER_COPILOT_SYSTEM_PROMPT.rstrip()]
    if active_project_path:
        parts.append(
            f"\nActive project: `active_project_path` is "
            f"`{active_project_path}` -- the currently open filter in the "
            "workbench. Use it as the default `project_path` unless the user "
            "names a different file."
        )
    if active_summary:
        parts.append(f"\nActive filter summary: {active_summary}")
    if artifacts_dir:
        parts.append(
            f"\nThread artifacts folder: `{artifacts_dir}`. "
            "Save ALL newly created filter projects (`.fbench.json`) and exports "
            "(`.s2p`/`.cir`/`.csv`) inside this folder unless the user explicitly "
            "gives a different path. Never save outputs to `/tmp`."
        )
    if interactive_ask:
        parts.append(
            "\nInteractive user choices: When you need the user to clarify "
            "missing specs (domain, filter type, approximation, cutoff/band, "
            "R0, Q, E-series, or goals) or pick between options, call "
            "`fb_ask_user` with concise clickable options instead of a plain "
            "numbered list of questions."
        )
    if interactive_tools:
        parts.append(
            "\nPermission-gated web & file tools: You also have `fb_web_search`, "
            "`fb_web_fetch`, `fb_list_folder`, `fb_read_text_file`, "
            "`fb_write_text_file` (saves downloadable `.md`, `.txt`, `.csv`, or "
            "`.json` reports, summaries, comparison tables, or dialog notes into "
            "the thread folder — the UI automatically displays a Save As / Open "
            "card for every file you write), and `fb_open_project` (loads local "
            "`.fbench.json` or `.ftr` files into the workbench). Calling them "
            "triggers FilterBench's inline permission prompt when required by user policy."
        )
    if str(lang or "en").strip().lower() == "ru":
        parts.append("\nRespond in Russian unless the user writes in English.")
    return "\n".join(parts)


def chat_completion_request(
    endpoint: ModelEndpoint,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    temperature: float = 0.2,
    timeout_s: float = 120.0,
    reasoning_effort: str = "",
) -> dict[str, Any]:
    """POST an OpenAI-compatible chat completion via ``urllib.request``."""
    base_url = str(endpoint.base_url or "").rstrip("/")
    url = base_url if base_url.endswith("/chat/completions") else f"{base_url}/chat/completions"

    payload: dict[str, Any] = {
        "model": endpoint.model_id,
        "messages": messages,
        "temperature": temperature,
    }
    if tools:
        payload["tools"] = tools
    effort_extra = endpoint.resolve_effort_payload(reasoning_effort)
    if effort_extra:
        payload.update(effort_extra)

    headers: dict[str, str] = {
        "Content-Type": "application/json",
        "Accept": "application/json",
    }
    for key, value in (endpoint.headers or {}).items():
        if isinstance(key, str) and value is not None:
            headers[key] = str(value)
    api_key = str(endpoint.api_key or "").strip()
    if api_key and api_key.lower() not in ("not-needed", "none"):
        headers["Authorization"] = f"Bearer {api_key}"

    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            body = response.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        try:
            detail = exc.read().decode("utf-8", errors="replace").strip()
        except Exception:  # noqa: BLE001
            detail = ""
        message = f"HTTP {exc.code} from {url}"
        if detail:
            message += f": {detail}"
        raise CopilotClientError(message) from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise CopilotClientError(f"request to {url} failed: {exc}") from exc

    try:
        parsed = json.loads(body)
    except (json.JSONDecodeError, ValueError) as exc:
        raise CopilotClientError(f"invalid JSON response from {url}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise CopilotClientError(f"unexpected response from {url}: not a JSON object")
    return parsed


@dataclass
class CopilotTurnResult:
    """Outcome of one bounded copilot turn."""

    new_messages: list[dict[str, Any]] = field(default_factory=list)
    final_text: str = ""
    tool_events: list[dict[str, Any]] = field(default_factory=list)
    mutated_paths: list[str] = field(default_factory=list)
    pending_questions: dict[str, Any] | None = None
    max_steps_reached: bool = False
    steps_used: int = 0
    duration_s: float = 0.0
    cancelled: bool = False
    error: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    context_limit: int = 0
    compacted_history: list[dict[str, Any]] | None = None
    compaction_summary: dict[str, Any] | None = None


def _emit(on_event: Callable[[dict[str, Any]], None] | None, event: dict[str, Any]) -> None:
    if on_event is not None:
        with contextlib.suppress(Exception):
            on_event(event)


def _is_cancelled(cancel_check: Callable[[], bool] | None) -> bool:
    if cancel_check is None:
        return False
    try:
        return bool(cancel_check())
    except Exception:  # noqa: BLE001
        return False


def _extract_message(response: dict[str, Any]) -> dict[str, Any]:
    choices = response.get("choices") if isinstance(response, dict) else None
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        message = choices[0].get("message")
        if isinstance(message, dict):
            return message
    message = response.get("message") if isinstance(response, dict) else None
    if isinstance(message, dict):
        return message
    return {}


def _collect_mutated_paths(
    name: str, arguments: dict[str, Any], result: dict[str, Any], seen: list[str]
) -> None:
    if name not in MUTATING_TOOLS or not isinstance(result, dict):
        return
    if result.get("ok") is not True:
        return
    for source in (arguments, result):
        if not isinstance(source, dict):
            continue
        for key in _PATH_ARG_KEYS if source is arguments else _PATH_RESULT_KEYS:
            value = source.get(key)
            if isinstance(value, str) and value and value not in seen:
                seen.append(value)


def _resolve_artifact_tool_paths(
    name: str, arguments: dict[str, Any], artifacts_dir: str | None
) -> dict[str, Any]:
    if not isinstance(arguments, dict):
        return arguments
    resolved = dict(arguments)
    if name == "fb_write_text_file" and "out_path" not in resolved and isinstance(resolved.get("path"), str):
        resolved["out_path"] = resolved.pop("path")
    if not artifacts_dir:
        return resolved
    out_keys = ("out_path", "apply_out_path", "output_path", "dest_path", "target_path")
    base = Path(artifacts_dir).expanduser()
    for key in out_keys:
        val = resolved.get(key)
        if isinstance(val, str) and val.strip():
            p = Path(val.strip()).expanduser()
            if not p.is_absolute():
                dest = base / p
                with contextlib.suppress(OSError):
                    dest.parent.mkdir(parents=True, exist_ok=True)
                resolved[key] = str(dest)
    if name in ("fb_design_analog", "fb_design_digital", "fb_load_preset"):
        val = resolved.get("project_path")
        if isinstance(val, str) and val.strip():
            p = Path(val.strip()).expanduser()
            if not p.is_absolute():
                dest = base / p
                with contextlib.suppress(OSError):
                    dest.parent.mkdir(parents=True, exist_ok=True)
                resolved["project_path"] = str(dest)
    else:
        for in_key in ("project_path", "s2p_path"):
            val = resolved.get(in_key)
            if isinstance(val, str) and val.strip():
                p = Path(val.strip()).expanduser()
                if not p.is_absolute() and not p.exists():
                    cand = base / p
                    if cand.exists():
                        resolved[in_key] = str(cand)
    return resolved


def run_copilot_turn(
    endpoint: ModelEndpoint,
    history_messages: list[dict[str, Any]],
    user_text: str,
    *,
    tool_schemas: list[dict[str, Any]],
    tool_executor: Callable[[str, dict[str, Any]], dict[str, Any]],
    active_project_path: str | None = None,
    active_summary: str = "",
    artifacts_dir: str | None = None,
    interactive_ask: bool = False,
    interactive_tools: bool = False,
    permission_policy: dict[str, str] | None = None,
    session_grants: set[tuple[str, str]] | None = None,
    permission_checker: Callable[[dict[str, Any]], str] | None = None,
    lang: str = "en",
    max_steps: int = 32,
    reasoning_effort: str = "",
    auto_compact: bool = True,
    compact_threshold: float = AUTO_COMPACT_THRESHOLD,
    cancel_check: Callable[[], bool] | None = None,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    request_fn: Callable[..., dict[str, Any]] | None = None,
) -> CopilotTurnResult:
    """Run a bounded OpenAI function-calling ReAct loop for one user turn."""
    if request_fn is None:
        request_fn = chat_completion_request

    eff_grants: set[tuple[str, str]] = (
        session_grants if session_grants is not None else set()
    )

    def _enforce_permission(req: dict[str, Any]) -> str | None:
        if permission_policy is None and permission_checker is None:
            return None
        scope = str(req.get("scope") or "")
        target = str(req.get("target") or "")
        action = str(req.get("action") or "")
        decision = evaluate_permission(
            permission_policy,
            scope,
            target,
            action=action,
            session_grants=eff_grants,
        )
        if decision == "allow":
            return None
        if decision == "deny":
            return f"Permission denied by policy ({scope}): {target}"
        if permission_checker is None:
            return f"Permission required ({scope}): {target}"
        verdict = str(permission_checker(dict(req)) or "deny").strip().lower()
        if verdict in ("allow", "allow_once"):
            eff_grants.add((scope, target))
            return None
        if verdict == "allow_always":
            eff_grants.add((scope, "*"))
            if isinstance(permission_policy, dict):
                permission_policy[scope] = "auto"
            return None
        if verdict == "cancel":
            result.cancelled = True
            return "cancelled"
        return f"Permission denied by user ({scope}): {target}"

    eff_tool_schemas = list(tool_schemas or [])
    existing_names = {
        t["function"].get("name")
        for t in eff_tool_schemas
        if isinstance(t, dict) and isinstance(t.get("function"), dict)
    }
    if interactive_ask and "fb_ask_user" not in existing_names:
        eff_tool_schemas.append(INTERACTIVE_ASK_USER_SCHEMA)
        existing_names.add("fb_ask_user")
    if interactive_tools:
        for extra_schema in INTERACTIVE_EXTRA_TOOL_SCHEMAS:
            ename = extra_schema["function"]["name"]
            if ename not in existing_names:
                eff_tool_schemas.append(extra_schema)
                existing_names.add(ename)

    _t0 = _time.monotonic()
    _openai_keys = ("role", "content", "tool_calls", "tool_call_id", "name")
    clean_history = [
        {k: v for k, v in m.items() if k in _openai_keys}
        for m in history_messages
        if isinstance(m, dict)
    ]

    result = CopilotTurnResult(context_limit=int(endpoint.context_limit or 32768))
    system_text = build_system_prompt(
        active_project_path=active_project_path,
        active_summary=active_summary,
        lang=lang,
        artifacts_dir=artifacts_dir,
        interactive_ask=interactive_ask,
        interactive_tools=interactive_tools,
    )
    user_message: dict[str, Any] = {"role": "user", "content": user_text}

    def _finish() -> CopilotTurnResult:
        result.duration_s = max(0.0, _time.monotonic() - _t0)
        return result

    net_scope = classify_endpoint_scope(endpoint.base_url)
    net_denial = _enforce_permission(
        {
            "scope": net_scope,
            "action": "network",
            "target": endpoint.base_url or endpoint.display_label,
            "tool": "model_api",
            "detail": f"Model API request to {endpoint.display_label}",
        }
    )
    if net_denial is not None:
        if not result.cancelled:
            result.error = net_denial
        return _finish()

    raw_history = [dict(m) for m in history_messages if isinstance(m, dict)]
    if auto_compact and raw_history:
        pre_usage = compute_context_usage(
            [*raw_history, user_message],
            context_limit=int(endpoint.context_limit or 32768),
            system_prompt=system_text,
            tool_schemas=eff_tool_schemas,
            threshold=compact_threshold,
        )
        if pre_usage.needs_compact:
            _emit(on_event, {"type": "status", "text": "compacting context"})
            comp = compact_thread_messages(
                raw_history,
                endpoint=endpoint,
                request_fn=request_fn,
                lang=lang,
                auto=True,
            )
            if comp.compacted:
                raw_history = comp.messages
                clean_history = [
                    {k: v for k, v in m.items() if k in _openai_keys}
                    for m in raw_history
                ]
                result.compacted_history = list(raw_history)
                result.compaction_summary = {
                    "before_tokens": comp.before_tokens,
                    "after_tokens": comp.after_tokens,
                    "summarized_count": comp.summarized_count,
                    "kept_count": comp.kept_count,
                    "used_llm": comp.used_llm,
                    "auto": True,
                }
                _emit(on_event, {"type": "compacted", **result.compaction_summary})

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_text},
        *clean_history,
        user_message,
    ]
    result.new_messages.append(user_message)

    def _emit_live_usage(reported_prompt: int = 0) -> None:
        u = compute_context_usage(
            messages[1:],
            context_limit=int(endpoint.context_limit or 32768),
            system_prompt=system_text,
            tool_schemas=eff_tool_schemas,
            reported_prompt_tokens=reported_prompt,
            exact_from_server=reported_prompt > 0,
            threshold=compact_threshold,
        )
        result.prompt_tokens = u.used_tokens
        result.context_limit = u.context_limit
        _emit(
            on_event,
            {
                "type": "usage",
                "used_tokens": u.used_tokens,
                "context_limit": u.context_limit,
                "percent": u.percent,
                "exact": u.is_exact,
            },
        )

    for _step in range(max(0, max_steps)):
        if _is_cancelled(cancel_check):
            result.cancelled = True
            _emit(on_event, {"type": "status", "text": "cancelled"})
            return _finish()
        result.steps_used += 1
        _emit(on_event, {"type": "status", "text": "requesting model response"})
        try:
            eff_arg = str(reasoning_effort or "").strip().lower()
            if eff_arg and eff_arg != "auto":
                try:
                    response = request_fn(
                        endpoint,
                        messages,
                        tools=eff_tool_schemas or None,
                        temperature=0.2,
                        timeout_s=120.0,
                        reasoning_effort=eff_arg,
                    )
                except TypeError as exc:
                    if "reasoning_effort" not in str(exc):
                        raise
                    response = request_fn(
                        endpoint,
                        messages,
                        tools=eff_tool_schemas or None,
                        temperature=0.2,
                        timeout_s=120.0,
                    )
            else:
                response = request_fn(
                    endpoint,
                    messages,
                    tools=eff_tool_schemas or None,
                    temperature=0.2,
                    timeout_s=120.0,
                )
        except Exception as exc:  # noqa: BLE001
            result.error = str(exc) or exc.__class__.__name__
            return _finish()
        if not isinstance(response, dict):
            result.error = "invalid response from model: not a JSON object"
            return _finish()

        usage_map = extract_usage_tokens(response)
        if usage_map:
            result.completion_tokens += int(usage_map.get("completion_tokens", 0))
            if usage_map.get("total_tokens"):
                result.total_tokens = int(usage_map["total_tokens"])
        _emit_live_usage(int(usage_map.get("prompt_tokens", 0)))

        assistant = _extract_message(response)
        content = assistant.get("content")
        text = content if isinstance(content, str) else ""
        tool_calls = assistant.get("tool_calls")
        if not isinstance(tool_calls, list):
            tool_calls = []

        assistant_message: dict[str, Any] = {"role": "assistant"}
        if text:
            assistant_message["content"] = text
        if tool_calls:
            assistant_message["tool_calls"] = tool_calls
        messages.append(assistant_message)
        result.new_messages.append(assistant_message)
        if text:
            result.final_text = text
            _emit(
                on_event,
                {
                    "type": "assistant",
                    "text": text,
                    "has_tool_calls": bool(tool_calls),
                },
            )

        if not tool_calls:
            if interactive_ask and result.pending_questions is None and text:
                inferred = parse_inline_question_options(text)
                if inferred is not None:
                    result.pending_questions = inferred
            return _finish()

        ask_payload_to_pause: dict[str, Any] | None = None
        for call in tool_calls:
            if _is_cancelled(cancel_check):
                result.cancelled = True
                _emit(on_event, {"type": "status", "text": "cancelled"})
                return _finish()
            if not isinstance(call, dict):
                continue
            function = call.get("function") if isinstance(call.get("function"), dict) else {}
            name = str(function.get("name") or call.get("name") or "")
            call_id = str(call.get("id") or "")
            raw_arguments = function.get("arguments", call.get("arguments", ""))
            arguments: dict[str, Any] = {}
            parse_error: str | None = None
            if isinstance(raw_arguments, dict):
                arguments = raw_arguments
            elif isinstance(raw_arguments, str) and raw_arguments.strip():
                try:
                    parsed_args = json.loads(raw_arguments)
                except (json.JSONDecodeError, ValueError) as exc:
                    parse_error = f"invalid JSON arguments: {exc}"
                else:
                    if isinstance(parsed_args, dict):
                        arguments = parsed_args
                    else:
                        parse_error = "invalid JSON arguments: expected a JSON object"
            eff_args = arguments
            if name == "fb_ask_user" and interactive_ask and parse_error is None:
                norm_q = normalize_ask_user_payload(arguments)
                if norm_q is not None:
                    ask_payload_to_pause = norm_q
                    tool_result = {
                        "ok": True,
                        "status": "awaiting_user_selection",
                        "n_questions": len(norm_q["questions"]),
                    }
                    _emit(on_event, {"type": "ask_user", "payload": norm_q})
                    tool_message = {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "name": name,
                        "content": json.dumps(tool_result, ensure_ascii=False),
                    }
                    messages.append(tool_message)
                    result.new_messages.append(tool_message)
                    continue
                tool_result = {
                    "ok": False,
                    "error": "fb_ask_user requires a non-empty 'questions' array",
                }
            else:
                _emit(
                    on_event,
                    {
                        "type": "tool_call",
                        "name": name,
                        "arguments": arguments,
                        "call_id": call_id,
                    },
                )
                if parse_error is not None:
                    tool_result = {"ok": False, "error": parse_error}
                else:
                    if _is_cancelled(cancel_check):
                        result.cancelled = True
                        _emit(on_event, {"type": "status", "text": "cancelled"})
                        return _finish()
                    try:
                        eff_args = _resolve_artifact_tool_paths(
                            name, arguments, artifacts_dir
                        )
                        if (
                            name == "fb_open_project"
                            and not str(eff_args.get("target_path") or "").strip()
                            and active_project_path
                        ):
                            eff_args["target_path"] = active_project_path
                        elif (
                            name
                            in (
                                "fb_inspect_project",
                                "fb_design_analog",
                                "fb_design_digital",
                                "fb_load_preset",
                                "fb_analyze_sweep",
                                "fb_time_and_ringing",
                                "fb_monte_carlo",
                                "fb_discrete_fit",
                                "fb_sequence_zeros",
                                "fb_delay_equalizer",
                                "fb_export_artifact",
                            )
                            and not str(eff_args.get("project_path") or "").strip()
                            and active_project_path
                        ):
                            eff_args["project_path"] = active_project_path
                        perm_denial: str | None = None
                        for p_req in classify_tool_permissions(
                            name,
                            eff_args,
                            artifacts_dir=artifacts_dir,
                            active_project_path=active_project_path,
                        ):
                            perm_denial = _enforce_permission(p_req)
                            if perm_denial is not None:
                                break
                        if result.cancelled:
                            _emit(on_event, {"type": "status", "text": "cancelled"})
                            return _finish()
                        if perm_denial is not None:
                            executed = {
                                "ok": False,
                                "error": perm_denial,
                                "error_type": "PermissionError",
                            }
                        elif interactive_tools and name in INTERACTIVE_EXTRA_TOOL_NAMES:
                            executed = dispatch_interactive_tool(name, eff_args)
                        else:
                            executed = tool_executor(name, eff_args)
                    except Exception as exc:  # noqa: BLE001
                        tool_result = {"ok": False, "error": str(exc) or exc.__class__.__name__}
                    else:
                        tool_result = executed if isinstance(executed, dict) else {
                            "ok": False,
                            "error": "tool returned a non-dict result",
                        }
            ok = tool_result.get("ok") is True
            result.tool_events.append(
                {
                    "name": name,
                    "arguments": eff_args,
                    "result": tool_result,
                    "ok": ok,
                }
            )
            _emit(
                on_event,
                {
                    "type": "tool_result",
                    "name": name,
                    "result": tool_result,
                    "ok": ok,
                    "call_id": call_id,
                },
            )
            _collect_mutated_paths(name, eff_args, tool_result, result.mutated_paths)
            tool_message = {
                "role": "tool",
                "tool_call_id": call_id,
                "name": name,
                "content": json.dumps(tool_result, ensure_ascii=False, default=str),
            }
            messages.append(tool_message)
            result.new_messages.append(tool_message)

        if ask_payload_to_pause is not None:
            result.pending_questions = ask_payload_to_pause
            return _finish()

    result.max_steps_reached = True
    return _finish()
