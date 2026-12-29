"""Headless context-window token accounting & conversation auto-compaction.

Pure-stdlib module (zero PySide6 / matplotlib imports).
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .config import ModelEndpoint

__all__ = [
    "AUTO_COMPACT_THRESHOLD",
    "COMPACT_KEEP_USER_TURNS",
    "CompactionResult",
    "ContextUsage",
    "compact_thread_messages",
    "compute_context_usage",
    "estimate_messages_tokens",
    "estimate_text_tokens",
    "estimate_tools_tokens",
    "extract_usage_tokens",
    "format_context_limit",
    "format_token_count",
]

AUTO_COMPACT_THRESHOLD: float = 0.80
COMPACT_KEEP_USER_TURNS: int = 2

_COMPACTION_SYSTEM_PROMPT = """\
You are summarizing a FilterBench RF/Analog/Digital filter engineering session
so the assistant can continue seamlessly in a smaller context window.

Produce a concise, high-signal technical handoff in Markdown covering ONLY
verified facts from the conversation:
1. **Goal & Requirements:** domain (analog LC / active / IIR / FIR), filter
   type, approximation, cutoff/band edges, Rp/Rs, impedance R0/RL, Q/parasitics,
   E-series constraints, or yield/ringing/group-delay targets.
2. **Current Project & Files:** exact file paths (`.fbench.json`, `.s2p`,
   `.cir`, `.csv`), topology (`lc_pi`, `lc_t`, `lc_coupled_shunt_c`, `active`,
   etc.), key BOM values, and zero ordering.
3. **Verified Tool Results:** exact tool-returned numbers (passband IL, -3 dB
   edges, stopband attenuation, worst S11, overshoot/ringing, Monte-Carlo yield,
   Discrete Fit delta, equalizer RMS%, SPICE verification residual).
4. **Open Decisions & Next Steps:** what remains to be synthesized, tuned,
   matched, equalized, or exported.

Never invent solver numbers or file paths. Keep it compact (under ~450 words).
"""


@dataclass(frozen=True)
class ContextUsage:
    """Snapshot of conversation context usage against the active model limit."""

    used_tokens: int
    context_limit: int
    ratio: float
    percent: float
    is_exact: bool = False
    needs_compact: bool = False
    auto_threshold: float = AUTO_COMPACT_THRESHOLD
    chat_tokens: int = 0
    overhead_tokens: int = 0


@dataclass
class CompactionResult:
    """Result of compacting older conversation history."""

    compacted: bool
    messages: list[dict[str, Any]]
    before_tokens: int
    after_tokens: int
    summarized_count: int
    kept_count: int
    summary_text: str = ""
    used_llm: bool = False
    note: str = ""


_KIB = 1024
_MIB = 1024 * 1024


def format_context_limit(limit: int) -> str:
    """Format a model context window using 1024-based binary units.

    Examples: ``8192 -> '8K'``, ``32768 -> '32K'``, ``65536 -> '64K'``,
    ``131072 -> '128K'``, ``262144 -> '256K'``, ``524288 -> '512K'``,
    ``1048576 -> '1M'``, ``2097152 -> '2M'``.
    """
    n = int(limit or 0)
    if n <= 0:
        return ""
    if n >= _MIB and n % _MIB == 0 and n % 1_000_000 != 0:
        return f"{n // _MIB}M"
    if n >= _KIB and n % _KIB == 0 and n % 1000 != 0:
        kib = n // _KIB
        if kib >= 1024 and kib % 1024 == 0:
            return f"{kib // 1024}M"
        return f"{kib}K"
    for m in (1, 2, 4, 8, 16):
        target = m * _MIB
        if abs(n - target) <= target * 0.006:
            return f"{m}M"
    for k in (4, 8, 16, 32, 64, 128, 256, 512, 768):
        target = k * _KIB
        if abs(n - target) <= target * 0.006:
            return f"{k}K"
    if n >= 1_000_000 and n % 1_000_000 == 0:
        return f"{n // 1_000_000}M"
    if n >= 1000 and n % 1000 == 0:
        return f"{n // 1000}K"
    if n >= _MIB:
        val = n / _MIB
        return f"{int(round(val))}M" if abs(val - round(val)) < 0.05 else f"{val:.1f}M"
    if n >= _KIB:
        return f"{int(round(n / _KIB))}K"
    return str(n)


def format_token_count(n: int) -> str:
    """Format a token count compactly (e.g. ``840``, ``12.4k``, ``256k``, ``1.0M``)."""
    val = max(0, int(n))
    if val >= 1_000_000:
        m = val / 1_000_000.0
        return f"{m:.1f}M" if m < 10.0 else f"{round(m)}M"
    if val >= 10_000:
        k = val / 1_000.0
        return f"{k:.1f}k" if k < 100.0 else f"{round(k)}k"
    if val >= 1_000:
        return f"{val / 1_000.0:.1f}k"
    return str(val)


def estimate_text_tokens(text: Any) -> int:
    if text is None:
        return 0
    s = text if isinstance(text, str) else json.dumps(text, ensure_ascii=False, default=str)
    if not s:
        return 0
    return max(1, int(math.ceil(len(s) / 3.7)))


def estimate_messages_tokens(messages: list[dict[str, Any]] | None) -> int:
    if not messages:
        return 0
    total = 3
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        total += 6
        content = msg.get("content")
        if content:
            total += estimate_text_tokens(content)
        tool_calls = msg.get("tool_calls")
        if tool_calls:
            total += estimate_text_tokens(tool_calls) + 8
        if msg.get("name"):
            total += estimate_text_tokens(msg.get("name"))
    return total


def estimate_tools_tokens(tool_schemas: list[dict[str, Any]] | None) -> int:
    if not tool_schemas:
        return 0
    return estimate_text_tokens(tool_schemas)


def extract_usage_tokens(response: dict[str, Any] | None) -> dict[str, int]:
    if not isinstance(response, dict):
        return {}
    usage = response.get("usage")
    if not isinstance(usage, dict):
        return {}
    out: dict[str, int] = {}
    for dst, keys in (
        ("prompt_tokens", ("prompt_tokens", "input_tokens")),
        ("completion_tokens", ("completion_tokens", "output_tokens")),
        ("total_tokens", ("total_tokens",)),
    ):
        for k in keys:
            raw = usage.get(k)
            if isinstance(raw, (int, float)) and not isinstance(raw, bool) and raw >= 0:
                out[dst] = int(raw)
                break
    if "total_tokens" not in out and "prompt_tokens" in out:
        out["total_tokens"] = out["prompt_tokens"] + out.get("completion_tokens", 0)
    return out


def compute_context_usage(
    messages: list[dict[str, Any]] | None,
    *,
    context_limit: int = 32768,
    system_prompt: str = "",
    tool_schemas: list[dict[str, Any]] | None = None,
    reported_prompt_tokens: int = 0,
    exact_from_server: bool = False,
    threshold: float = AUTO_COMPACT_THRESHOLD,
) -> ContextUsage:
    lim = max(1024, int(context_limit or 32768))
    chat_est = estimate_messages_tokens(messages)
    overhead_est = (
        (estimate_text_tokens(system_prompt) + 6 if system_prompt else 0)
        + estimate_tools_tokens(tool_schemas)
    )
    est = chat_est + overhead_est
    rep = max(0, int(reported_prompt_tokens or 0))
    if rep > 0 and exact_from_server:
        used = rep
        exact = True
    elif rep > 0 and (not messages or rep >= int(est * 0.45)):
        used = max(rep, est) if est > rep * 1.8 else rep
        exact = used == rep
    else:
        used = est
        exact = False
    ratio = float(used) / float(lim)
    pct = min(999.0, ratio * 100.0)
    thr = max(0.30, min(0.98, float(threshold)))
    return ContextUsage(
        used_tokens=used,
        context_limit=lim,
        ratio=ratio,
        percent=pct,
        is_exact=exact,
        needs_compact=ratio >= thr,
        auto_threshold=thr,
        chat_tokens=chat_est,
        overhead_tokens=overhead_est,
    )


def _split_for_compaction(
    messages: list[dict[str, Any]],
    keep_recent_turns: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not messages:
        return [], []
    user_indices = [
        i
        for i, m in enumerate(messages)
        if isinstance(m, dict) and m.get("role") == "user" and not m.get("_compacted")
    ]
    keep = max(0, int(keep_recent_turns))
    if keep == 0:
        return list(messages), []
    if len(user_indices) <= keep:
        if len(messages) >= 8 and len(user_indices) == 1:
            split_idx = max(1, len(messages) - 4)
            while split_idx < len(messages) and messages[split_idx].get("role") == "tool":
                split_idx += 1
            if 0 < split_idx < len(messages):
                return list(messages[:split_idx]), list(messages[split_idx:])
        return [], list(messages)
    split_at = user_indices[-keep]
    if split_at <= 0:
        return [], list(messages)
    return list(messages[:split_at]), list(messages[split_at:])


def _render_messages_for_summary(messages: list[dict[str, Any]], *, max_chars: int = 24000) -> str:
    lines: list[str] = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or "unknown").upper()
        if role == "TOOL":
            tname = str(m.get("name") or "tool")
            raw = str(m.get("content") or "").strip()
            snippet = raw[:480] + ("…" if len(raw) > 480 else "")
            lines.append(f"[TOOL {tname}] {snippet}")
            continue
        txt = str(m.get("_display_text") or m.get("content") or "").strip()
        if txt:
            cap = 1200 if role == "USER" else 1600
            snippet = txt[:cap] + ("…" if len(txt) > cap else "")
            lines.append(f"[{role}] {snippet}")
        tcalls = m.get("tool_calls")
        if isinstance(tcalls, list) and tcalls:
            names = []
            for tc in tcalls:
                if isinstance(tc, dict):
                    fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                    nm = str(fn.get("name") or tc.get("name") or "")
                    if nm:
                        names.append(nm)
            if names:
                lines.append(f"[ASSISTANT_TOOL_CALLS] {', '.join(names)}")
    joined = "\n".join(lines)
    if len(joined) > max_chars:
        half = max_chars // 2 - 40
        joined = joined[:half] + "\n...[middle omitted]...\n" + joined[-half:]
    return joined


def _deterministic_compact_summary(
    head: list[dict[str, Any]],
    *,
    focus: str = "",
) -> str:
    user_reqs: list[str] = []
    tool_facts: list[str] = []
    assistant_notes: list[str] = []
    prior_summaries: list[str] = []

    for m in head:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or "")
        if m.get("_compacted"):
            prev = str(m.get("_summary_body") or m.get("content") or "").strip()
            if prev:
                prior_summaries.append(prev[:700])
            continue
        if role == "user":
            txt = " ".join(str(m.get("_display_text") or m.get("content") or "").split())
            if txt:
                user_reqs.append(txt[:220])
        elif role == "assistant":
            txt = " ".join(str(m.get("content") or "").split())
            if txt and not m.get("tool_calls"):
                assistant_notes.append(txt[:260])
        elif role == "tool":
            tname = str(m.get("name") or "tool")
            raw = str(m.get("content") or "")
            try:
                data = json.loads(raw)
            except Exception:  # noqa: BLE001
                data = None
            if isinstance(data, dict):
                ok = data.get("ok") is True
                bits: list[str] = []
                keys = (
                    "path",
                    "out_path",
                    "domain",
                    "approx",
                    "ftype",
                    "order",
                    "cutoff_hz",
                    "edge_loss_db",
                    "worst_pb_s11_db",
                    "yield_pct",
                    "rms_pct",
                )
                for key in keys:
                    if data.get(key) is not None:
                        bits.append(f"{key}={data[key]}")
                if not ok and data.get("error"):
                    bits.append(f"error={str(data['error'])[:120]}")
                if bits:
                    tool_facts.append(f"- `{tname}` ({'ok' if ok else 'err'}): " + ", ".join(bits))

    sections: list[str] = []
    if focus.strip():
        sections.append(f"**Compaction focus:** {focus.strip()}")
    if prior_summaries:
        sections.append("### Prior Summary\n" + prior_summaries[-1])
    if user_reqs:
        sections.append("### User Requests\n" + "\n".join(f"- {u}" for u in user_reqs[-6:]))
    if tool_facts:
        sections.append("### Verified Tool Outputs\n" + "\n".join(tool_facts[-12:]))
    if assistant_notes:
        sections.append("### Key Findings\n" + "\n".join(f"- {a}" for a in assistant_notes[-4:]))
    return "\n\n".join(sections) or "Previous conversation turns compacted."


def compact_thread_messages(
    messages: list[dict[str, Any]],
    *,
    endpoint: ModelEndpoint | None = None,
    request_fn: Callable[..., dict[str, Any]] | None = None,
    keep_recent_turns: int = COMPACT_KEEP_USER_TURNS,
    focus: str = "",
    lang: str = "en",
    auto: bool = False,
) -> CompactionResult:
    """Compact older conversation messages into one structured engineering summary."""
    src = [dict(m) for m in (messages or []) if isinstance(m, dict)]
    before_toks = estimate_messages_tokens(src)
    if len(src) == 1 and src[0].get("_compacted"):
        return CompactionResult(
            compacted=False,
            messages=src,
            before_tokens=before_toks,
            after_tokens=before_toks,
            summarized_count=0,
            kept_count=1,
            note="Already compacted to a single summary.",
        )
    if len(src) < 2:
        return CompactionResult(
            compacted=False,
            messages=src,
            before_tokens=before_toks,
            after_tokens=before_toks,
            summarized_count=0,
            kept_count=len(src),
            note="Not enough messages to compact.",
        )

    head, tail = _split_for_compaction(src, keep_recent_turns)
    if not head:
        head, tail = _split_for_compaction(src, 1)
    if not head and not auto:
        head, tail = list(src), []
    if not head:
        return CompactionResult(
            compacted=False,
            messages=src,
            before_tokens=before_toks,
            after_tokens=before_toks,
            summarized_count=0,
            kept_count=len(src),
            note="Conversation is already compact.",
        )

    summary_text = ""
    used_llm = False
    if endpoint is not None and request_fn is not None:
        transcript = _render_messages_for_summary(head)
        f_clean = focus.strip()
        focus_line = f"\nPrioritize keeping details about: {f_clean}\n" if f_clean else ""
        lang_line = (
            "\nWrite the summary in Russian while keeping technical units/paths verbatim.\n"
            if str(lang or "en").strip().lower().startswith("ru")
            else ""
        )
        req_msgs = [
            {"role": "system", "content": _COMPACTION_SYSTEM_PROMPT + lang_line},
            {
                "role": "user",
                "content": (
                    f"Summarize the following earlier conversation turns concisely:{focus_line}\n"
                    f"--- TRANSCRIPT ---\n{transcript}\n--- END ---"
                ),
            },
        ]
        try:
            resp = request_fn(
                endpoint,
                req_msgs,
                tools=None,
                temperature=0.1,
                timeout_s=60.0,
            )
            if isinstance(resp, dict):
                choices = resp.get("choices")
                msg_obj = (
                    choices[0].get("message")
                    if isinstance(choices, list) and choices and isinstance(choices[0], dict)
                    else resp.get("message")
                )
                if isinstance(msg_obj, dict) and isinstance(msg_obj.get("content"), str):
                    cand = msg_obj["content"].strip()
                    if cand:
                        summary_text = cand
                        used_llm = True
        except Exception:  # noqa: BLE001
            summary_text = ""

    if not summary_text:
        summary_text = _deterministic_compact_summary(head, focus=focus)

    summary_msg: dict[str, Any] = {
        "role": "user",
        "content": (
            "[Compacted conversation summary — earlier turns condensed to save context]\n\n"
            + summary_text
        ),
        "_compacted": True,
        "_auto_compacted": bool(auto),
        "_compacted_count": len(head),
        "_summary_body": summary_text,
        "_used_llm": used_llm,
    }
    compacted_msgs = [summary_msg, *tail]
    after_toks = estimate_messages_tokens(compacted_msgs)
    summary_msg["_tokens_before"] = before_toks
    summary_msg["_tokens_after"] = after_toks

    return CompactionResult(
        compacted=True,
        messages=compacted_msgs,
        before_tokens=before_toks,
        after_tokens=after_toks,
        summarized_count=len(head),
        kept_count=len(tail),
        summary_text=summary_text,
        used_llm=used_llm,
        note="auto-compacted" if auto else "compacted",
    )
