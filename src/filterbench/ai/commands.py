"""Slash-command registry, parser, and workflow prompt expansion for FilterBench AI Copilot.

Pure-stdlib headless module (zero PySide6 / matplotlib imports).
"""

from __future__ import annotations

from dataclasses import dataclass

from .guides import (
    audit_filter,
    design_filter,
    design_match,
    equalize_delay,
    optimize_discrete,
    run_montecarlo,
)

__all__ = [
    "SLASH_COMMANDS",
    "SlashCommandSpec",
    "expand_workflow_command",
    "filter_slash_commands",
    "parse_slash_command",
]


@dataclass(frozen=True)
class SlashCommandSpec:
    """Metadata for one Copilot slash command."""

    name: str
    category: str  # "session" | "workflow"
    desc_en: str
    desc_ru: str
    arg_hint_en: str = ""
    arg_hint_ru: str = ""
    sends_to_llm: bool = False

    @property
    def slash_name(self) -> str:
        return f"/{self.name}"

    def description(self, ru: bool = False) -> str:
        return self.desc_ru if ru else self.desc_en

    def arg_hint(self, ru: bool = False) -> str:
        return self.arg_hint_ru if ru else self.arg_hint_en


SLASH_COMMANDS: tuple[SlashCommandSpec, ...] = (
    # ---- Session & workspace commands ----
    SlashCommandSpec(
        name="new",
        category="session",
        desc_en="Start a new chat session",
        desc_ru="Начать новый диалог",
    ),
    SlashCommandSpec(
        name="undo",
        category="session",
        desc_en="Undo the last message exchange",
        desc_ru="Отменить последнее сообщение",
    ),
    SlashCommandSpec(
        name="compact",
        category="session",
        desc_en="Summarize the session to reduce context size",
        desc_ru="Сжать историю диалога для экономии контекста",
        arg_hint_en="[focus note]",
        arg_hint_ru="[на чём сфокусироваться]",
    ),
    SlashCommandSpec(
        name="fork",
        category="session",
        desc_en="Create a new session forked from this conversation",
        desc_ru="Ответвить новый диалог от текущего",
    ),
    SlashCommandSpec(
        name="export",
        category="session",
        desc_en="Export the full session transcript as Markdown (.md) or JSON",
        desc_ru="Экспортировать диалог в Markdown (.md) или JSON",
        arg_hint_en="[dialog.md | path.json]",
        arg_hint_ru="[dialog.md | путь.json]",
    ),
    SlashCommandSpec(
        name="cd",
        category="session",
        desc_en="Move the session artifacts folder to another directory",
        desc_ru="Изменить рабочую папку артефактов диалога",
        arg_hint_en="[folder path]",
        arg_hint_ru="[путь к папке]",
    ),
    SlashCommandSpec(
        name="open",
        category="session",
        desc_en="Attach or open a local filter project (.fbench.json / .ftr) or .s2p file",
        desc_ru="Открыть или прикрепить проект (.fbench.json / .ftr) или файл .s2p",
        arg_hint_en="[file path]",
        arg_hint_ru="[путь к файлу]",
    ),
    SlashCommandSpec(
        name="model",
        category="session",
        desc_en="Select a different AI model",
        desc_ru="Выбрать другую ИИ-модель",
        arg_hint_en="[model name]",
        arg_hint_ru="[имя модели]",
    ),
    SlashCommandSpec(
        name="settings",
        category="session",
        desc_en="Open AI Copilot, permissions & MCP settings",
        desc_ru="Открыть настройки ИИ, разрешений и MCP",
    ),
    SlashCommandSpec(
        name="clear",
        category="session",
        desc_en="Clear messages in the current session",
        desc_ru="Очистить сообщения текущего диалога",
    ),
    # ---- FilterBench Engineering Workflow commands ----
    SlashCommandSpec(
        name="design",
        category="workflow",
        desc_en="Synthesize & verify a passive LC, active, IIR, or FIR filter",
        desc_ru="Синтезировать и проверить пассивный LC, активный, IIR или FIR фильтр",
        arg_hint_en="[specs, e.g. 50 MHz elliptic LP N=7]",
        arg_hint_ru="[ТЗ, напр. ФНЧ Эллиптич. 50 MHz N=7]",
        sends_to_llm=True,
    ),
    SlashCommandSpec(
        name="optimize",
        category="workflow",
        desc_en="Sequence zeros & run Discrete E-Series Fit on active LC ladder",
        desc_ru="Порядок нулей и Discrete Fit под стандартный ряд E12/E24",
        arg_hint_en="[E12 / E24]",
        arg_hint_ru="[E12 / E24]",
        sends_to_llm=True,
    ),
    SlashCommandSpec(
        name="match",
        category="workflow",
        desc_en="Design a lumped L / Pi / T impedance matching network",
        desc_ru="Рассчитать L / П / Т-звено согласования импедансов",
        arg_hint_en="[Rs -> Rl @ f0]",
        arg_hint_ru="[Rs -> Rl на f0]",
        sends_to_llm=True,
    ),
    SlashCommandSpec(
        name="equalize",
        category="workflow",
        desc_en="Flatten passband group delay with an all-pass equalizer",
        desc_ru="Выровнять ГВЗ в полосе пропускания фазовым корректором",
        arg_hint_en="[sections / band]",
        arg_hint_ru="[звенья / полоса]",
        sends_to_llm=True,
    ),
    SlashCommandSpec(
        name="montecarlo",
        category="workflow",
        desc_en="Run ±tol% Monte-Carlo yield & element sensitivity analysis",
        desc_ru="Монте-Карло анализ допусков (±%) и чувствительности элементов",
        arg_hint_en="[tol% / trials]",
        arg_hint_ru="[допуск % / прогоны]",
        sends_to_llm=True,
    ),
    SlashCommandSpec(
        name="audit",
        category="workflow",
        desc_en="Full audit: S21/S11 sweep, ringing, BOM, and yield check",
        desc_ru="Полный аудит: АЧХ/S11, звон, спецификация и допуски",
        arg_hint_en="[notes]",
        arg_hint_ru="[заметки]",
        sends_to_llm=True,
    ),
)

_COMMAND_MAP: dict[str, SlashCommandSpec] = {c.name: c for c in SLASH_COMMANDS}

_COMMAND_ALIASES: dict[str, str] = {
    "fit": "optimize",
    "eseries": "optimize",
    "mc": "montecarlo",
    "yield": "montecarlo",
    "delay": "equalize",
    "gd": "equalize",
    "connect": "settings",
    "mcp": "settings",
    "reset": "clear",
}


def filter_slash_commands(prefix: str = "") -> list[SlashCommandSpec]:
    """Return slash commands matching ``prefix`` (with or without leading ``/``)."""
    q = str(prefix or "").strip().lower().lstrip("/")
    if not q:
        return list(SLASH_COMMANDS)
    starts = [c for c in SLASH_COMMANDS if c.name.startswith(q)]
    contains = [
        c
        for c in SLASH_COMMANDS
        if c not in starts
        and (q in c.name or q in c.desc_en.lower() or q in c.desc_ru.lower())
    ]
    return starts + contains


def parse_slash_command(text: str) -> tuple[SlashCommandSpec | None, str, str]:
    """Parse ``/command [args]`` from raw input text."""
    stripped = str(text or "").strip()
    if not stripped.startswith("/"):
        return None, "", ""
    first_line, *_rest = stripped.splitlines()
    parts = first_line[1:].strip().split(None, 1)
    if not parts:
        return None, "", ""
    raw_name = parts[0].strip().lower()
    args = parts[1].strip() if len(parts) > 1 else ""
    if _rest:
        extra = "\n".join(_rest).strip()
        args = f"{args}\n{extra}".strip() if args else extra
    canonical = _COMMAND_ALIASES.get(raw_name, raw_name)
    return _COMMAND_MAP.get(canonical), raw_name, args


def expand_workflow_command(
    spec: SlashCommandSpec,
    args: str,
    *,
    active_project_path: str | None = None,
    active_freq_hz: float | None = None,
    raw_name: str = "",
) -> str:
    """Expand a filter workflow slash command into a structured engineering prompt."""
    proj = active_project_path or "<active_project>"
    freq = float(active_freq_hz) if active_freq_hz and active_freq_hz > 0 else 10e6
    extra = f"\n\nUser notes / target specs: {args.strip()}" if args.strip() else ""

    if spec.name == "design":
        return design_filter(proj, cutoff_hz=freq) + extra
    if spec.name == "optimize":
        return optimize_discrete(proj) + extra
    if spec.name == "match":
        return design_match(f0_hz=freq) + extra
    if spec.name == "equalize":
        return equalize_delay(proj) + extra
    if spec.name == "montecarlo":
        return run_montecarlo(proj) + extra
    if spec.name == "audit":
        return audit_filter(proj) + extra
    return f"/{spec.name} {args}".strip()
