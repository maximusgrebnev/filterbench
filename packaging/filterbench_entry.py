"""PyInstaller standalone portable entry point for FilterBench.

Default launch (double-click ``FilterBench.exe`` or pass a ``.fbench.json``
project path): opens the PySide6 desktop workbench with portable settings,
presets, and Matplotlib cache stored alongside the executable in
``FilterBench_Data/``.

CLI dispatch: when invoked with a FilterBench CLI subcommand (``design``,
``batch``, ``info``, ``--version``, ``--help``) or ``--cli``, forwards cleanly
to :func:`filterbench.cli.main`.
"""
from __future__ import annotations

import multiprocessing
import os
import sys

_CLI_SUBCOMMANDS = frozenset({
    "design", "fir", "iir", "match", "s2p", "allpass", "gui", "mcp",
    "-h", "--help", "--version",
})


def main(argv: list[str] | None = None) -> int:
    multiprocessing.freeze_support()
    from filterbench.runtime import configure_portable_environment

    configure_portable_environment()
    args = list(sys.argv[1:] if argv is None else argv)

    if args and (args[0] == "--cli" or args[0] in _CLI_SUBCOMMANDS):
        os.environ.setdefault("MPLBACKEND", "Agg")
        cli_args = args[1:] if args[0] == "--cli" else args
        from filterbench.cli import main as cli_main

        return int(cli_main(cli_args) or 0)

    from filterbench.ui.main_window import run

    return int(run([sys.argv[0], *args]) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
