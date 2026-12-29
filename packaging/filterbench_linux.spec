# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for FilterBench Linux (portable folder / AppImage / single ELF).

Usage (from repository root on Linux):
    pyinstaller --clean --noconfirm packaging/filterbench_linux.spec

Environment variables:
    FILTERBENCH_BUNDLE_MODE   "onedir" (default, for .tar.gz & AppImage) or "onefile"
    FILTERBENCH_EXE_NAME      Override output executable name (default "FilterBench")
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

ROOT = Path(SPECPATH).resolve().parent
SRC = ROOT / "src"
ASSETS = SRC / "filterbench" / "ui" / "assets"
LINUX_ASSETS = ROOT / "packaging" / "linux"

BUNDLE_MODE = os.environ.get("FILTERBENCH_BUNDLE_MODE", "onedir").strip().lower()
EXE_NAME = os.environ.get("FILTERBENCH_EXE_NAME", "FilterBench").strip() or "FilterBench"

datas = [
    (str(ASSETS), "filterbench/ui/assets"),
    (str(ROOT / "LICENSE"), "."),
    (str(ROOT / "NOTICE"), "."),
]
batch_doc = ROOT / "docs" / "BATCH_AND_PRODUCTION.md"
if batch_doc.is_file():
    datas.append((str(batch_doc), "docs"))
if LINUX_ASSETS.is_dir():
    datas.append((str(LINUX_ASSETS), "linux"))

# Ensure matplotlib fonts (including DejaVu Sans/Mono for Cyrillic PDF) & style data are present
datas += collect_data_files("matplotlib", includes=["mpl-data/**/*"])

hiddenimports = [
    "filterbench",
    "filterbench.cli",
    "filterbench.ftr_import",
    "filterbench.runtime",
    "filterbench.ui.i18n",
    "filterbench.ui.main_window",
    "filterbench.ui.plot_canvas",
    "filterbench.ui.schematic_widget",
    "filterbench.ui.tools_dialogs",
    "filterbench.ui.settings_dialog",
    "filterbench.ui.docs_dialog",
    "filterbench.ui.component_dialog",
    "matplotlib.backends.backend_qtagg",
    "matplotlib.backends.backend_pdf",
    "matplotlib.backends.backend_svg",
    "matplotlib.backends.backend_agg",
    "PySide6.QtSvg",
    "PySide6.QtSvgWidgets",
    "scipy.special._ufuncs_cxx",
    "scipy.linalg.cython_blas",
    "scipy.linalg.cython_lapack",
]
hiddenimports += collect_submodules("filterbench")

if importlib.util.find_spec("mcp") is not None:
    hiddenimports += [
        "anyio._backends._asyncio",
        "uvicorn.logging",
        "uvicorn.loops.auto",
        "uvicorn.protocols.http.auto",
        "uvicorn.lifespan.on",
    ]
    hiddenimports += collect_submodules(
        "mcp", filter=lambda name: not name.startswith("mcp.cli")
    )
    for _mcp_pkg in ("mcp_types", "anyio._backends", "starlette", "sse_starlette"):
        if importlib.util.find_spec(_mcp_pkg) is not None:
            hiddenimports += collect_submodules(_mcp_pkg)
    if importlib.util.find_spec("jsonschema_specifications") is not None:
        datas += collect_data_files("jsonschema_specifications")

excludes = [
    "tkinter",
    "_tkinter",
    "IPython",
    "jupyter",
    "notebook",
    "pytest",
    "_pytest",
    "PySide6.QtWebEngine",
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebChannel",
    "PySide6.QtQml",
    "PySide6.QtQuick",
    "PySide6.QtQuickWidgets",
    "PySide6.QtQuick3D",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DRender",
    "PySide6.Qt3DInput",
    "PySide6.Qt3DLogic",
    "PySide6.Qt3DExtras",
    "PySide6.QtMultimedia",
    "PySide6.QtMultimediaWidgets",
    "PySide6.QtBluetooth",
    "PySide6.QtNfc",
    "PySide6.QtPositioning",
    "PySide6.QtLocation",
    "PySide6.QtSensors",
    "PySide6.QtSerialPort",
    "PySide6.QtSql",
    "PySide6.QtTest",
    "PySide6.QtCharts",
    "PySide6.QtDataVisualization",
    "PySide6.QtGraphs",
    "PySide6.QtPdf",
    "PySide6.QtPdfWidgets",
    "PySide6.QtDesigner",
    "PySide6.QtHelp",
    "PySide6.QtOpenGLWidgets",
]

a = Analysis(
    [str(ROOT / "packaging" / "filterbench_entry.py")],
    pathex=[str(SRC)],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={
        "matplotlib": {"backends": ["QtAgg", "Agg", "pdf", "svg"]},
    },
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

if BUNDLE_MODE == "onefile":
    exe = EXE(
        pyz,
        a.scripts,
        a.binaries,
        a.datas,
        [],
        name=EXE_NAME,
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        upx_exclude=[],
        runtime_tmpdir=None,
        console=False,
        disable_windowed_traceback=False,
    )
else:
    exe = EXE(
        pyz,
        a.scripts,
        [],
        exclude_binaries=True,
        name=EXE_NAME,
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        console=False,
        disable_windowed_traceback=False,
    )
    coll = COLLECT(
        exe,
        a.binaries,
        a.datas,
        strip=False,
        upx=False,
        upx_exclude=[],
        name=EXE_NAME,
    )
