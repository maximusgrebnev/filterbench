# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for FilterBench native macOS .app bundle (packaged into .dmg).

Usage (from repository root on macOS):
    pyinstaller --clean --noconfirm packaging/filterbench_macos.spec
"""
from __future__ import annotations

import importlib.util
import os
import re
from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

ROOT = Path(SPECPATH).resolve().parent
SRC = ROOT / "src"
ASSETS = SRC / "filterbench" / "ui" / "assets"
ICON_ICNS = ASSETS / "filterbench_icon.icns"

# Read version directly from pyproject.toml so Info.plist always matches package metadata
_pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
_m = re.search(r'^version\s*=\s*"([^"]+)"', _pyproject, re.M)
APP_VERSION = os.environ.get("FILTERBENCH_VERSION", _m.group(1) if _m else "0.2.0").strip()
APP_NAME = "FilterBench"
TARGET_ARCH = os.environ.get("FILTERBENCH_TARGET_ARCH", "").strip() or None

datas = [
    (str(ASSETS), "filterbench/ui/assets"),
    (str(ROOT / "LICENSE"), "."),
    (str(ROOT / "NOTICE"), "."),
]
batch_doc = ROOT / "docs" / "BATCH_AND_PRODUCTION.md"
if batch_doc.is_file():
    datas.append((str(batch_doc), "docs"))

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

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=APP_NAME,
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=TARGET_ARCH,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(ICON_ICNS) if ICON_ICNS.is_file() else None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name=APP_NAME,
)

app = BUNDLE(
    coll,
    name=f"{APP_NAME}.app",
    icon=str(ICON_ICNS) if ICON_ICNS.is_file() else None,
    bundle_identifier="org.filterbench.workbench",
    version=APP_VERSION,
    info_plist={
        "CFBundleName": APP_NAME,
        "CFBundleDisplayName": APP_NAME,
        "CFBundleShortVersionString": APP_VERSION,
        "CFBundleVersion": APP_VERSION,
        "NSHighResolutionCapable": True,
        "NSRequiresAquaSystemAppearance": False,
        "LSApplicationCategoryType": "public.app-category.developer-tools",
        "NSHumanReadableCopyright": "Copyright (c) 2026 Maxim Grebnev (Apache-2.0)",
        "CFBundleDocumentTypes": [
            {
                "CFBundleTypeName": "FilterBench Project",
                "CFBundleTypeRole": "Editor",
                "CFBundleTypeExtensions": ["fbench.json", "fbench", "json"],
                "LSHandlerRank": "Alternate",
            },
            {
                "CFBundleTypeName": "Legacy Filter Design File",
                "CFBundleTypeRole": "Viewer",
                "CFBundleTypeExtensions": ["ftr", "tfr"],
                "LSHandlerRank": "Alternate",
            },
        ],
    },
)
