"""Tests for frozen/portable Windows packaging runtime, icon asset, and CLI/GUI dispatch."""
from __future__ import annotations

import struct
import sys
from pathlib import Path

from filterbench import presets, runtime, settings
from filterbench.ui.branding import LOGO_ICNS_PATH, LOGO_ICO_PATH
from filterbench.ui.theme import _asset_url


def test_windows_ico_asset_is_valid_multiresolution():
    """Generated filterbench_icon.ico has a valid ICO header with 7 standard Windows sizes."""
    assert LOGO_ICO_PATH.is_file()
    raw = LOGO_ICO_PATH.read_bytes()
    reserved, ico_type, count = struct.unpack_from("<HHH", raw, 0)
    assert reserved == 0
    assert ico_type == 1  # ICON
    assert count == 7
    dims: list[int] = []
    for i in range(count):
        w, h, _cc, _r, _planes, bpp, size, offset = struct.unpack_from("<BBBBHHII", raw, 6 + 16 * i)
        assert w == h
        assert bpp == 32
        assert size > 100
        assert raw[offset:offset + 8] == b"\x89PNG\r\n\x1a\n"
        dims.append(256 if w == 0 else w)
    assert dims == [16, 24, 32, 48, 64, 128, 256]

    # Verify the Windows .exe .ico asset itself uses the monochrome icon (R ≈ G ≈ B)
    # and fills >= 92% of the canvas so pinned Windows taskbar icons match native apps.
    from PySide6.QtGui import QImage
    off_256 = struct.unpack_from("<BBBBHHII", raw, 6 + 16 * 6)
    img = QImage.fromData(raw[off_256[7]: off_256[7] + off_256[6]], "PNG")
    assert not img.isNull() and img.width() == 256 and img.height() == 256
    xs_vis: list[int] = []
    ys_vis: list[int] = []
    for y in range(256):
        for x in range(256):
            c = img.pixelColor(x, y)
            if c.alpha() >= 128:
                xs_vis.append(x)
                ys_vis.append(y)
            if (x % 4 == 0) and (y % 4 == 0) and c.alpha() >= 64:
                assert max(c.red(), c.green(), c.blue()) - min(c.red(), c.green(), c.blue()) <= 10
    fill_x = (max(xs_vis) - min(xs_vis) + 1) / 256.0
    fill_y = (max(ys_vis) - min(ys_vis) + 1) / 256.0
    assert fill_x >= 0.92 and fill_y >= 0.92

    # 24x24 taskbar size also fills >= 90% (no macOS ~10% Dock padding shrinking it)
    off_24 = struct.unpack_from("<BBBBHHII", raw, 6 + 16 * 1)
    img24 = QImage.fromData(raw[off_24[7]: off_24[7] + off_24[6]], "PNG")
    assert not img24.isNull() and img24.width() == 24 and img24.height() == 24
    xs24 = [x for y in range(24) for x in range(24) if img24.pixelColor(x, y).alpha() >= 128]
    assert (max(xs24) - min(xs24) + 1) / 24.0 >= 0.90


def test_create_app_icon_uses_full_bleed_ico_on_windows_and_padded_png_on_macos():
    """Windows runtime taskbar icon matches full-bleed .ico while macOS keeps HIG Dock padding."""
    from PySide6.QtWidgets import QApplication
    from filterbench.ui.branding import create_app_icon

    app = QApplication.instance() or QApplication([])
    assert app is not None

    def _fill_ratio(qicon, size: int) -> float:
        img = qicon.pixmap(size, size).toImage()
        xs = [x for y in range(img.height()) for x in range(img.width()) if img.pixelColor(x, y).alpha() >= 128]
        return (max(xs) - min(xs) + 1) / float(img.width())

    win_icon = create_app_icon(platform="win32")
    mac_icon = create_app_icon(platform="darwin")
    assert _fill_ratio(win_icon, 256) >= 0.92
    assert 0.78 <= _fill_ratio(mac_icon, 256) <= 0.84


def test_windows_version_info_matches_package_version():
    """packaging/version_info.txt stays synchronized with filterbench.__version__."""
    from filterbench import __version__

    root = Path(__file__).resolve().parents[1]
    ver_txt = (root / "packaging" / "version_info.txt").read_text(encoding="utf-8")
    assert f"StringStruct('ProductVersion', '{__version__}')" in ver_txt
    assert f"StringStruct('FileVersion', '{__version__}.0')" in ver_txt


def test_portable_mode_stores_settings_and_presets_next_to_exe(tmp_path, monkeypatch):
    """When frozen, settings.json, presets.json, and mplconfig live in <exe_dir>/FilterBench_Data."""
    fake_exe = tmp_path / "USB_Drive" / "FilterBench.exe"
    fake_exe.parent.mkdir(parents=True)
    fake_exe.write_bytes(b"MZ")

    monkeypatch.delenv("FILTERBENCH_DATA_DIR", raising=False)
    monkeypatch.delenv("FILTERBENCH_PORTABLE", raising=False)
    monkeypatch.delenv("MPLCONFIGDIR", raising=False)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(fake_exe))

    assert runtime.is_frozen()
    assert runtime.is_portable_mode()
    data_dir = runtime.portable_data_dir()
    assert data_dir == (fake_exe.parent / "FilterBench_Data").resolve()
    assert settings.default_settings_path() == data_dir / "settings.json"
    assert presets.default_user_presets_path() == data_dir / "presets.json"

    runtime.configure_portable_environment()
    assert Path(runtime.os.environ["MPLCONFIGDIR"]) == data_dir / "mplconfig"


def test_frozen_meipass_ui_assets_resolution(tmp_path, monkeypatch):
    """Frozen bundle resolves SVG/ICO assets from sys._MEIPASS with forward-slash QSS URLs."""
    fake_meipass = tmp_path / "_MEI12345"
    fake_assets = fake_meipass / "filterbench" / "ui" / "assets"
    fake_assets.mkdir(parents=True)
    (fake_assets / "chevron_down_dark.svg").write_text("<svg/>", encoding="utf-8")

    monkeypatch.setattr(sys, "_MEIPASS", str(fake_meipass), raising=False)
    assert runtime.ui_assets_dir() == fake_assets
    url = _asset_url("chevron_down_dark.svg")
    assert "\\" not in url
    assert url.endswith("/filterbench/ui/assets/chevron_down_dark.svg")


def test_portable_entrypoint_dispatches_cli_subcommands(capsys):
    """packaging/filterbench_entry.py forwards CLI flags cleanly without launching Qt."""
    import importlib.util

    entry_path = Path(__file__).resolve().parents[1] / "packaging" / "filterbench_entry.py"
    spec = importlib.util.spec_from_file_location("filterbench_entry", entry_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)

    rc = mod.main(["design", "--approx", "butterworth", "--type", "lowpass", "--order", "3",
                   "--cutoff", "1e6", "--lc", "--r0", "50", "--no-plot-file"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Order 3" in out or "Butterworth" in out or "L_series" in out or "C_shunt" in out


def test_pyinstaller_spec_and_windows_build_scripts_present():
    """Verify all Windows portable packaging files exist and contain required settings."""
    root = Path(__file__).resolve().parents[1]
    spec_txt = (root / "packaging" / "filterbench_win_portable.spec").read_text(encoding="utf-8")
    ps1_txt = (root / "packaging" / "build_windows_portable.ps1").read_text(encoding="utf-8")
    bat_txt = (root / "packaging" / "build_windows_portable.bat").read_text(encoding="utf-8")
    yml_txt = (root / ".github" / "workflows" / "build-windows-portable.yml").read_text(encoding="utf-8")

    assert "filterbench_icon.ico" in spec_txt
    assert "filterbench_entry.py" in spec_txt
    assert "version_info.txt" in spec_txt
    assert "FilterBench_Data" in ps1_txt
    assert "build_windows_portable.ps1" in bat_txt
    assert "windows-latest" in yml_txt


def test_macos_icns_and_dmg_packaging_present():
    """Verify macOS Retina .icns icon and PyInstaller .app / .dmg build files exist."""
    assert LOGO_ICNS_PATH.is_file()
    raw = LOGO_ICNS_PATH.read_bytes()
    assert raw[:4] == b"icns"
    assert len(raw) > 10_000

    root = Path(__file__).resolve().parents[1]
    spec_txt = (root / "packaging" / "filterbench_macos.spec").read_text(encoding="utf-8")
    sh_txt = (root / "packaging" / "build_macos_dmg.sh").read_text(encoding="utf-8")
    yml_txt = (root / ".github" / "workflows" / "build-macos.yml").read_text(encoding="utf-8")
    assert "filterbench_icon.icns" in spec_txt
    assert "BUNDLE(" in spec_txt
    assert "org.filterbench.workbench" in spec_txt
    assert "FILTERBENCH_TARGET_ARCH" in spec_txt
    assert '"ftr"' in spec_txt and '"tfr"' in spec_txt
    assert "hdiutil create" in sh_txt
    assert "x86_64" in sh_txt and "lipo -archs" in sh_txt
    assert "macos-15" in yml_txt and "macos-15-intel" in yml_txt


def test_macos_app_bundle_uses_user_home_not_bundle_interior(tmp_path, monkeypatch):
    """Frozen macOS .app bundle must NOT write FilterBench_Data inside Contents/MacOS."""
    fake_exe = tmp_path / "Applications" / "FilterBench.app" / "Contents" / "MacOS" / "FilterBench"
    fake_exe.parent.mkdir(parents=True)
    fake_exe.write_bytes(b"")

    monkeypatch.delenv("FILTERBENCH_DATA_DIR", raising=False)
    monkeypatch.delenv("FILTERBENCH_PORTABLE", raising=False)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(fake_exe))

    assert runtime.is_macos_app_bundle()
    assert not runtime.is_portable_mode()
    assert runtime.portable_data_dir() is None
    assert settings.default_settings_path() == Path.home() / ".filterbench" / "settings.json"
    assert presets.default_user_presets_path() == Path.home() / ".config" / "filterbench" / "presets.json"
    assert not str(settings.default_settings_path()).startswith(str(tmp_path))
    assert not str(presets.default_user_presets_path()).startswith(str(tmp_path))


def test_branding_icon_is_monochrome_and_dock_scalable():
    """App icon renders purely monochrome pixels with macOS HIG safe margin up to 1024 px."""
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from filterbench.ui.branding import APP_ICON_SIZES, create_app_icon, render_logo_pixmap

    app = QApplication.instance() or QApplication([])
    assert 512 in APP_ICON_SIZES and 1024 in APP_ICON_SIZES
    icon = create_app_icon()
    assert not icon.isNull()
    assert not icon.pixmap(512, 512).isNull()

    img = render_logo_pixmap(256).toImage()
    # Outer corners inside the ~10% macOS HIG safe Dock margin must be transparent
    assert img.pixelColor(4, 4).alpha() == 0
    assert img.pixelColor(251, 251).alpha() == 0
    # Every visible pixel must be monochrome / neutral grayscale (R ≈ G ≈ B)
    for y in range(0, 256, 4):
        for x in range(0, 256, 4):
            c = img.pixelColor(x, y)
            if c.alpha() >= 64:
                assert max(c.red(), c.green(), c.blue()) - min(c.red(), c.green(), c.blue()) <= 10


def test_linux_appimage_uses_user_home_and_xdg_cache(tmp_path, monkeypatch):
    """Frozen Linux AppImage mounts read-only, so it stores config in user home and MPL cache in XDG_CACHE_HOME."""
    fake_mount_exe = tmp_path / ".mount_FilterBench" / "usr" / "lib" / "filterbench" / "FilterBench"
    fake_mount_exe.parent.mkdir(parents=True)
    fake_mount_exe.write_bytes(b"")
    xdg_cache = tmp_path / "xdg_cache"

    monkeypatch.delenv("FILTERBENCH_DATA_DIR", raising=False)
    monkeypatch.delenv("FILTERBENCH_PORTABLE", raising=False)
    monkeypatch.delenv("MPLCONFIGDIR", raising=False)
    monkeypatch.setenv("APPIMAGE", str(tmp_path / "FilterBench-v0.1.3-linux-x86_64.AppImage"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg_cache))
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(fake_mount_exe))

    assert runtime.is_linux_appimage()
    assert not runtime.is_portable_mode()
    assert runtime.portable_data_dir() is None
    runtime.configure_portable_environment()
    assert Path(runtime.os.environ["MPLCONFIGDIR"]) == xdg_cache / "filterbench" / "mplconfig"
    assert not str(settings.default_settings_path()).startswith(str(fake_mount_exe.parent))


def test_linux_portable_tarball_and_xdg_config_fallback(tmp_path, monkeypatch):
    """Extracted Linux portable tarball uses <exe_dir>/FilterBench_Data and respects XDG_CONFIG_HOME fallback."""
    fake_exe = tmp_path / "FilterBench" / "FilterBench"
    fake_exe.parent.mkdir(parents=True)
    fake_exe.write_bytes(b"")
    xdg_cfg = tmp_path / "xdg_cfg"

    monkeypatch.delenv("FILTERBENCH_DATA_DIR", raising=False)
    monkeypatch.delenv("FILTERBENCH_PORTABLE", raising=False)
    monkeypatch.delenv("APPIMAGE", raising=False)
    monkeypatch.delenv("APPDIR", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg_cfg))
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(fake_exe))

    assert not runtime.is_linux_appimage()
    assert runtime.is_portable_mode()
    assert runtime.portable_data_dir() == (fake_exe.parent / "FilterBench_Data").resolve()
    assert runtime._os_fallback_data_dir() == xdg_cfg / "filterbench"


def test_linux_packaging_spec_desktop_mime_and_ci_present():
    """Verify all Linux packaging files, Freedesktop XML/desktop entry, and CI workflow exist and parse cleanly."""
    import xml.etree.ElementTree as ET

    root = Path(__file__).resolve().parents[1]
    spec_txt = (root / "packaging" / "filterbench_linux.spec").read_text(encoding="utf-8")
    sh_txt = (root / "packaging" / "build_linux.sh").read_text(encoding="utf-8")
    inst_txt = (root / "packaging" / "linux" / "install_desktop_entry.sh").read_text(encoding="utf-8")
    desk_txt = (root / "packaging" / "linux" / "org.filterbench.workbench.desktop").read_text(encoding="utf-8")
    mime_path = root / "packaging" / "linux" / "org.filterbench.workbench.xml"
    yml_txt = (root / ".github" / "workflows" / "build-linux.yml").read_text(encoding="utf-8")

    assert "filterbench_entry.py" in spec_txt
    assert "filterbench.ftr_import" in spec_txt
    assert "filterbench.ui.i18n" in spec_txt
    assert "filterbench_icon.png" in sh_txt and "filterbench_icon.svg" in sh_txt
    assert "AppImage" in sh_txt and "SHA256SUMS-linux.txt" in sh_txt
    assert "org.filterbench.workbench.desktop" in inst_txt
    assert "Icon=org.filterbench.workbench" in desk_txt
    assert "StartupWMClass=FilterBench" in desk_txt
    assert "application/x-filterbench-ftr" in desk_txt
    assert "ubuntu-24.04" in yml_txt and "build_linux.sh" in yml_txt

    # Validate Freedesktop shared-mime-info XML syntax & globs
    tree = ET.parse(mime_path)
    globs = {el.attrib.get("pattern") for el in tree.getroot().iter() if el.tag.endswith("glob")}
    assert {"*.fbench.json", "*.ftr", "*.tfr"}.issubset(globs)
    # AppDir must be chmodded to >=0755 for modern appimagetool permission checks
    assert 'chmod 0755 "$APPDIR"' in sh_txt and 'chmod -R a+rX "$APPDIR"' in sh_txt


def test_macos_workflow_uses_dynamic_matrix_not_job_level_matrix_if():
    """build-macos.yml must not reference matrix.* in a job-level if: expression."""
    root = Path(__file__).resolve().parents[1]
    yml_txt = (root / ".github" / "workflows" / "build-macos.yml").read_text(encoding="utf-8")
    assert "fromJSON(needs.prepare.outputs.matrix)" in yml_txt
    for line in yml_txt.splitlines():
        if line.lstrip().startswith("if:"):
            assert "matrix." not in line


def test_cli_handles_windows_cp1252_stdout_with_unicode_omega(monkeypatch):
    """CLI synthesis printing Ω/±/µ must never fail with charmap UnicodeEncodeError on cp1252 stdout."""
    import io
    from filterbench import cli

    buf = io.BytesIO()
    cp1252_stdout = io.TextIOWrapper(buf, encoding="cp1252", errors="strict")
    monkeypatch.setattr(sys, "stdout", cp1252_stdout)

    rc = cli.main([
        "design", "--approx", "butterworth", "--type", "lowpass",
        "--order", "5", "--cutoff", "1e6", "--lc", "--r0", "50", "--no-plot-file",
    ])
    cp1252_stdout.flush()
    assert rc == 0
    out = buf.getvalue().decode("utf-8")
    assert "50 Ω" in out


def test_portable_entrypoint_covers_all_cli_subcommands_including_mcp(capsys):
    """filterbench_entry.py dispatches every CLI subcommand (including mcp) without Qt."""
    import importlib.util
    from filterbench.cli import _build_parser

    entry_path = Path(__file__).resolve().parents[1] / "packaging" / "filterbench_entry.py"
    spec = importlib.util.spec_from_file_location("filterbench_entry_mcp", entry_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)

    parser = _build_parser()
    subcommands: set[str] = set()
    for action in parser._actions:
        if hasattr(action, "choices") and isinstance(action.choices, dict):
            subcommands.update(action.choices.keys())
    assert "mcp" in subcommands
    assert subcommands.issubset(mod._CLI_SUBCOMMANDS)

    rc = mod.main(["mcp", "--status"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "opencode" in out


def test_resolve_mcp_command_when_frozen_prefers_app_or_appimage(monkeypatch, tmp_path):
    """Frozen desktop builds resolve MCP command to the binary itself (or APPIMAGE)."""
    from filterbench.ai.config import resolve_mcp_command

    fake_bin = tmp_path / "FilterBench.app" / "Contents" / "MacOS" / "FilterBench"
    fake_bin.parent.mkdir(parents=True)
    fake_bin.write_bytes(b"")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(fake_bin))
    monkeypatch.delenv("APPIMAGE", raising=False)

    assert resolve_mcp_command() == [str(fake_bin), "mcp"]

    fake_appimage = tmp_path / "FilterBench-v0.2.0-linux-x86_64.AppImage"
    fake_appimage.write_bytes(b"")
    monkeypatch.setenv("APPIMAGE", str(fake_appimage))
    assert resolve_mcp_command() == [str(fake_appimage), "mcp"]


def test_packaging_specs_and_scripts_bundle_mcp_ai_extra():
    """All three platform specs and build scripts include the ai/mcp extra."""
    root = Path(__file__).resolve().parents[1]
    for spec_name in (
        "filterbench_macos.spec",
        "filterbench_linux.spec",
        "filterbench_win_portable.spec",
    ):
        txt = (root / "packaging" / spec_name).read_text(encoding="utf-8")
        assert 'collect_submodules(\n        "mcp"' in txt
        assert "jsonschema_specifications" in txt
        assert "anyio._backends._asyncio" in txt
    for script_name in (
        "build_macos_dmg.sh",
        "build_linux.sh",
        "build_windows_portable.ps1",
    ):
        txt = (root / "packaging" / script_name).read_text(encoding="utf-8")
        assert "--extra ai" in txt



