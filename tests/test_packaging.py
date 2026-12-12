"""Phase 15: version, icon, About dialog and the build helpers (the frozen
build itself is checked by tools/build_windows.ps1 and its smoke test)."""
import os
import re
import sys
from importlib.metadata import distribution
from pathlib import Path

import pytest
from PIL import Image

import engine
from engine.version import VERSION_TUPLE, __version__

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packaging"))
import build_helpers  # noqa: E402


def test_version_is_semver_and_public():
    assert re.fullmatch(r"\d+\.\d+\.\d+", __version__)
    assert engine.__version__ == __version__
    assert VERSION_TUPLE == tuple(int(p) for p in __version__.split("."))


def test_icon_has_all_sizes():
    ico = Image.open(ROOT / "ui" / "resources" / "e2.ico")
    assert {(16, 16), (32, 32), (48, 48), (256, 256)} <= set(ico.info["sizes"])
    assert Image.open(ROOT / "ui" / "resources" / "e2.png").size == (256, 256)


def test_version_info_file(tmp_path, monkeypatch):
    out = build_helpers.write_version_info()
    text = out.read_text(encoding="utf-8")
    assert f"'{__version__}'" in text and "EffectsEngine.exe" in text
    t = tuple(VERSION_TUPLE) + (0,) * (4 - len(VERSION_TUPLE))
    assert f"filevers={t}" in text


def _runtime_requirements():
    names = []
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if line:
            names.append(re.split(r"[=<>~!]", line)[0].strip().lower())
    return names


def test_every_runtime_dependency_is_credited():
    bundled = {n.lower() for n in build_helpers.BUNDLED}
    third = (ROOT / "docs" / "THIRD_PARTY.md").read_text(encoding="utf-8")
    for name in _runtime_requirements():
        assert name in bundled, name
        assert distribution(name).version in third, name


def test_licence_files_found_for_each_bundled_package():
    for name in build_helpers.BUNDLED:
        assert build_helpers._licence_files(name), name
    for f in ("LGPL-3.0.txt", "GPL-3.0.txt"):
        text = (ROOT / "packaging" / "licenses" / f).read_text(encoding="utf-8")
        assert "Version 3, 29 June 2007" in text


def test_finish_and_zip(tmp_path):
    app = tmp_path / "EffectsEngine"
    app.mkdir()
    (app / "EffectsEngine.exe").write_bytes(b"MZ")
    build_helpers.finish(app)
    lic = app / "licenses"
    assert (lic / "LGPL-3.0.txt").is_file() and (lic / "GPL-3.0.txt").is_file()
    assert any((lic).glob("python-*/LICENSE.txt"))
    assert (app / "USER_GUIDE.md").is_file()
    z = tmp_path / "app.zip"
    build_helpers.make_zip(app, z)
    import zipfile
    names = zipfile.ZipFile(z).namelist()
    assert "EffectsEngine/EffectsEngine.exe" in names
    assert "EffectsEngine/licenses/LGPL-3.0.txt" in names


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from ui.app import create_app
    return create_app()


def test_about_dialog_lists_licences(qapp):
    from ui.about import THIRD_PARTY, AboutDialog
    dlg = AboutDialog("Effects Engine (E²)")
    text = dlg.text.toPlainText()
    assert __version__ in text
    for name, _use, lic, _url in THIRD_PARTY:
        assert name in text and lic in text
    assert "LGPL-3.0" in text
    assert not qapp.windowIcon().isNull()
    dlg.close()


def test_installer_script():
    """The Inno Setup script installs the built folder, asks for-me / for-everyone,
    keeps a fixed AppId and is called by the build script with the version."""
    iss = (ROOT / "packaging" / "installer.iss").read_text(encoding="utf-8")
    assert 'Source: "dist\\EffectsEngine\\*"' in iss
    assert "PrivilegesRequired=lowest" in iss and "PrivilegesRequiredOverridesAllowed=dialog" in iss
    assert re.search(r"AppId=\{\{[0-9A-F-]{36}\}", iss)
    assert "OutputBaseFilename=EffectsEngine-{#AppVersion}-win64-setup" in iss
    for line in re.findall(r"^(?:SetupIconFile)=(.+)$", iss, re.M):
        assert (ROOT / line.strip()).is_file()
    assert "%APPDATA%\\EffectsEngine are kept" in iss       # uninstall keeps the user's presets
    ps = (ROOT / "tools" / "build_windows.ps1").read_text(encoding="utf-8")
    assert "/DAppVersion=$version" in ps and "packaging\\installer.iss" in ps
