# PyInstaller spec: one-folder Windows build of Effects Engine (D42).
# Built by tools/build_windows.ps1, which first writes packaging/version_info.txt.
#   .\.venv\Scripts\python -m PyInstaller --noconfirm --clean packaging\EffectsEngine.spec
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

ROOT = Path(SPECPATH).resolve().parent

# Effects, dithers and color modules are found at run time (pkgutil), so list them.
hidden = collect_submodules("engine") + collect_submodules("ui")
# Numba imports several of its parts (C extensions included) lazily; take all of it
# except its test suites.
hidden += collect_submodules(
    "numba", filter=lambda n: ".tests" not in n and not n.startswith("numba.testing"))

datas = [
    (str(ROOT / "engine" / "data"), "engine/data"),
    # the ffmpeg program used for video (Phase 18, D44); found by imageio_ffmpeg at run time
    *collect_data_files("imageio_ffmpeg", subdir="binaries", includes=["*.exe"]),
    (str(ROOT / "engine" / "presets" / "builtin"), "engine/presets/builtin"),
    (str(ROOT / "ui" / "resources"), "ui/resources"),
]

# Not used by the app; some come in through optional imports of the libraries.
excludes = [
    "tkinter", "_tkinter", "unittest", "pydoc_data", "pytest", "_pytest", "IPython",
    "matplotlib", "scipy", "pandas", "setuptools", "pip", "PyInstaller",
    "numba.testing", "numba.tests", "llvmlite.tests", "numpy.tests",
    "PIL.ImageTk", "PIL.ImageQt",
]

a = Analysis(
    [str(ROOT / "main.py")],
    pathex=[str(ROOT)],
    binaries=[],
    datas=datas,
    hiddenimports=hidden,
    hookspath=[],
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,      # keep docstrings and asserts: Numba and our tests rely on them
)
# Qt's software OpenGL fallback and its translations are unused (QtWidgets only,
# English UI): about 27 MB.
a.binaries = [b for b in a.binaries if not b[0].lower().endswith("opengl32sw.dll")]
a.datas = [d for d in a.datas if "pyside6/translations" not in d[0].lower().replace("\\", "/")]
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="EffectsEngine",
    icon=str(ROOT / "ui" / "resources" / "e2.ico"),
    version=str(ROOT / "packaging" / "version_info.txt"),
    console=False,
    disable_windowed_traceback=False,
    upx=False,       # UPX-packed DLLs trigger antivirus false positives
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="EffectsEngine",
)
