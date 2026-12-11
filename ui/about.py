"""About dialog: version, build details and the third-party licences.

The full licence texts ship next to the exe in `licenses\\` (copied by
tools/build_windows.ps1) and are listed in docs/THIRD_PARTY.md.
"""
from __future__ import annotations

import platform
import sys
from pathlib import Path

from PySide6 import __version__ as PYSIDE_VERSION
from PySide6.QtCore import Qt, QUrl, qVersion
from PySide6.QtGui import QDesktopServices, QPixmap
from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QHBoxLayout, QLabel, QPushButton,
                               QTextBrowser, QVBoxLayout)

import engine

RESOURCES = Path(__file__).resolve().parent / "resources"

# (name, what it is used for, licence, project URL). Keep in step with docs/THIRD_PARTY.md.
THIRD_PARTY = [
    ("Python", "runtime", "PSF License 2.0", "https://www.python.org"),
    ("Qt 6", "user interface", "LGPL-3.0", "https://www.qt.io"),
    ("PySide6 / Shiboken6", "Qt for Python", "LGPL-3.0", "https://pyside.org"),
    ("NumPy", "image arrays", "BSD-3-Clause (bundles OpenBLAS, BSD-3-Clause)",
     "https://numpy.org"),
    ("OpenCV (opencv-python-headless)", "filters, color conversion, image files",
     "Apache-2.0 (wheel bundles FFmpeg, LGPL-2.1)", "https://opencv.org"),
    ("Pillow", "image files, glyph rendering", "MIT-CMU (HPND)", "https://python-pillow.org"),
    ("Numba", "compiled kernels", "BSD-2-Clause", "https://numba.pydata.org"),
    ("llvmlite / LLVM", "Numba's compiler", "BSD-2-Clause; LLVM: Apache-2.0 with LLVM exception",
     "https://llvmlite.readthedocs.io"),
    ("imageio-ffmpeg", "video in and out", "BSD-2-Clause",
     "https://github.com/imageio/imageio-ffmpeg"),
    ("FFmpeg (program bundled by imageio-ffmpeg)", "video decoding and encoding",
     "GPL-3.0 (separate program; see FFMPEG-NOTICE.txt in the licence folder)",
     "https://ffmpeg.org"),
]


def licenses_dir() -> Path | None:
    """The `licenses` folder next to the frozen exe (None when running from source)."""
    if getattr(sys, "frozen", False):
        d = Path(sys.executable).resolve().parent / "licenses"
        return d if d.is_dir() else None
    return None


def about_html() -> str:
    rows = "".join(f"<tr><td><a href='{url}'>{name}</a></td><td>{use}</td><td>{lic}</td></tr>"
                   for name, use, lic, url in THIRD_PARTY)
    build = "frozen build" if getattr(sys, "frozen", False) else "running from source"
    return (
        f"<p>Creative dithering, palettes and image effects.</p>"
        f"<p>Version {engine.__version__} ({build})<br>"
        f"Python {platform.python_version()}, Qt {qVersion()}, PySide6 {PYSIDE_VERSION}, "
        f"Windows {platform.version()}</p>"
        "<p>Effects Engine is free software: you can redistribute it and/or modify it under "
        "the terms of the GNU General Public License, version 3 or (at your option) any later "
        "version. It comes with ABSOLUTELY NO WARRANTY. See the <i>LICENSE</i> file next to "
        "EffectsEngine.exe. Source code: "
        "<a href='https://github.com/Pratyushm982/photo-edit'>github.com/Pratyushm982/photo-edit</a></p>"
        "<p><b>Third-party software</b><br>Effects Engine is built with these open-source "
        "projects. Qt and PySide6 are used under the LGPL-3.0 as separate, replaceable "
        "libraries (the Qt DLLs in the app folder). The full licence texts are in the "
        "<i>licenses</i> folder next to EffectsEngine.exe.</p>"
        "<table cellspacing='0' cellpadding='3'>"
        "<tr><th align='left'>Project</th><th align='left'>Used for</th>"
        f"<th align='left'>Licence</th></tr>{rows}</table>"
    )


class AboutDialog(QDialog):
    def __init__(self, app_name: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle("About")
        self.resize(620, 480)
        lay = QVBoxLayout(self)
        head = QHBoxLayout()
        icon = QLabel()
        pix = QPixmap(str(RESOURCES / "e2.png"))
        if not pix.isNull():
            icon.setPixmap(pix.scaled(64, 64, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        head.addWidget(icon)
        title = QLabel(f"<b style='font-size:16px'>{app_name}</b><br>Version {engine.__version__}")
        head.addWidget(title, 1)
        lay.addLayout(head)
        self.text = QTextBrowser()
        self.text.setOpenExternalLinks(True)
        self.text.setHtml(about_html())
        lay.addWidget(self.text, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.rejected.connect(self.reject)
        lic = licenses_dir()
        if lic is not None:
            b = QPushButton("Open licence folder")
            b.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(lic))))
            buttons.addButton(b, QDialogButtonBox.ActionRole)
        lay.addWidget(buttons)
