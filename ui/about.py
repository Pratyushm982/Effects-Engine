"""About dialog: what the app is, its version and source, and (under
"Licences…") the build details and third-party licences.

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
from PySide6.QtWidgets import (QDialog, QHBoxLayout, QLabel, QPushButton,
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
    ("uharfbuzz / HarfBuzz", "Hindi text shaping (Devanagari Art)",
     "Apache-2.0; HarfBuzz: Old MIT", "https://github.com/harfbuzz/uharfbuzz"),
    ("Numba", "compiled kernels", "BSD-2-Clause", "https://numba.pydata.org"),
    ("llvmlite / LLVM", "Numba's compiler", "BSD-2-Clause; LLVM: Apache-2.0 with LLVM exception",
     "https://llvmlite.readthedocs.io"),
    ("imageio-ffmpeg", "video in and out", "BSD-2-Clause",
     "https://github.com/imageio/imageio-ffmpeg"),
    ("FFmpeg (program bundled by imageio-ffmpeg)", "video decoding and encoding",
     "GPL-3.0 (separate program; see FFMPEG-NOTICE.txt in the licence folder)",
     "https://ffmpeg.org"),
    ("Inter, Space Grotesk, JetBrains Mono", "interface fonts", "SIL Open Font License 1.1",
     "https://github.com/rsms/inter"),
]


def licenses_dir() -> Path | None:
    """The `licenses` folder next to the frozen exe (None when running from source)."""
    if getattr(sys, "frozen", False):
        d = Path(sys.executable).resolve().parent / "licenses"
        return d if d.is_dir() else None
    return None


SUMMARY = ("Effects Engine turns pictures, GIFs and videos into dithered, retro and glitch "
           "art. Stack effects as layers, tune every setting with a live preview, start from "
           "presets, then export at full size.")


def about_html() -> str:
    """The licence details (shown under "Licences")."""
    rows = "".join(f"<tr><td><a href='{url}'>{name}</a></td><td>{use}</td><td>{lic}</td></tr>"
                   for name, use, lic, url in THIRD_PARTY)
    build = "frozen build" if getattr(sys, "frozen", False) else "running from source"
    return (
        f"<p>Version {engine.__version__} ({build}) · Python {platform.python_version()}, "
        f"Qt {qVersion()}, PySide6 {PYSIDE_VERSION}</p>"
        "<p>Effects Engine is free software: you can redistribute it and/or modify it under "
        "the terms of the GNU General Public License, version 3 or (at your option) any later "
        "version. It comes with ABSOLUTELY NO WARRANTY. See the <i>LICENSE</i> file next to "
        "EffectsEngine.exe.</p>"
        "<p>Built with these open-source projects. Qt and PySide6 are used under the LGPL-3.0 "
        "as separate, replaceable libraries. The full licence texts are in the "
        "<i>licenses</i> folder next to EffectsEngine.exe.</p>"
        "<table cellspacing='0' cellpadding='3'>"
        "<tr><th align='left'>Project</th><th align='left'>Used for</th>"
        f"<th align='left'>Licence</th></tr>{rows}</table>"
    )


class AboutDialog(QDialog):
    def __init__(self, app_name: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle("About")
        self.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
        self.setFixedWidth(520)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(28, 24, 28, 20)
        lay.setSpacing(14)
        head = QHBoxLayout()
        head.setSpacing(14)
        icon = QLabel()
        pix = QPixmap(str(RESOURCES / "e2.png"))
        if not pix.isNull():
            pix = pix.scaled(128, 128, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            pix.setDevicePixelRatio(2.0)
            icon.setPixmap(pix)
        head.addWidget(icon)
        title = QLabel(f"<span style='font-family:\"Space Grotesk\"; font-size:20px; font-weight:700'>{app_name}</span><br>"
                       f"Version {engine.__version__}")
        head.addWidget(title, 1)
        lay.addLayout(head)
        summary = QLabel(SUMMARY)
        summary.setWordWrap(True)
        lay.addWidget(summary)
        source = QLabel("Free and open source (GPL-3.0). Source code: <a href='https://github"
                        ".com/Pratyushm982/photo-edit'>github.com/Pratyushm982/photo-edit</a>")
        source.setObjectName("helpText")
        source.setWordWrap(True)
        source.setOpenExternalLinks(True)
        lay.addWidget(source)
        self.text = QTextBrowser()
        self.text.setOpenExternalLinks(True)
        self.text.setHtml(about_html())
        self.text.setMinimumHeight(260)
        self.text.hide()
        lay.addWidget(self.text, 1)
        row = QHBoxLayout()
        self.licences = QPushButton("Licences…")
        self.licences.setObjectName("flatButton")
        self.licences.setCheckable(True)
        self.licences.toggled.connect(self._show_licences)
        row.addWidget(self.licences)
        lic = licenses_dir()
        if lic is not None:
            b = QPushButton("Open licence folder")
            b.setObjectName("flatButton")
            b.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(lic))))
            row.addWidget(b)
        row.addStretch(1)
        close = QPushButton("Close")
        close.setObjectName("primaryButton")
        close.clicked.connect(self.reject)
        row.addWidget(close)
        lay.addLayout(row)

    def _show_licences(self, on: bool) -> None:
        self.text.setVisible(on)
        self.adjustSize()
