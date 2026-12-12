"""Add effect: a browser of every effect (Phase 16, D50). Families on the left
(dither families, then effect families, with their colour and count), a grid
of effects on the right, each with a preview on the sample picture, its name
and one-line summary. Search looks through every family. Double-click an
effect, or pick it and press Add, to add it as the last layer (applied after the
others).

Everything comes from the engine's registry: a new effect or family shows up
here by itself (an unknown family gets one of the theme's card colours)."""
from __future__ import annotations

import threading

import numpy as np
from PySide6.QtCore import QRectF, QSize, Qt, Signal
from PySide6.QtGui import QFont, QPainter, QPixmap
from PySide6.QtWidgets import (QButtonGroup, QDialog, QFrame, QGridLayout, QHBoxLayout, QLabel,
                               QLineEdit, QPushButton, QScrollArea, QVBoxLayout, QWidget)

import engine

from . import theme
from .tabs.presets_tab import preview_image
from .variations import small_copy, to_pixmap

THUMB = (180, 112)
TILE_H = THUMB[1] + 92      # picture, name and two lines of summary: tiles never stretch
FAMILY_NOTES = {
    "Error diffusion": "Grain that spreads each pixel's rounding error to its neighbours.",
    "Noise & space-filling": "Noise thresholds and curves that walk the picture.",
    "Ordered & threshold": "Repeating threshold grids and hard cut-offs: retro pixel looks.",
    "Pattern": "Tiles and grown patterns that stand in for tone.",
    "Halftone": "Dots, inks and shapes like printed paper.",
    "Lines & modulation": "Lines whose width or spacing follows the tone.",
    "Drawing": "Outlines and contours, like a pen drawing.",
    "ASCII / text": "Characters as pixels.",
    "Glitch dither": "Dithers that break on purpose.",
    "Color": "Palettes, gradient maps and color shifts.",
    "Light": "Glow, bevel and vignette.",
    "Texture": "Blur, sharpen, grain, pixelate and edges.",
    "Signal": "CRT and VHS screens.",
    "Glitch": "Compression, slices and pixel sorting.",
    "Time": "Trails and flicker that use earlier frames (video and animation).",
}
_CACHE: dict[str, np.ndarray] = {}
_LOCK = threading.Lock()


def preview_settings(effect: dict, index: int) -> dict:
    """Every effect on its own defaults: dithers come out black and white
    (their default output), so the previews compare the patterns, not colours."""
    params = {"color_mode": "grayscale"} if effect["stage"] == "dither" else {}
    return {"schema": 1, "seed": 1, "stack": [{"effect": effect["id"], "params": params}]}


def preview_crop() -> tuple[np.ndarray, float]:
    """A thumbnail-sized crop from the middle of the sample picture at twice
    the zoom of the whole picture, so each rendered pixel is one thumbnail pixel
    and the grain of a dither stays visible (shrinking a dither blurs it)."""
    small, scale = small_copy(preview_image(), THUMB[0] * 2)
    h, w = small.shape[:2]
    tw, th = min(THUMB[0], w), min(THUMB[1], h)
    x, y = (w - tw) // 2, (h - th) // 2
    return np.ascontiguousarray(small[y:y + th, x:x + tw]), scale


def render_preview(effect: dict, index: int) -> np.ndarray | None:
    with _LOCK:
        if effect["id"] in _CACHE:
            return _CACHE[effect["id"]]
    small, scale = preview_crop()
    try:
        s = preview_settings(effect, index)
        try:
            img = engine.render(small, s, scale=scale)
        except Exception:
            s["stack"][0]["params"] = {}
            img = engine.render(small, s, scale=scale)
    except Exception:
        return None
    with _LOCK:
        _CACHE[effect["id"]] = img
    return img


class EffectTile(QFrame):
    clicked = Signal(str)
    activated = Signal(str)

    def __init__(self, effect: dict, parent=None):
        super().__init__(parent)
        self.setObjectName("effectTile")
        self.effect_id = effect["id"]
        self.setCursor(Qt.PointingHandCursor)
        self.setFixedSize(THUMB[0] + 16, TILE_H)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 10)
        lay.setSpacing(4)
        self.image = QLabel()
        self.image.setFixedSize(*THUMB)
        self.image.setAlignment(Qt.AlignCenter)
        self.image.setStyleSheet(f"background: {theme.current()['inset']}; border-radius: 8px;")
        lay.addWidget(self.image)
        name = QLabel(effect["label"])
        f = name.font()
        f.setWeight(QFont.DemiBold)
        name.setFont(f)
        name.setContentsMargins(4, 4, 4, 0)
        lay.addWidget(name)
        summary = QLabel(effect.get("summary") or "")
        summary.setObjectName("helpText")
        summary.setWordWrap(True)
        summary.setContentsMargins(4, 0, 4, 0)
        summary.setFixedWidth(THUMB[0])
        lay.addWidget(summary)
        lay.addStretch(1)
        if effect.get("help"):
            self.setToolTip(effect["help"])

    def set_image(self, img) -> None:
        if img is None:
            return
        pm = to_pixmap(img)
        w, h = THUMB
        pm = pm.scaled(w, h, Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation)
        pm = pm.copy((pm.width() - w) // 2, (pm.height() - h) // 2, w, h)
        out = QPixmap(w, h)
        out.fill(Qt.transparent)
        p = QPainter(out)
        p.setRenderHint(QPainter.Antialiasing)
        from PySide6.QtGui import QPainterPath
        path = QPainterPath()
        path.addRoundedRect(QRectF(0, 0, w, h), 8, 8)
        p.setClipPath(path)
        p.drawPixmap(0, 0, pm)
        p.end()
        self.image.setPixmap(out)

    def set_selected(self, on: bool) -> None:
        self.setProperty("selected", "true" if on else "false")
        self.style().unpolish(self)
        self.style().polish(self)

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self.clicked.emit(self.effect_id)

    def mouseDoubleClickEvent(self, e):
        if e.button() == Qt.LeftButton:
            self.activated.emit(self.effect_id)


class AddEffectDialog(QDialog):
    chosen = Signal(str)
    _ready = Signal(str, object)

    def __init__(self, effects: list[dict], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Add effect")
        self.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
        self.resize(1120, 760)
        self.effects = effects
        self.index = {e["id"]: i for i, e in enumerate(effects)}
        self.tiles: dict[str, EffectTile] = {}
        self.selected: str | None = None
        self._stop = False
        self._ready.connect(self._show_preview)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(24, 20, 24, 20)
        lay.setSpacing(14)
        head = QHBoxLayout()
        title = QLabel("Add effect")
        title.setObjectName("dialogTitle")
        head.addWidget(title)
        head.addStretch(1)
        self.search = QLineEdit()
        self.search.setPlaceholderText(f"Search {len(effects)} effects")
        self.search.setClearButtonEnabled(True)
        self.search.setFixedWidth(260)
        self.search.textChanged.connect(lambda _t: self._show())
        head.addWidget(self.search)
        lay.addLayout(head)
        body = QHBoxLayout()
        body.setSpacing(18)
        side = QVBoxLayout()
        side.setSpacing(2)
        self.families = QButtonGroup(self)
        self.families.setExclusive(True)
        self.family_names: list[str] = []
        counts: dict[str, int] = {}
        stages: dict[str, str] = {}
        for e in effects:
            counts[e["category"]] = counts.get(e["category"], 0) + 1
            stages.setdefault(e["category"], e["stage"])
        last_stage = None
        for cat in counts:
            if stages[cat] != last_stage:
                last_stage = stages[cat]
                lab = QLabel("DITHER" if last_stage == "dither" else "EFFECTS")
                lab.setObjectName("sideLabel")
                lab.setContentsMargins(10, 10 if side.count() else 0, 0, 4)
                side.addWidget(lab)
            b = QPushButton()
            b.setObjectName("familyRow")
            b.setCheckable(True)
            b.setCursor(Qt.PointingHandCursor)
            row = QHBoxLayout(b)
            row.setContentsMargins(10, 0, 10, 0)
            dot = QLabel()
            dot.setFixedSize(12, 12)
            dot.setStyleSheet(f"background: {theme.current().family(cat)}; border-radius: 3px;")
            row.addWidget(dot)
            name = QLabel("Time (video)" if cat == "Time" else cat)
            row.addWidget(name, 1)
            n = QLabel(str(counts[cat]))
            n.setObjectName("helpText")
            row.addWidget(n)
            b.setMinimumHeight(32)
            b.setMinimumWidth(210)
            self.families.addButton(b, len(self.family_names))
            self.family_names.append(cat)
            side.addWidget(b)
        side.addStretch(1)
        body.addLayout(side)
        right = QVBoxLayout()
        right.setSpacing(4)
        self.family_title = QLabel()
        self.family_title.setObjectName("blockTitle")
        right.addWidget(self.family_title)
        self.family_note = QLabel()
        self.family_note.setObjectName("helpText")
        right.addWidget(self.family_note)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.NoFrame)
        self.grid_host = QWidget()
        self.grid = QGridLayout(self.grid_host)
        self.grid.setContentsMargins(0, 8, 0, 0)
        self.grid.setSpacing(10)
        self.grid.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.scroll.setWidget(self.grid_host)
        right.addWidget(self.scroll, 1)
        body.addLayout(right, 1)
        lay.addLayout(body, 1)
        foot = QHBoxLayout()
        self.hint = QLabel("Double-click an effect, or pick one and press Add, to add it as "
                           "the last layer (applied after the others).")
        self.hint.setObjectName("helpText")
        foot.addWidget(self.hint)
        foot.addStretch(1)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        foot.addWidget(cancel)
        self.add_button = QPushButton("Add")
        self.add_button.setObjectName("primaryButton")
        self.add_button.setEnabled(False)
        self.add_button.clicked.connect(lambda: self.choose(self.selected))
        foot.addWidget(self.add_button)
        lay.addLayout(foot)
        self.families.idClicked.connect(lambda _i: (self.search.clear(), self._show()))
        self.families.button(0).setChecked(True)
        self._show()
        self._worker = threading.Thread(target=self._render_all, name="effect-previews",
                                        daemon=True)
        self._worker.start()

    # -- grid -------------------------------------------------------------------------
    def visible_ids(self) -> list[str]:
        words = self.search.text().lower().split()
        if words:
            return [e["id"] for e in self.effects
                    if all(w in " ".join([e["label"], e["category"], e.get("summary") or "",
                                          e.get("help") or ""]).lower() for w in words)]
        cat = self.family_names[max(0, self.families.checkedId())]
        return [e["id"] for e in self.effects if e["category"] == cat]

    def _show(self) -> None:
        while self.grid.count():
            w = self.grid.takeAt(0).widget()
            if w is not None:
                w.hide()
        ids = self.visible_ids()
        if self.search.text().strip():
            self.family_title.setText(f"{len(ids)} found")
            self.family_note.setText("")
        else:
            cat = self.family_names[max(0, self.families.checkedId())]
            self.family_title.setText("Time (video)" if cat == "Time" else cat)
            self.family_note.setText(FAMILY_NOTES.get(cat, ""))
        cols = 4
        by_id = {e["id"]: e for e in self.effects}
        for i, eid in enumerate(ids):
            t = self.tiles.get(eid)
            if t is None:
                t = EffectTile(by_id[eid])
                t.clicked.connect(self.select)
                t.activated.connect(self.choose)
                with _LOCK:
                    img = _CACHE.get(eid)
                t.set_image(img)
                self.tiles[eid] = t
            t.set_selected(eid == self.selected)
            self.grid.addWidget(t, i // cols, i % cols)
            t.show()

    def _render_all(self) -> None:
        order = self.visible_ids() + [e["id"] for e in self.effects]
        by_id = {e["id"]: e for e in self.effects}
        done = set()
        for eid in order:
            if self._stop:
                return
            if eid in done:
                continue
            done.add(eid)
            img = render_preview(by_id[eid], self.index[eid])
            try:
                self._ready.emit(eid, img)
            except RuntimeError:          # the dialog is gone
                return

    def _show_preview(self, eid, img) -> None:
        t = self.tiles.get(eid)
        if t is not None:
            t.set_image(img)

    def select(self, eid: str) -> None:
        self.selected = eid
        for k, t in self.tiles.items():
            t.set_selected(k == eid)
        self.add_button.setEnabled(True)

    def choose(self, eid: str | None) -> None:
        if eid:
            self.chosen.emit(eid)
            self.accept()

    def done(self, r):
        self._stop = True
        super().done(r)
