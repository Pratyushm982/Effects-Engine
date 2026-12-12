"""Appearance: pick a theme, or make your own in the theme editor (Phase 16, D50).

A theme changes every colour of the app, the effect layer cards included. The
area around the picture always stays neutral grey, so a theme never changes
how the picture looks. Clicking a theme shows it at once; Cancel goes back.
"""
from __future__ import annotations

from PySide6.QtCore import QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import (QApplication, QButtonGroup, QColorDialog, QComboBox, QDialog,
                               QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel, QLineEdit,
                               QMessageBox, QPushButton, QScrollArea, QVBoxLayout, QWidget)

from . import theme
from .theme import APP_KEYS, APP_LABELS, FAMILY_KEYS, FAMILY_LABELS, Theme

THEME_FILTER = "Effects Engine theme (*.json);;All files (*)"


def paint_mini(p: QPainter, r: QRectF, t: Theme) -> None:
    """A tiny drawing of the main window in theme `t`."""
    p.save()
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(Qt.NoPen)
    p.setBrush(QColor(t["bg"]))
    p.drawRoundedRect(r, 8, 8)
    w, h = r.width(), r.height()
    left = QRectF(r.left() + w * 0.03, r.top() + h * 0.1, w * 0.56, h * 0.84)
    p.setBrush(QColor(t["canvas"]))
    p.drawRoundedRect(left, 5, 5)
    p.setBrush(QColor("#8a8a8a"))
    p.drawRoundedRect(QRectF(left.center().x() - left.width() * 0.2, left.top() + left.height()
                             * 0.12, left.width() * 0.4, left.height() * 0.76), 2, 2)
    p.setBrush(QColor(t["accent"]))
    p.drawRoundedRect(QRectF(r.right() - w * 0.17, r.top() + h * 0.035, w * 0.12, h * 0.045),
                      3, 3)
    x = r.left() + w * 0.63
    cw = w * 0.34
    y = r.top() + h * 0.12
    for key, open_ in (("tone", False), ("texture", True), ("ordered", True), ("light", False)):
        if y > r.bottom() - 6:
            break
        p.setBrush(QColor(t[key]))
        p.drawRoundedRect(QRectF(x, y, cw * 0.35, h * 0.05), 2, 2)
        p.drawRoundedRect(QRectF(x, y + h * 0.04, cw, h * 0.09), 2, 2)
        y += h * 0.13
        if open_:
            p.setBrush(QColor(t["panel"]))
            p.setPen(QColor(t[key]))
            p.drawRoundedRect(QRectF(x, y - h * 0.005, cw, h * 0.12), 2, 2)
            p.setPen(Qt.NoPen)
            y += h * 0.14
        y += h * 0.02
    p.restore()


class ThemeCard(QFrame):
    clicked = Signal(str)

    def __init__(self, t: Theme, parent=None):
        super().__init__(parent)
        self.setObjectName("themeCard")
        self.theme = t
        self.setCursor(Qt.PointingHandCursor)
        self.setFixedSize(QSize(222, 158))
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.addStretch(1)
        row = QHBoxLayout()
        name = QLabel(t.name)
        row.addWidget(name)
        row.addStretch(1)
        self.tag = QLabel("Light" if t.is_light() else ("" if t.builtin else "Yours"))
        self.tag.setObjectName("helpText")
        row.addWidget(self.tag)
        lay.addLayout(row)

    def set_selected(self, on: bool, in_use: bool = False) -> None:
        self.setProperty("selected", "true" if on else "false")
        self.style().unpolish(self)
        self.style().polish(self)
        if in_use:
            self.tag.setText("In use")
        else:
            self.tag.setText("Light" if self.theme.is_light() else
                             ("" if self.theme.builtin else "Yours"))

    def paintEvent(self, e):
        super().paintEvent(e)
        p = QPainter(self)
        paint_mini(p, QRectF(8, 8, self.width() - 16, self.height() - 44), self.theme)

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self.clicked.emit(self.theme.name)


class AppearanceDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Appearance")
        self.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
        self.original = theme.current()
        self.chosen = self.original
        lay = QVBoxLayout(self)
        lay.setContentsMargins(24, 20, 24, 20)
        lay.setSpacing(12)
        title = QLabel("Appearance")
        title.setObjectName("dialogTitle")
        lay.addWidget(title)
        note = QLabel("Pick a theme. A theme changes every colour in the app, including the "
                      "effect layer cards. Customize colours… lets you change any colour and "
                      "save your own. The area around your image always stays neutral grey, "
                      "so a theme never changes how your picture looks.")
        note.setObjectName("helpText")
        note.setWordWrap(True)
        lay.addWidget(note)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.NoFrame)
        host = QWidget()
        self.grid = QGridLayout(host)
        self.grid.setSpacing(12)
        self.grid.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.scroll.setWidget(host)
        self.scroll.setMinimumSize(720, 520)
        lay.addWidget(self.scroll, 1)
        foot = QHBoxLayout()
        custom = QPushButton("Customize colours…")
        custom.setObjectName("flatButton")
        custom.clicked.connect(lambda: self.edit_theme(self.chosen))
        foot.addWidget(custom)
        self.delete_button = QPushButton("Delete theme")
        self.delete_button.setObjectName("flatButton")
        self.delete_button.clicked.connect(self.delete_chosen)
        foot.addWidget(self.delete_button)
        foot.addStretch(1)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        foot.addWidget(cancel)
        apply = QPushButton("Apply")
        apply.setObjectName("primaryButton")
        apply.clicked.connect(self.accept)
        foot.addWidget(apply)
        lay.addLayout(foot)
        self.cards: dict[str, ThemeCard] = {}
        self.fill()

    def fill(self) -> None:
        while self.grid.count():
            w = self.grid.takeAt(0).widget()
            if w is not None:
                w.deleteLater()
        self.cards = {}
        themes = theme.all_themes()
        for i, t in enumerate(themes):
            c = ThemeCard(t)
            c.clicked.connect(self.pick)
            self.cards[t.name] = c
            self.grid.addWidget(c, i // 3, i % 3)
        new = QPushButton("+\n\nNew theme\nStarts from the selected one")
        new.setObjectName("newThemeCard")
        new.setFixedSize(QSize(222, 158))
        new.setCursor(Qt.PointingHandCursor)
        new.clicked.connect(lambda: self.edit_theme(self.chosen, new=True))
        n = len(themes)
        self.grid.addWidget(new, n // 3, n % 3)
        self._mark()

    def _mark(self) -> None:
        for name, c in self.cards.items():
            c.set_selected(name == self.chosen.name, name == self.chosen.name)
        self.delete_button.setVisible(not self.chosen.builtin)

    def pick(self, name: str) -> None:
        t = theme.find_theme(name)
        self.chosen = t
        theme.apply(QApplication.instance(), t)
        self._mark()

    def accept(self) -> None:
        theme.apply(QApplication.instance(), self.chosen, remember=True)
        super().accept()

    def reject(self) -> None:
        theme.apply(QApplication.instance(), self.original)
        super().reject()

    def delete_chosen(self) -> None:
        if self.chosen.builtin:
            return
        if QMessageBox.question(self, "Delete theme", f"Delete your theme “{self.chosen.name}”?"
                                ) != QMessageBox.Yes:
            return
        theme.delete_user_theme(self.chosen.name)
        self.pick(theme.DEFAULT)
        self.fill()

    def edit_theme(self, base: Theme, new: bool = False):
        start = base.copy("My theme" if (new or base.builtin) else base.name)
        ed = ThemeEditor(start, self)
        if ed.exec() == QDialog.Accepted and ed.saved is not None:
            self.chosen = ed.saved
            self.fill()
            self.pick(ed.saved.name)
        else:
            theme.apply(QApplication.instance(), self.chosen)
        return ed


class _ColorRow(QPushButton):
    def __init__(self, key: str, label: str, parent=None):
        super().__init__(parent)
        self.key = key
        self.setObjectName("colorRow")
        self.setCheckable(True)
        self.setCursor(Qt.PointingHandCursor)
        self.setMinimumHeight(32)
        row = QHBoxLayout(self)
        row.setContentsMargins(8, 0, 8, 0)
        row.setSpacing(10)
        self.swatch = QLabel()
        self.swatch.setFixedSize(20, 20)
        row.addWidget(self.swatch)
        row.addWidget(QLabel(label), 1)
        self.hex = QLabel()
        self.hex.setObjectName("paramValue")
        row.addWidget(self.hex)

    def set_color(self, c: str) -> None:
        self.swatch.setStyleSheet(f"background: {c}; border-radius: 5px; "
                                  f"border: 1px solid rgba(128,128,128,0.4);")
        self.hex.setText(c.upper())


class ThemeEditor(QDialog):
    """Every colour of a theme: the 11 app colours and the 16 layer-card colours
    plus the text on cards. Changes show in the app while the window is open."""

    def __init__(self, start: Theme, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Theme editor")
        self.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
        self.theme = Theme(start.name, dict(start.colors), start.base, False)
        self.base_colors = dict(theme.BUILTIN.get(start.base, theme.BUILTIN[theme.DEFAULT]))
        self.saved: Theme | None = None
        self._seed = 0
        lay = QVBoxLayout(self)
        lay.setContentsMargins(24, 20, 24, 20)
        lay.setSpacing(12)
        title = QLabel("Theme editor")
        title.setObjectName("dialogTitle")
        lay.addWidget(title)
        top = QHBoxLayout()
        top.addWidget(QLabel("Name"))
        self.name = QLineEdit(self.theme.name)
        self.name.setFixedWidth(200)
        top.addWidget(self.name)
        top.addSpacing(12)
        top.addWidget(QLabel("Starts from"))
        self.base = QComboBox()
        self.base.addItems(list(theme.BUILTIN))
        self.base.setCurrentText(self.theme.base)
        self.base.currentTextChanged.connect(self._rebase)
        top.addWidget(self.base)
        top.addStretch(1)
        for text, fn in (("Import…", self.import_file), ("Export…", self.export_file)):
            b = QPushButton(text)
            b.setObjectName("flatButton")
            b.clicked.connect(fn)
            top.addWidget(b)
        lay.addLayout(top)
        cols = QHBoxLayout()
        cols.setSpacing(24)
        left = QVBoxLayout()
        left.setSpacing(2)
        lab = QLabel("APP")
        lab.setObjectName("sideLabel")
        left.addWidget(lab)
        self.rows: dict[str, _ColorRow] = {}
        self.group = QButtonGroup(self)
        self.group.setExclusive(True)
        for k in APP_KEYS:
            left.addWidget(self._row(k, APP_LABELS[k]))
        self.picker = QColorDialog()
        self.picker.setOptions(QColorDialog.NoButtons | QColorDialog.DontUseNativeDialog)
        self.picker.setWindowFlags(Qt.Widget)
        self.picker.currentColorChanged.connect(self._picked)
        left.addWidget(self.picker)
        grey = QLabel("Image area: always neutral grey")
        grey.setObjectName("helpText")
        left.addWidget(grey)
        cols.addLayout(left, 1)
        right = QVBoxLayout()
        right.setSpacing(2)
        lab = QLabel("LAYER CARDS")
        lab.setObjectName("sideLabel")
        right.addWidget(lab)
        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(2)
        for i, k in enumerate(FAMILY_KEYS):
            grid.addWidget(self._row(k, FAMILY_LABELS[k]), i // 2, i % 2)
        grid.addWidget(self._row("on", "Text on cards"), len(FAMILY_KEYS) // 2, 0)
        right.addLayout(grid)
        qs = QHBoxLayout()
        qs.addWidget(QLabel("Quick set"))
        for text, mode in (("As set", "reset"), ("Brighter", "brighter"), ("Softer", "softer"),
                           ("One colour", "one"), ("Shuffle", "shuffle")):
            b = QPushButton(text)
            b.setObjectName("segment")
            b.clicked.connect(lambda _=False, m=mode: self.quick(m))
            qs.addWidget(b)
        qs.addStretch(1)
        right.addLayout(qs)
        lab = QLabel("PREVIEW")
        lab.setObjectName("sideLabel")
        right.addWidget(lab)
        self.preview = _Preview(self)
        right.addWidget(self.preview, 1)
        cols.addLayout(right, 1)
        # the colour lists scroll, so the window fits small screens (title and
        # buttons stay put); it can be resized from its corner
        body = QWidget()
        body.setLayout(cols)
        self.body_scroll = QScrollArea()
        self.body_scroll.setWidgetResizable(True)
        self.body_scroll.setFrameShape(QFrame.NoFrame)
        self.body_scroll.setWidget(body)
        lay.addWidget(self.body_scroll, 1)
        self.setSizeGripEnabled(True)
        foot = QHBoxLayout()
        reset = QPushButton("Reset to the starting theme")
        reset.setObjectName("flatButton")
        reset.clicked.connect(lambda: self._rebase(self.base.currentText()))
        foot.addWidget(reset)
        foot.addStretch(1)
        live = QLabel("Changes show live in the app while this window is open.")
        live.setObjectName("helpText")
        foot.addWidget(live)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        foot.addWidget(cancel)
        save = QPushButton("Save theme")
        save.setObjectName("primaryButton")
        save.clicked.connect(self.save)
        foot.addWidget(save)
        lay.addLayout(foot)
        self.group.buttons()[APP_KEYS.index("accent")].setChecked(True)
        self._select("accent")
        self._sync()
        hint = body.sizeHint()                 # everything visible when the screen allows
        self.resize(hint.width() + 64, hint.height() + 150)

    def _row(self, key, label) -> _ColorRow:
        r = _ColorRow(key, label)
        r.clicked.connect(lambda _=False, k=key: self._select(k))
        self.group.addButton(r)
        self.rows[key] = r
        return r

    def _select(self, key: str) -> None:
        self.current = key
        self.rows[key].setChecked(True)
        self.picker.blockSignals(True)
        self.picker.setCurrentColor(QColor(self.theme[key]))
        self.picker.blockSignals(False)

    def _picked(self, c: QColor) -> None:
        if c.isValid():
            self.theme.colors[self.current] = c.name()
            self._sync(live=True)

    def _rebase(self, name: str) -> None:
        self.theme.base = name
        self.base_colors = dict(theme.BUILTIN[name])
        self.theme.colors = dict(self.base_colors)
        self._select(self.current)
        self._sync(live=True)

    def quick(self, mode: str) -> None:
        if mode == "reset":
            for k in FAMILY_KEYS:
                self.theme.colors[k] = self.base_colors[k]
        else:
            self._seed += 1
            self.theme.colors = theme.quick_set(self.theme.colors, mode, self._seed)
        self._sync(live=True)

    def _sync(self, live: bool = False) -> None:
        for k, r in self.rows.items():
            r.set_color(self.theme[k])
        self.preview.update()
        if live:
            theme.apply(QApplication.instance(), self.theme)

    def save(self) -> None:
        name = self.name.text().strip() or "My theme"
        self.theme.name = name
        self.saved = theme.save_user_theme(self.theme)
        self.accept()

    def import_file(self, path: str | None = None) -> None:
        if path is None:
            path, _ = QFileDialog.getOpenFileName(self, "Import theme", "", THEME_FILTER)
            if not path:
                return
        try:
            t = theme.import_theme(path)
        except ValueError as e:
            QMessageBox.warning(self, "Could not import theme", str(e))
            return
        self.theme = Theme(t.name, t.colors, t.base, False)
        self.name.setText(t.name)
        self.base.blockSignals(True)
        self.base.setCurrentText(t.base)
        self.base.blockSignals(False)
        self._select(self.current)
        self._sync(live=True)

    def export_file(self, path: str | None = None) -> None:
        if path is None:
            path, _ = QFileDialog.getSaveFileName(self, "Export theme",
                                                  f"{self.name.text() or 'theme'}.json",
                                                  THEME_FILTER)
            if not path:
                return
        self.theme.name = self.name.text().strip() or "My theme"
        theme.export_theme(self.theme, path)


class _Preview(QWidget):
    def __init__(self, editor: ThemeEditor):
        super().__init__()
        self.editor = editor
        self.setMinimumHeight(220)

    def paintEvent(self, _e):
        p = QPainter(self)
        paint_mini(p, QRectF(0, 0, self.width(), self.height()), self.editor.theme)
