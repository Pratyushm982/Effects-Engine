"""Built-in widgets for the engine's param types: float, int (slider or
stepper), angle, bool, choice, text, color, palette and gradient."""
from __future__ import annotations

import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QColorDialog, QComboBox, QGridLayout,
                               QFileDialog, QHBoxLayout, QInputDialog, QLabel, QLineEdit,
                               QMenu, QMessageBox, QPushButton,
                               QSizePolicy, QSlider, QSpinBox, QStyle, QStyleOptionSlider,
                               QToolButton, QVBoxLayout, QWidget, QWidgetAction)

import engine

from .registry import ParamWidget, register

SEGMENTED_MAX = 3  # choices with this many options or fewer use chips
CHIP_CHARS = 24    # chips whose labels are longer than this in total wrap under the name
LABEL_W = 108      # width of the name column in a settings row
VALUE_W = 48       # width of the value column (sliders)


def _name(spec: dict, fixed: bool = True) -> QLabel:
    name = QLabel(spec.get("label", spec["name"]))
    name.setObjectName("paramName")
    if fixed:
        name.setFixedWidth(LABEL_W)
        name.setWordWrap(True)
    if spec.get("help"):
        name.setToolTip(spec["help"])
    return name


def _header(spec: dict, value_label: QLabel | None = None) -> QHBoxLayout:
    """Name and value on one line, for controls that sit under their name
    (palette, gradient, band ranges). The name's tooltip is the help text."""
    row = QHBoxLayout()
    row.setContentsMargins(0, 0, 0, 0)
    row.setSpacing(6)
    row.addWidget(_name(spec, fixed=False))
    row.addStretch(1)
    if value_label is not None:
        row.addWidget(value_label)
    return row


def _row(spec: dict, *controls, value_label: QLabel | None = None,
         stretch: bool = True) -> QHBoxLayout:
    """A settings row: name | control(s) | value."""
    row = QHBoxLayout()
    row.setContentsMargins(0, 0, 0, 0)
    row.setSpacing(8)
    row.addWidget(_name(spec), 0, Qt.AlignVCenter)
    if not stretch:
        row.addStretch(1)
    for c in controls:
        row.addWidget(c, 1 if stretch else 0)
    if value_label is not None:
        value_label.setFixedWidth(VALUE_W)
        value_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        row.addWidget(value_label)
    return row


def shrink_combo(combo: QComboBox) -> None:
    """Let a dropdown shrink to the sidebar width instead of its longest item."""
    combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
    combo.setMinimumContentsLength(8)
    combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)


def _vbox(widget: QWidget) -> QVBoxLayout:
    lay = QVBoxLayout(widget)
    lay.setContentsMargins(0, 2, 0, 2)
    lay.setSpacing(3)
    return lay


# -- numbers ------------------------------------------------------------------
class JumpSlider(QSlider):
    """A slider whose handle jumps to where the bar is clicked (and can then be
    dragged on in the same press), instead of stepping one page at a time.

    Fine control (D50): click it, then ← → (or ↑ ↓) move one step, Shift + arrow
    ten steps, Home / End jump to the ends. Holding Shift while dragging moves
    the handle ten times slower. The mouse wheel only changes a slider that has
    been clicked, so scrolling the panel never changes a setting."""

    focus_changed = Signal(bool)
    FINE = 10.0

    def __init__(self, *args):
        super().__init__(*args)
        self.setFocusPolicy(Qt.StrongFocus)
        self._fine = None          # (x, value) where a Shift-drag started
        self._dragging = False

    def keyPressEvent(self, e):
        keys = {Qt.Key_Left: -1, Qt.Key_Down: -1, Qt.Key_Right: 1, Qt.Key_Up: 1}
        if e.key() in keys and e.modifiers() & Qt.ShiftModifier:
            self.setValue(self.value() + keys[e.key()] * 10 * self.singleStep())
            return
        super().keyPressEvent(e)

    def wheelEvent(self, e):
        if not self.hasFocus():
            e.ignore()             # let the panel scroll
            return
        super().wheelEvent(e)

    def _mark(self, on: bool) -> None:
        self.setProperty("keys", "true" if on else "false")   # accent handle (theme QSS)
        self.style().unpolish(self)
        self.style().polish(self)
        self.focus_changed.emit(on)

    def focusInEvent(self, e):
        super().focusInEvent(e)
        self._mark(True)

    def focusOutEvent(self, e):
        super().focusOutEvent(e)
        self._mark(False)

    def _span(self) -> int:
        opt = QStyleOptionSlider()
        self.initStyleOption(opt)
        st = self.style()
        handle = st.subControlRect(QStyle.CC_Slider, opt, QStyle.SC_SliderHandle, self)
        groove = st.subControlRect(QStyle.CC_Slider, opt, QStyle.SC_SliderGroove, self)
        return max(1, groove.width() - handle.width())

    def mouseMoveEvent(self, e):
        if self._dragging and e.modifiers() & Qt.ShiftModifier:
            x = e.position().x()
            if self._fine is None:
                self._fine = (x, float(self.value()))
            per_px = (self.maximum() - self.minimum()) / self._span() / self.FINE
            self.setValue(int(round(self._fine[1] + (x - self._fine[0]) * per_px)))
            return
        if self._fine is not None:       # Shift let go: carry on from here
            self._fine = None
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e):
        self._dragging = False
        self._fine = None
        super().mouseReleaseEvent(e)

    def mousePressEvent(self, e):
        self._dragging = e.button() == Qt.LeftButton
        self._fine = None
        if e.button() == Qt.LeftButton and self.orientation() == Qt.Horizontal:
            opt = QStyleOptionSlider()
            self.initStyleOption(opt)
            st = self.style()
            handle = st.subControlRect(QStyle.CC_Slider, opt, QStyle.SC_SliderHandle, self)
            pos = e.position().toPoint()
            if not handle.contains(pos):
                groove = st.subControlRect(QStyle.CC_Slider, opt, QStyle.SC_SliderGroove, self)
                span = max(1, groove.width() - handle.width())
                x = pos.x() - groove.x() - handle.width() // 2
                self.setValue(QStyle.sliderValueFromPosition(
                    self.minimum(), self.maximum(), max(0, min(span, x)), span))
        super().mousePressEvent(e)


class _ValueEdit(QLineEdit):
    """The box a slider's value turns into when clicked: Enter (or clicking
    away) keeps the typed number, Esc cancels."""

    cancelled = Signal()

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_Escape:
            self.cancelled.emit()
            return
        super().keyPressEvent(e)


@register("float")
class SliderWidget(ParamWidget):
    """Slider with the value shown on the header line. Click the value to type
    an exact number; double-click it to reset to the default. The value is
    shown in the accent colour while it differs from the default.

    `display_scale` (UI-only spec key) shows the value multiplied, e.g. 100 to
    show a 0–1 strength as a percentage."""

    def __init__(self, spec, parent=None):
        super().__init__(spec, parent)
        self.vmin, self.vmax = float(spec["min"]), float(spec["max"])
        self.step = float(spec.get("step", 0.01)) or 0.01
        self.is_int = spec["type"] == "int"
        self.n = max(1, int(round((self.vmax - self.vmin) / self.step)))
        self.decimals = 0 if self.step >= 1 else max(0, -int(math.floor(math.log10(self.step))))
        self.scale = float(spec.get("display_scale", 1))
        shown = self.step * self.scale
        self.shown_decimals = 0 if self.is_int or shown >= 1 else \
            max(0, -int(math.floor(math.log10(shown))))
        self.unit = spec.get("unit", "")

        self.value_label = QLabel()
        self.value_label.setObjectName("paramValue")
        self.value_label.setCursor(Qt.IBeamCursor)
        self.value_label.mouseReleaseEvent = self._value_clicked
        self.value_label.mouseDoubleClickEvent = self._value_double_clicked
        self.value_label.setToolTip("Click to type a value · double-click to reset")
        self._double = False
        self.editor = _ValueEdit()
        self.editor.setObjectName("valueEdit")
        self.editor.setFixedWidth(VALUE_W)
        self.editor.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.editor.hide()
        self.editor.editingFinished.connect(self._commit_edit)
        self.editor.cancelled.connect(lambda: self._close_edit())
        lay = _vbox(self)
        self.slider = JumpSlider(Qt.Horizontal)
        self.slider.setRange(0, self.n)
        self.slider.setSingleStep(1)
        self.slider.setPageStep(max(1, self.n // 20))
        self.slider.valueChanged.connect(self._moved)
        keys = "← → one step · Shift + ← → ten · Shift-drag for fine moves"
        self.slider.setToolTip(f"{spec['help']}\n{keys}" if spec.get("help") else keys)
        row = _row(spec, self.slider, value_label=self.value_label)
        row.addWidget(self.editor)
        lay.addLayout(row)
        self.set_value(spec["default"])

    # -- typing a value ------------------------------------------------------
    def _value_clicked(self, e):
        if e.button() == Qt.LeftButton:     # wait: a double-click resets instead
            QTimer.singleShot(QApplication.doubleClickInterval(), self._maybe_edit)

    def _value_double_clicked(self, _e):
        self._double = True
        self._reset()

    def _maybe_edit(self):
        if self._double:
            self._double = False
            return
        self.open_editor()

    def open_editor(self) -> None:
        self.editor.setText(self._fmt(self._value))
        self.value_label.hide()
        self.editor.show()
        self.editor.setFocus(Qt.MouseFocusReason)
        self.editor.selectAll()

    def _close_edit(self) -> None:
        self.editor.blockSignals(True)
        self.editor.hide()
        self.editor.blockSignals(False)
        self.value_label.show()

    def _commit_edit(self) -> None:
        if self.editor.isHidden():
            return
        text = self.editor.text().strip().rstrip(self.unit).strip().replace(",", ".")
        self._close_edit()
        try:
            typed = float(text) / self.scale
        except ValueError:
            return                          # not a number: keep the old value
        pos = max(0, min(self.n, self._to_pos(typed)))
        v = self._to_value(pos)
        if v != self._value:
            self.set_value(v)
            self.changed.emit(self._value)

    def _fmt(self, v) -> str:
        return str(int(v)) if self.is_int else f"{v * self.scale:.{self.shown_decimals}f}"

    def _to_value(self, pos: int):
        v = self.vmin + pos * self.step
        v = min(self.vmax, max(self.vmin, v))
        return int(round(v)) if self.is_int else round(v, self.decimals + 2)

    def _to_pos(self, v) -> int:
        return int(round((float(v) - self.vmin) / self.step))

    def _show(self, v):
        self.value_label.setText(self._fmt(v) + self.unit)
        changed = "true" if v != self.spec["default"] else "false"
        if self.value_label.property("changed") != changed:
            self.value_label.setProperty("changed", changed)
            self.value_label.style().unpolish(self.value_label)
            self.value_label.style().polish(self.value_label)

    def _moved(self, pos):
        v = self._to_value(pos)
        self._value = v
        self._show(v)
        self.changed.emit(v)

    def _reset(self):
        self.set_value(self.spec["default"])
        self.changed.emit(self._value)

    def value(self):
        return self._value

    def set_value(self, value):
        self._value = int(value) if self.is_int else float(value)
        with QSignalBlocker(self.slider):
            self.slider.setValue(self._to_pos(self._value))
        self._show(self._value)


register("int")(SliderWidget)
register("angle")(SliderWidget)


# -- bool ---------------------------------------------------------------------
@register("bool")
class ToggleWidget(ParamWidget):
    def __init__(self, spec, parent=None):
        super().__init__(spec, parent)
        lay = _vbox(self)
        self.box = QCheckBox()
        self.box.setObjectName("toggle")
        self.box.setAccessibleName(spec.get("label", spec["name"]))
        self.box.toggled.connect(lambda b: self.changed.emit(bool(b)))
        row = _row(spec, self.box, stretch=False)
        row.itemAt(0).widget().setFixedWidth(LABEL_W * 2)
        lay.addLayout(row)
        self.set_value(spec["default"])

    def value(self):
        return self.box.isChecked()

    def set_value(self, value):
        with QSignalBlocker(self.box):
            self.box.setChecked(bool(value))


# -- choice -------------------------------------------------------------------
@register("choice")
class ChoiceWidget(ParamWidget):
    """Segmented buttons for up to 3 options, otherwise a dropdown."""

    def __init__(self, spec, parent=None):
        super().__init__(spec, parent)
        self.options = [o["value"] for o in spec["options"]]
        labels = [o["label"] for o in spec["options"]]
        lay = _vbox(self)
        self.combo = None
        self.group = None
        if len(self.options) <= SEGMENTED_MAX:
            chips = QWidget()
            row = QHBoxLayout(chips)
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(0)
            self.group = QButtonGroup(self)
            self.group.setExclusive(True)
            for i, text in enumerate(labels):
                b = QPushButton(text)
                b.setCheckable(True)
                b.setObjectName("segment")
                b.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
                b.setMinimumWidth(20)
                b.setToolTip(text)
                self.group.addButton(b, i)
                row.addWidget(b)
            row.addStretch(1)
            self.group.idClicked.connect(lambda i: self.changed.emit(self.options[i]))
            if sum(len(t) for t in labels) > CHIP_CHARS:     # long: chips under the name
                lay.addLayout(_header(spec))
                lay.addWidget(chips)
            else:
                lay.addLayout(_row(spec, chips))
        else:
            self.combo = QComboBox()
            shrink_combo(self.combo)
            self.combo.addItems(labels)
            self.combo.currentIndexChanged.connect(
                lambda i: self.changed.emit(self.options[i]) if i >= 0 else None)
            lay.addLayout(_row(spec, self.combo))
        self.set_value(spec["default"])

    def set_options(self, spec) -> None:
        """New option list (a dropdown only: the library got a saved item)."""
        if self.combo is None:
            return
        cur = self.value()
        self.options = [o["value"] for o in spec["options"]]
        with QSignalBlocker(self.combo):
            self.combo.clear()
            self.combo.addItems([o["label"] for o in spec["options"]])
        self.set_value(cur)

    def value(self):
        if self.combo is not None:
            return self.options[self.combo.currentIndex()]
        return self.options[max(0, self.group.checkedId())]

    def set_value(self, value):
        i = self.options.index(value) if value in self.options else 0
        if self.combo is not None:
            with QSignalBlocker(self.combo):
                self.combo.setCurrentIndex(i)
        else:
            self.group.button(i).setChecked(True)


# -- colors -------------------------------------------------------------------
class Swatch(QToolButton):
    def __init__(self, color: str, size: int = 22, parent=None):
        super().__init__(parent)
        self.setFixedSize(size, size)
        self.setObjectName("swatch")
        self.set_color(color)

    def set_color(self, color: str):
        self.color = color
        self.setStyleSheet(f"QToolButton {{ background: {color}; }}")
        self.setToolTip(color)


def _pick(initial: str, parent) -> str | None:
    c = QColorDialog.getColor(QColor(initial), parent, "Pick a color")
    return c.name() if c.isValid() else None


@register("color")
class ColorWidget(ParamWidget):
    def __init__(self, spec, parent=None):
        super().__init__(spec, parent)
        self.hex = QLabel()
        self.hex.setObjectName("paramValue")
        lay = _vbox(self)
        self.swatch = Swatch(spec["default"], 26)
        self.swatch.clicked.connect(self._edit)
        row = _row(spec, self.swatch, stretch=False)
        row.insertStretch(2, 0)
        row.addWidget(self.hex)
        lay.addLayout(row)
        self.set_value(spec["default"])

    def _edit(self):
        c = _pick(self._value, self)
        if c and c != self._value:
            self.set_value(c)
            self.changed.emit(c)

    def value(self):
        return self._value

    def set_value(self, value):
        self._value = str(value)
        self.swatch.set_color(self._value)
        self.hex.setText(self._value)




# -- stepper and text -----------------------------------------------------------
class Stepper(QWidget):
    """− N + for small whole numbers (the number can also be typed)."""

    value_changed = Signal(int)

    def __init__(self, lo: int, hi: int, value: int, parent=None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        self.minus = QToolButton()
        self.minus.setText("−")
        self.minus.setObjectName("stepButton")
        self.plus = QToolButton()
        self.plus.setText("+")
        self.plus.setObjectName("stepButton")
        self.spin = QSpinBox()
        self.spin.setObjectName("stepValue")
        self.spin.setButtonSymbols(QSpinBox.NoButtons)
        self.spin.setAlignment(Qt.AlignCenter)
        self.spin.setRange(lo, hi)
        self.spin.setFixedWidth(40)
        self.spin.setValue(value)
        self.minus.clicked.connect(lambda: self.spin.setValue(self.spin.value() - 1))
        self.plus.clicked.connect(lambda: self.spin.setValue(self.spin.value() + 1))
        self.spin.valueChanged.connect(self._changed)
        for w in (self.minus, self.spin, self.plus):
            lay.addWidget(w)
        self._buttons()

    def _changed(self, v):
        self._buttons()
        self.value_changed.emit(int(v))

    def _buttons(self):
        self.minus.setEnabled(self.spin.value() > self.spin.minimum())
        self.plus.setEnabled(self.spin.value() < self.spin.maximum())

    def value(self) -> int:
        return self.spin.value()

    def set_value(self, v: int) -> None:
        with QSignalBlocker(self.spin):
            self.spin.setValue(int(v))
        self._buttons()

    def set_range(self, lo: int, hi: int) -> None:
        with QSignalBlocker(self.spin):
            self.spin.setRange(lo, hi)
        self._buttons()


@register("int:stepper")
class StepperWidget(ParamWidget):
    """Int param shown as a stepper on its header line (counts, bits)."""

    def __init__(self, spec, parent=None):
        super().__init__(spec, parent)
        lay = _vbox(self)
        self.stepper = Stepper(int(spec["min"]), int(spec["max"]), int(spec["default"]))
        self.stepper.value_changed.connect(self.changed.emit)
        lay.addLayout(_row(spec, self.stepper, stretch=False))

    def value(self):
        return self.stepper.value()

    def set_value(self, value):
        self.stepper.set_value(int(value))


@register("text")
class TextWidget(ParamWidget):
    """One line of text; applied when Enter is pressed or the field loses focus."""

    def __init__(self, spec, parent=None):
        super().__init__(spec, parent)
        lay = _vbox(self)
        self.edit = QLineEdit()
        self.edit.setMaxLength(int(spec.get("max_length", 200)))
        self.edit.editingFinished.connect(self._done)
        self.field = QWidget()
        fl = QHBoxLayout(self.field)
        fl.setContentsMargins(0, 0, 0, 0)
        fl.setSpacing(4)
        fl.addWidget(self.edit, 1)
        if spec.get("picker"):
            f = self.edit.font()                 # the theme font lacks Indic letters
            f.setFamilies([f.family(), PICKER_FONT])
            self.edit.setFont(f)
            self.edit.setStyleSheet(f"font-family: '{f.family()}', '{PICKER_FONT}';")
            fl.addWidget(self._picker_button(spec["picker"]))
        lay.addLayout(_row(spec, self.field))
        self._value = ""
        self.set_value(spec["default"])

    # -- character picker (param spec "picker": [[group label, [chars]], ...]) --
    def _picker_button(self, groups) -> QToolButton:
        first = next((c for _, items in groups for c in items if c.strip()), "…")
        btn = QToolButton()
        btn.setObjectName("smallButton")
        btn.setText(first)
        btn.setStyleSheet(f"QToolButton {{ font-family: '{PICKER_FONT}'; font-size: 13px;"
                          " padding: 2px 10px; }"
                          " QToolButton::menu-indicator { image: none; width: 0; }")
        btn.setToolTip("Pick characters")
        btn.setPopupMode(QToolButton.InstantPopup)
        menu = QMenu(btn)
        act = QWidgetAction(menu)
        self.grid = _CharGrid(groups, self._insert, self._backspace,
                              lambda: (self.edit.text(), self.edit.cursorPosition()))
        act.setDefaultWidget(self.grid)
        menu.addAction(act)
        menu.aboutToShow.connect(self.grid.refresh)   # the popup covers the field: echo it
        btn.setMenu(menu)
        self.picker = btn
        return btn

    def _insert(self, text: str):
        self.edit.insert(text)
        self._done()

    def _backspace(self):
        self.edit.backspace()
        self._done()

    def _done(self):
        if self.edit.text() != self._value:
            self._value = self.edit.text()
            self.changed.emit(self._value)

    def value(self):
        return self._value

    def set_value(self, value):
        self._value = str(value)
        with QSignalBlocker(self.edit):
            self.edit.setText(self._value)


PICKER_FONT = "Nirmala UI"   # Windows' font for Indic scripts (the theme fonts lack them)
_MARKS = set("ािीुूृेैोौ्ंँः़")   # combining signs, shown on a dotted circle


class _CharGrid(QWidget):
    """Clickable characters in labelled groups, plus a delete key; lets a user
    type a script they have no keyboard for. The popup sits over the text
    field, so a line at the top shows the text being typed, with the cursor."""

    COLS = 11
    CARET = "│"

    def __init__(self, groups, on_pick, on_back, get_state=None, parent=None):
        super().__init__(parent)
        self._get_state = get_state
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(4)
        self.echo = QLabel()
        self.echo.setObjectName("pickerEcho")
        self.echo.setWordWrap(True)
        self.echo.setMinimumHeight(40)
        self.echo.setTextFormat(Qt.PlainText)
        self.echo.setStyleSheet(f"font-family: '{PICKER_FONT}'; font-size: 18px; padding: 6px 10px;"
                                " border: 1px solid palette(mid); border-radius: 8px;")
        self.echo.setVisible(get_state is not None)
        lay.addWidget(self.echo)

        def pick(c):
            on_pick(c)
            self.refresh()

        def delete():
            on_back()
            self.refresh()
        for label, items in groups:
            head = QLabel(label)
            head.setObjectName("paramName")
            lay.addWidget(head)
            grid = QGridLayout()
            grid.setSpacing(2)
            for i, ch in enumerate(items):
                b = QToolButton()
                b.setObjectName("smallButton")
                b.setStyleSheet(f"font-family: '{PICKER_FONT}'; font-size: 16px; padding: 0;"
                                " border-radius: 8px;")
                b.setFixedSize(34, 34)
                b.setText("␣" if ch == " " else ("◌" + ch if ch in _MARKS else ch))
                b.setToolTip("space" if ch == " " else ch)
                b.clicked.connect(lambda _=False, c=ch: pick(c))
                grid.addWidget(b, i // self.COLS, i % self.COLS)
            lay.addLayout(grid)
        back = QToolButton()
        back.setObjectName("smallButton")
        back.setText("⌫ Delete")
        back.setToolTip("Delete the character before the cursor")
        back.clicked.connect(lambda: delete())
        lay.addWidget(back, 0, Qt.AlignRight)
        self.refresh()

    def refresh(self) -> None:
        """Show the field's text with a caret where the next letter goes."""
        if self._get_state is None:
            return
        text, pos = self._get_state()
        self.echo.setText(text[:pos] + self.CARET + text[pos:])


@register("text:file")
class FileTextWidget(TextWidget):
    """Text field with a … button that fills in an image file's path (the text
    can also be typed: characters, or a path)."""

    FILTER = "Images (*.png *.jpg *.jpeg *.webp *.bmp *.gif *.tif *.tiff);;All files (*)"

    def __init__(self, spec, parent=None):
        super().__init__(spec, parent)
        self.browse = QToolButton()
        self.browse.setText("…")
        self.browse.setObjectName("smallButton")
        self.browse.setToolTip("Pick an image file")
        self.browse.clicked.connect(self._browse)
        self.field.layout().addWidget(self.browse)

    def _browse(self):
        path, _ = QFileDialog.getOpenFileName(self, "Pick a shape image", "", self.FILTER)
        if path:
            self.edit.setText(path)
            self._done()


# -- splits (band ranges) ---------------------------------------------------------
class RangeBar(QWidget):
    """A light-to-dark bar split into numbered parts by draggable handles.
    `moved` fires while dragging, `reset` on double-click."""

    moved = Signal()
    reset = Signal()
    HANDLE = 7

    def __init__(self, min_gap: float = 1.0, parent=None):
        super().__init__(parent)
        self.cuts: list[float] = []
        self.colors: list[str] | None = None     # a color per part (else a tone ramp)
        self.labels: list[str] | None = None     # text per part (else its number)
        self.min_gap = float(min_gap)
        self.drag = -1
        self.setMinimumHeight(30)
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def _bar(self) -> QRectF:
        return QRectF(self.HANDLE, 2, max(1, self.width() - 2 * self.HANDLE), self.height() - 10)

    def _x(self, v: float) -> float:
        b = self._bar()
        return b.left() + b.width() * v / 100.0

    def _v(self, x: float) -> float:
        b = self._bar()
        return (x - b.left()) / b.width() * 100.0

    def paintEvent(self, _e):
        from PySide6.QtGui import QLinearGradient

        from .. import theme
        qp = QPainter(self)
        qp.setRenderHint(QPainter.Antialiasing)
        b = self._bar()
        edges = [0.0] + self.cuts + [100.0]
        qp.setPen(QPen(theme.color("line2"), 1))
        if self.colors and len(self.colors) == len(edges) - 1:
            qp.setBrush(Qt.NoBrush)
            for i, col in enumerate(self.colors):
                r = QRectF(self._x(edges[i]), b.top(), self._x(edges[i + 1]) - self._x(edges[i]),
                           b.height())
                qp.fillRect(r, QColor(col))
            qp.drawRoundedRect(b, 3, 3)
        else:
            g = QLinearGradient(b.topLeft(), b.topRight())
            g.setColorAt(0, QColor("#f4f4f4"))
            g.setColorAt(1, QColor("#161616"))
            qp.setBrush(g)
            qp.drawRoundedRect(b, 3, 3)
        for i in range(len(edges) - 1):
            r = QRectF(self._x(edges[i]), b.top(), self._x(edges[i + 1]) - self._x(edges[i]),
                       b.height())
            if self.colors and len(self.colors) == len(edges) - 1:
                light = QColor(self.colors[i]).lightnessF() > 0.55
            else:
                light = (edges[i] + edges[i + 1]) / 2 < 50
            qp.setPen(QColor("#111111") if light else QColor("#f0f0f0"))
            text = self.labels[i] if self.labels and i < len(self.labels) else str(i + 1)
            text = qp.fontMetrics().elidedText(text, Qt.ElideRight, int(r.width()) - 2)
            qp.drawText(r, Qt.AlignCenter, text)
        for i, c in enumerate(self.cuts):
            x = self._x(c)
            qp.setPen(QPen(theme.color("text") if i == self.drag else theme.color("accent"), 2))
            qp.drawLine(QPointF(x, b.top()), QPointF(x, b.bottom()))
            qp.setBrush(qp.pen().color())
            qp.drawPolygon(QPolygonF([QPointF(x, b.bottom()), QPointF(x - 5, b.bottom() + 7),
                                      QPointF(x + 5, b.bottom() + 7)]))
        qp.end()

    def _nearest(self, x: float) -> int:
        best, dist = -1, 9.0
        for i, c in enumerate(self.cuts):
            d = abs(self._x(c) - x)
            if d < dist:
                best, dist = i, d
        return best

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton and self.cuts:
            self.drag = self._nearest(e.position().x())
            self.update()

    def mouseMoveEvent(self, e):
        x = e.position().x()
        if self.drag < 0:
            self.setCursor(Qt.SizeHorCursor if self._nearest(x) >= 0 else Qt.ArrowCursor)
            return
        i = self.drag
        lo = (self.cuts[i - 1] if i > 0 else 0.0) + self.min_gap
        hi = (self.cuts[i + 1] if i + 1 < len(self.cuts) else 100.0) - self.min_gap
        v = round(min(hi, max(lo, self._v(x))), 1)
        if v != self.cuts[i]:
            self.cuts[i] = v
            self.update()
            self.moved.emit()

    def mouseReleaseEvent(self, _e):
        self.drag = -1
        self.update()

    def mouseDoubleClickEvent(self, _e):
        self.reset.emit()


@register("splits")
class SplitsWidget(ParamWidget):
    """Band ranges: drag the handles between the numbered parts; double-click
    to split evenly. The number of parts follows the spec's `count_param`
    (the panel calls `set_part_count`)."""

    def __init__(self, spec, parent=None):
        super().__init__(spec, parent)
        self.value_label = QLabel()
        self.value_label.setObjectName("paramValue")
        lay = _vbox(self)
        lay.addLayout(_header(spec, self.value_label))
        self.bar = RangeBar(spec.get("min_gap", 1.0))
        self.bar.moved.connect(self._moved)
        self.bar.reset.connect(self._reset)
        lay.addWidget(self.bar)
        self._raw: list = []
        self.spacing = spec.get("spacing", "even")
        self.parts = len(spec["default"]) + 1
        self.set_value(spec["default"])

    def _show(self):
        self.value_label.setText(" · ".join(f"{c:g}" for c in self.bar.cuts) + "%")
        self.bar.update()

    def _moved(self):
        self._raw = list(self.bar.cuts)
        self._show()
        self.changed.emit(self.value())

    def _reset(self):
        self.bar.cuts = engine.split_cuts([], self.parts, self.spacing)
        self._moved()

    def set_part_count(self, n: int) -> None:
        n = int(n)
        if n != self.parts:
            self.parts = n
            self.set_value(self._raw)

    def value(self):
        return list(self.bar.cuts)

    def set_value(self, value):
        self._raw = list(value)
        self.bar.cuts = engine.split_cuts(self._raw, self.parts, self.spacing)
        self._show()

    def set_colors(self, colors) -> None:
        """Paint each part in its color (a palette's color ranges)."""
        self.bar.colors = list(colors) if colors else None
        self.bar.update()

    def set_labels(self, labels) -> None:
        """Text on each part (e.g. the shape a band draws)."""
        self.bar.labels = list(labels) if labels else None
        self.bar.update()


def _ask_name(parent, what: str) -> str | None:
    name, ok = QInputDialog.getText(parent, f"Save {what}", f"Name for this {what}:")
    name = name.strip()
    return name if ok and name else None


# -- palette --------------------------------------------------------------------
@register("palette")
class PaletteWidget(ParamWidget):
    """Swatch grid: click a swatch to edit it, right-click to remove it, + to add.
    The − N + stepper sets how many colors (fewer keeps the most distinct ones,
    more adds blends). Save… adds the palette to the user's library."""

    PER_ROW = 8
    saved = Signal(str)

    def __init__(self, spec, parent=None):
        super().__init__(spec, parent)
        self.min_colors = int(spec.get("min_colors", 2))
        self.max_colors = int(spec.get("max_colors", 256))
        self.library = bool(spec.get("custom_of"))
        lay = _vbox(self)
        self.count = QLabel()
        self.count.setObjectName("paramValue")
        head = _header(spec, self.count)
        self.stepper = None
        if self.min_colors >= 2:
            self.count.hide()
            self.stepper = Stepper(self.min_colors, min(self.max_colors, 64), 2)
            self.stepper.setToolTip("How many colors")
            self.stepper.value_changed.connect(self._resize)
            head.addWidget(self.stepper)
        lay.addLayout(head)
        self.grid_host = QWidget()
        self.grid = QGridLayout(self.grid_host)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setSpacing(4)
        lay.addWidget(self.grid_host)
        if self.library:
            row = QHBoxLayout()
            row.addStretch(1)
            files = QToolButton()
            files.setText("File")
            files.setObjectName("smallButton")
            files.setToolTip("Import or export a palette file (.hex, .gpl, .txt, PNG strip)")
            files.setPopupMode(QToolButton.InstantPopup)
            menu = QMenu(files)
            menu.addAction("Import palette file…", self._import)
            menu.addAction("Export palette file…", self._export)
            files.setMenu(menu)
            row.addWidget(files)
            save = QToolButton()
            save.setText("Save to library…")
            save.setObjectName("smallButton")
            save.clicked.connect(self._save)
            row.addWidget(save)
            lay.addLayout(row)
        self._value: list[str] = []
        self._base: list[str] = []
        self.set_value(spec["default"])

    def _rebuild(self):
        while self.grid.count():
            w = self.grid.takeAt(0).widget()
            if w is not None:
                w.hide()
                w.deleteLater()
        for i, c in enumerate(self._value):
            sw = Swatch(c)
            sw.clicked.connect(lambda _=False, i=i: self._edit(i))
            sw.setContextMenuPolicy(Qt.CustomContextMenu)
            sw.customContextMenuRequested.connect(lambda _p, i=i: self._remove(i))
            sw.setToolTip(f"{c}  (click to edit, right-click to remove)")
            self.grid.addWidget(sw, i // self.PER_ROW, i % self.PER_ROW)
        if len(self._value) < self.max_colors:
            add = QToolButton()
            add.setText("+")
            add.setFixedSize(22, 22)
            add.setToolTip("Add a color")
            add.clicked.connect(self._add)
            n = len(self._value)
            self.grid.addWidget(add, n // self.PER_ROW, n % self.PER_ROW)
        self.count.setText(f"{len(self._value)} colors")
        if self.stepper is not None:
            self.stepper.set_value(len(self._value))

    def _emit(self, rebase=True):
        if rebase:
            self._base = list(self._value)
        self._rebuild()
        self.changed.emit(list(self._value))

    def _resize(self, n):
        if n != len(self._value) and self._base:
            self._value = engine.resample_palette(self._base, n)
            self._emit(rebase=False)

    def _edit(self, i):
        c = _pick(self._value[i], self)
        if c:
            self._value[i] = c
            self._emit()

    def _remove(self, i):
        if len(self._value) > self.min_colors:
            del self._value[i]
            self._emit()

    def _add(self):
        c = _pick(self._value[-1] if self._value else "#808080", self)
        if c:
            self._value.append(c)
            self._emit()

    def _import(self, path: str | None = None):
        """Read a palette file (.hex, .gpl, .txt or a PNG strip) into the swatches."""
        if path is None:
            path, _ = QFileDialog.getOpenFileName(
                self, "Import palette", "",
                "Palette files (*.hex *.gpl *.txt *.png);;All files (*)")
        if not path:
            return
        try:
            _name, colors = engine.read_palette(path)
        except (engine.PaletteFileError, engine.ImageLoadError) as e:
            QMessageBox.warning(self, "Could not import palette", str(e))
            return
        if len(colors) < self.min_colors:
            colors = colors + ["#ffffff"] * (self.min_colors - len(colors))
        self._value = colors[: self.max_colors]
        self._emit()

    def _export(self, path: str | None = None):
        if path is None:
            path, _ = QFileDialog.getSaveFileName(
                self, "Export palette", "palette.gpl",
                "GIMP palette (*.gpl);;Hex list (*.hex);;PNG strip (*.png)")
        if not path:
            return
        try:
            engine.write_palette(path, self._value)
        except (OSError, engine.PaletteFileError, engine.ImageSaveError) as e:
            QMessageBox.warning(self, "Could not export palette", str(e))

    def _save(self):
        name = _ask_name(self, "palette")
        if name:
            self.saved.emit(engine.save_palette(name, self._value))

    def value(self):
        return list(self._value)

    def set_value(self, value):
        value = [str(c) for c in value]
        if value == self._value:
            return
        self._value = value
        self._base = list(value)
        self._rebuild()


# -- gradient -------------------------------------------------------------------
def _full_stop(s) -> list:
    return [float(s[0]), str(s[1]), float(s[2]) if len(s) > 2 else 0.5]


def _out_stop(s) -> list:
    pos, col, mid = round(s[0], 4), s[1], round(s[2], 4)
    return [pos, col] if abs(mid - 0.5) < 1e-4 else [pos, col, mid]


class GradientEditor(QWidget):
    """An image-editor style gradient bar. Color stops sit below the bar: drag
    to move, click to select, double-click to recolor, right-click to remove,
    click an empty spot below the bar to add one. The small diamonds above the
    bar are midpoints: drag one to change how much room each of the two colors
    beside it gets."""

    edited = Signal()
    selected = Signal(int)
    recolor = Signal(int)

    M, MID_H, BAR_H, STOP_H = 8, 11, 22, 15

    def __init__(self, parent=None):
        super().__init__(parent)
        self.stops: list[list] = [[0.0, "#000000", 0.5], [1.0, "#ffffff", 0.5]]
        self.sel = 0
        self.samples = 0                    # >0: tick marks where the N colors are taken
        self._drag = None                   # ("stop", stop list) | ("mid", index)
        self._img = None
        self.setFixedHeight(self.MID_H + self.BAR_H + self.STOP_H + 2)
        self.setMinimumWidth(120)
        self.setCursor(Qt.PointingHandCursor)

    # geometry -------------------------------------------------------------
    def _span(self) -> float:
        return max(1.0, self.width() - 2 * self.M)

    def _x(self, t: float) -> float:
        return self.M + t * self._span()

    def _t(self, x: float) -> float:
        return min(1.0, max(0.0, (x - self.M) / self._span()))

    def _mid_x(self, i: int) -> float:
        a, b = self.stops[i][0], self.stops[i + 1][0]
        return self._x(a + self.stops[i][2] * (b - a))

    def set_stops(self, stops) -> None:
        self.stops = sorted((_full_stop(s) for s in stops), key=lambda s: s[0])
        self.sel = min(self.sel, len(self.stops) - 1)
        self._img = None
        self.update()

    def changed_stops(self) -> None:
        self._img = None
        self.update()
        self.edited.emit()

    def resizeEvent(self, e):
        self._img = None
        super().resizeEvent(e)

    # painting -------------------------------------------------------------
    def _bar_image(self) -> QImage:
        w = int(self._span())
        if self._img is None or self._img.width() != w:
            lut = engine.gradient_lut(self.stops, max(2, w))
            rgb = np.ascontiguousarray((np.clip(lut, 0, 1) * 255 + 0.5).astype(np.uint8)[None])
            self._img = QImage(rgb.data, rgb.shape[1], 1, rgb.shape[1] * 3,
                               QImage.Format_RGB888).copy()
        return self._img

    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        bar = QRectF(self.M, self.MID_H, self._span(), self.BAR_H)
        p.drawImage(bar, self._bar_image())
        p.setPen(QPen(QColor("#555866"), 1))
        p.setBrush(Qt.NoBrush)
        p.drawRect(bar)
        if self.samples > 1:                # where the N colors come from
            p.setPen(QPen(QColor(255, 255, 255, 150), 1))
            for k in range(self.samples):
                x = self._x(k / (self.samples - 1))
                p.drawLine(QPointF(x, bar.bottom() - 4), QPointF(x, bar.bottom()))
        # midpoints
        for i in range(len(self.stops) - 1):
            x, y = self._mid_x(i), self.MID_H / 2.0
            near = self.sel in (i, i + 1)
            p.setPen(QPen(QColor("#e8e9ee" if near else "#8a8d98"), 1))
            p.setBrush(QColor("#e8e9ee") if near else Qt.NoBrush)
            r = 3.5
            p.drawPolygon(QPolygonF([QPointF(x, y - r), QPointF(x + r, y), QPointF(x, y + r),
                                     QPointF(x - r, y)]))
        # stops: a little house under the bar, filled with the stop's color
        top = self.MID_H + self.BAR_H
        for i, (pos, col, _m) in enumerate(self.stops):
            x = self._x(pos)
            on = i == self.sel
            p.setPen(QPen(QColor("#ffffff" if on else "#8a8d98"), 2 if on else 1))
            p.setBrush(QColor(col))
            p.drawPolygon(QPolygonF([QPointF(x, top + 1), QPointF(x + 6, top + 6),
                                     QPointF(x + 6, top + self.STOP_H),
                                     QPointF(x - 6, top + self.STOP_H),
                                     QPointF(x - 6, top + 6)]))

    # mouse ---------------------------------------------------------------
    def _stop_at(self, x: float) -> int | None:
        best, dist = None, 7.0
        for i, s in enumerate(self.stops):
            d = abs(self._x(s[0]) - x)
            if d <= dist:
                best, dist = i, d
        return best

    def _mid_at(self, x: float) -> int | None:
        best, dist = None, 7.0
        for i in range(len(self.stops) - 1):
            d = abs(self._mid_x(i) - x)
            if d <= dist:
                best, dist = i, d
        return best

    def _select(self, i: int) -> None:
        self.sel = i
        self.update()
        self.selected.emit(i)

    def mousePressEvent(self, e):
        x, y = e.position().x(), e.position().y()
        if y < self.MID_H + 1:
            i = self._mid_at(x)
            if i is not None and e.button() == Qt.LeftButton:
                self._drag = ("mid", i)
                self._select(i)
            return
        i = self._stop_at(x) if y >= self.MID_H else None
        if e.button() == Qt.RightButton:
            if i is not None:
                self._select(i)
                self.remove_selected()
            return
        if e.button() != Qt.LeftButton:
            return
        if i is None and y >= self.MID_H + self.BAR_H:          # empty spot: new stop
            t = self._t(x)
            lut = engine.gradient_lut(self.stops, 1001)[int(round(t * 1000))]
            col = "#%02x%02x%02x" % tuple(int(round(c * 255)) for c in np.clip(lut, 0, 1))
            self.stops.append([t, col, 0.5])
            self.stops.sort(key=lambda s: s[0])
            i = next(k for k, s in enumerate(self.stops) if s[0] == t and s[1] == col)
            self._select(i)
            self.changed_stops()
        if i is not None:
            self._select(i)
            self._drag = ("stop", self.stops[i])

    def mouseMoveEvent(self, e):
        if self._drag is None:
            return
        x = e.position().x()
        kind, ref = self._drag
        if kind == "mid":
            a, b = self.stops[ref][0], self.stops[ref + 1][0]
            if b - a > 1e-6:
                self.stops[ref][2] = min(0.95, max(0.05, (self._t(x) - a) / (b - a)))
                self.changed_stops()
        else:
            ref[0] = round(self._t(x), 4)
            self.stops.sort(key=lambda s: s[0])
            self.sel = next(k for k, s in enumerate(self.stops) if s is ref)
            self.selected.emit(self.sel)
            self.changed_stops()

    def mouseReleaseEvent(self, _e):
        self._drag = None

    def mouseDoubleClickEvent(self, e):
        i = self._stop_at(e.position().x())
        if i is not None and e.position().y() >= self.MID_H:
            self._select(i)
            self.recolor.emit(i)

    # actions ---------------------------------------------------------------
    def remove_selected(self) -> None:
        if len(self.stops) > 2:
            del self.stops[self.sel]
            self.sel = min(self.sel, len(self.stops) - 1)
            self.selected.emit(self.sel)
            self.changed_stops()

    def add_stop(self) -> None:
        """New stop halfway between the selected stop and its right neighbour
        (or left, for the last stop)."""
        i = self.sel if self.sel < len(self.stops) - 1 else self.sel - 1
        a, b = self.stops[i][0], self.stops[i + 1][0]
        t = a + self.stops[i][2] * (b - a)
        lut = engine.gradient_lut(self.stops, 1001)[int(round(t * 1000))]
        col = "#%02x%02x%02x" % tuple(int(round(c * 255)) for c in np.clip(lut, 0, 1))
        self.stops[i][2] = 0.5
        self.stops.insert(i + 1, [round(t, 4), col, 0.5])
        self._select(i + 1)
        self.changed_stops()


@register("gradient")
class GradientWidget(ParamWidget):
    """Gradient editor plus a row for the selected stop (color, location) and
    Add / Remove / Reverse / Save buttons."""

    saved = Signal(str)

    def __init__(self, spec, parent=None):
        super().__init__(spec, parent)
        lay = _vbox(self)
        lay.addLayout(_header(spec))
        self.editor = GradientEditor()
        self.editor.edited.connect(self._edited)
        self.editor.selected.connect(lambda _i: self._sync_row())
        self.editor.recolor.connect(self._recolor)
        lay.addWidget(self.editor)

        row = QHBoxLayout()
        row.setSpacing(4)
        self.swatch = Swatch("#000000", 20)
        self.swatch.setToolTip("Color of the selected stop (click to change)")
        self.swatch.clicked.connect(lambda: self._recolor(self.editor.sel))
        row.addWidget(self.swatch)
        self.loc = QSpinBox()
        self.loc.setRange(0, 100)
        self.loc.setButtonSymbols(QSpinBox.NoButtons)
        self.loc.setAlignment(Qt.AlignCenter)
        self.loc.setSuffix("%")
        self.loc.setToolTip("Location of the selected stop")
        self.loc.setFixedWidth(50)
        self.loc.valueChanged.connect(self._move_selected)
        row.addWidget(self.loc)
        row.addStretch(1)
        for text, tip, fn in (("+", "Add a stop", self.editor.add_stop),
                              ("−", "Remove the selected stop", self.editor.remove_selected),
                              ("⇄", "Reverse the gradient", self._reverse)):
            b = QToolButton()
            b.setText(text)
            b.setObjectName("stepButton")
            b.setToolTip(tip)
            b.clicked.connect(fn)
            row.addWidget(b)
        if spec.get("custom_of"):
            save = QToolButton()
            save.setText("Save…")
            save.setObjectName("smallButton")
            save.setToolTip("Save this gradient to your library")
            save.clicked.connect(self._save)
            row.addWidget(save)
        lay.addLayout(row)
        self._value: list = []
        self.set_value(spec["default"])

    def _sync_row(self):
        s = self.editor.stops[self.editor.sel]
        self.swatch.set_color(s[1])
        with QSignalBlocker(self.loc):
            self.loc.setValue(int(round(s[0] * 100)))

    def _edited(self):
        self._value = [_out_stop(s) for s in self.editor.stops]
        self._sync_row()
        self.changed.emit(self.value())

    def _recolor(self, i):
        c = _pick(self.editor.stops[i][1], self)
        if c:
            self.editor.stops[i][1] = c
            self.editor.changed_stops()

    def _move_selected(self, v):
        ref = self.editor.stops[self.editor.sel]
        ref[0] = v / 100.0
        self.editor.stops.sort(key=lambda s: s[0])
        self.editor.sel = next(k for k, s in enumerate(self.editor.stops) if s is ref)
        self.editor.changed_stops()

    def _reverse(self):
        self.editor.set_stops(engine.reverse_gradient(self.editor.stops))
        self.editor.changed_stops()

    def _save(self):
        name = _ask_name(self, "gradient")
        if name:
            self.saved.emit(engine.save_gradient(name, self.value()))

    def set_sample_count(self, n: int) -> None:
        """Show where the N colors are sampled along the bar."""
        if n != self.editor.samples:
            self.editor.samples = int(n)
            self.editor.update()

    def value(self):
        return [list(s) for s in self._value]

    def set_value(self, value):
        stops = [_out_stop(_full_stop(s)) for s in value]
        if stops == self._value:
            return
        self._value = stops
        self.editor.set_stops(stops)
        self._sync_row()
