"""The right-hand column (Phase 16, D50): a row of shortcut buttons, then "Effect layers":
a Source card (tone, before every layer) and one folder-style card per layer.

A layer card has a tab with the effect's name, a header in the effect family's
colour (drag grip, blend summary, "moving" chip when animated, show / hide,
duplicate, remove, open / close) and, when open, every setting of the layer:
the effect picker, the effect's own settings and its Blend section. Several
cards can be open at once. Drag a card by its grip, or use its up / down
arrows, to reorder.

Nothing here is effect-specific: the cards are built from the engine's
schemas (ParamPanel and the param widget registry), so a new effect needs no
UI code.
"""
from __future__ import annotations

from PySide6.QtCore import QEvent, QMimeData, QObject, QPoint, QRectF, QSignalBlocker, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QDrag, QFont, QFontMetrics, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (QAbstractButton, QApplication, QFrame, QGraphicsOpacityEffect, QGridLayout,
                               QHBoxLayout,
                               QLabel, QMenu, QScrollArea, QSizePolicy, QToolButton, QVBoxLayout,
                               QWidget)

import engine

from . import icons, theme
from .method_picker import ROLE_ID, MethodCombo, method_model
from .param_panel import CollapsibleSection, ParamPanel
from .stack_model import SOURCE_ID, StackModel
from .widgets.params import ChoiceWidget, SliderWidget, Swatch

PANEL_WIDTH = 436
MIME = "application/x-e2-layer"
_BLEND = dict(engine.blend_modes())


# -- small parts --------------------------------------------------------------------------
class Tile(QAbstractButton):
    """A compact shortcut button in neutral colours (effect-family colours are
    kept for the effects themselves): icon, label and, for a button that opens
    a menu, a ▾ on the right."""

    PAD, ICON, GAP, ARROW = 7, 14, 4, 8

    def __init__(self, text: str, icon_name: str, menu: bool = False, parent=None):
        super().__init__(parent)
        self.setText(text)
        self.icon_name = icon_name
        self.menu = menu
        self.setCursor(Qt.PointingHandCursor)
        self.setFixedHeight(36)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setMinimumWidth(self.sizeHint().width())

    def _font(self) -> QFont:
        f = QFont(self.font())
        f.setWeight(QFont.Medium)
        return f

    def sizeHint(self):
        w = self.PAD * 2 + self.ICON + self.GAP + \
            QFontMetrics(self._font()).horizontalAdvance(self.text()) + 2
        if self.menu:
            w += 4 + self.ARROW
        return QSize(w, 36)

    def paintEvent(self, _e):
        t = theme.current()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        bg = theme.QColor(t["card"])
        if self.isDown():
            bg = theme.QColor(t["line"])
        border = t["accent"] if self.property("kbfocus") == "true" else \
            t["muted"] if self.underMouse() else t["line2"]
        p.setPen(QPen(theme.QColor(border), 1))
        p.setBrush(bg)
        p.drawRoundedRect(r, 10, 10)
        fg = theme.QColor(t["text"] if self.isEnabled() else t["muted"])
        y = (self.height() - self.ICON) // 2
        p.drawPixmap(self.PAD, y, icons.pixmap(self.icon_name, fg, self.ICON))
        p.setFont(self._font())
        p.setPen(fg)
        x = self.PAD + self.ICON + self.GAP
        right = self.width() - self.PAD - ((4 + self.ARROW) if self.menu else 0)
        p.drawText(QRectF(x, 0, right - x, self.height()), Qt.AlignLeft | Qt.AlignVCenter,
                   self.text())
        if self.menu:
            a = self.ARROW
            p.drawPixmap(self.width() - self.PAD - a, (self.height() - a) // 2,
                         icons.pixmap("chevron_down", theme.QColor(t["muted"]), a))

    def enterEvent(self, e):
        self.update()
        super().enterEvent(e)

    def leaveEvent(self, e):
        self.update()
        super().leaveEvent(e)


def _icon_button(name: str, tip: str, slot=None, color=None, size=16, checkable=False):
    b = QToolButton()
    b.setObjectName("iconButton")
    b.setIcon(icons.icon(name, color, size))
    b.setIconSize(QSize(size, size))
    b.setToolTip(tip)
    b.setCheckable(checkable)
    b.setCursor(Qt.PointingHandCursor)
    if slot is not None:
        (b.toggled if checkable else b.clicked).connect(slot)
    return b


def blank_drag_pixmap() -> QPixmap:
    """Nothing follows the mouse while a layer is dragged: a 1×1 see-through
    picture (with none, Windows draws its own box). The card being moved
    fades in place and the drop line shows where it will land."""
    pm = QPixmap(1, 1)
    pm.fill(Qt.transparent)
    return pm


class _Grip(QLabel):
    """The ⠿ handle; dragging it moves the card."""

    def __init__(self, card: "LayerCard"):
        super().__init__()
        self.card = card
        self.setPixmap(icons.pixmap("grip", theme.color("on"), 16))
        self.setCursor(Qt.OpenHandCursor)
        self.setToolTip("Drag to move this layer up or down")
        self._start: QPoint | None = None

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self._start = e.position().toPoint()

    def mouseMoveEvent(self, e):
        if self._start is None or not (e.buttons() & Qt.LeftButton):
            return
        if (e.position().toPoint() - self._start).manhattanLength() < \
                QApplication.startDragDistance():
            return
        self._start = None
        drag = QDrag(self)
        md = QMimeData()
        md.setData(MIME, self.card.node_id.encode("utf-8"))
        drag.setMimeData(md)
        drag.setPixmap(blank_drag_pixmap())
        drag.setHotSpot(QPoint(0, 0))
        fade = QGraphicsOpacityEffect(self.card)
        fade.setOpacity(0.4)
        self.card.setGraphicsEffect(fade)
        router = _DropRouter(self.card.lp.list)
        QApplication.instance().installEventFilter(router)
        try:
            drag.exec(Qt.MoveAction)
        finally:
            QApplication.instance().removeEventFilter(router)
            try:
                router.target.marker.hide()
            except RuntimeError:
                pass
            try:
                self.card.setGraphicsEffect(None)
            except RuntimeError:          # the card was rebuilt by the move
                pass

    def mouseReleaseEvent(self, _e):
        self._start = None


class _Clickable(QLabel):
    clicked = Signal()

    def __init__(self, text=""):
        super().__init__(text)
        self.setCursor(Qt.PointingHandCursor)

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.LeftButton:
            self.clicked.emit()


# -- blend and colour preview ---------------------------------------------------------------
class BlendSection(CollapsibleSection):
    """Layer style (blend mode) and strength (opacity) of one layer."""

    def __init__(self, model: StackModel, node_id: str, parent=None):
        super().__init__("Blend", with_reset=True, parent=parent)
        self.model = model
        self.node_id = node_id
        modes = engine.blend_modes()
        self.mode = ChoiceWidget({"type": "choice", "name": "blend", "label": "Layer style",
                                  "default": "normal",
                                  "help": "How this layer mixes with the picture under it.",
                                  "options": [{"value": k, "label": v} for k, v in modes]})
        self.strength = SliderWidget({"type": "float", "name": "opacity", "label": "Strength",
                                      "default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01,
                                      "display_scale": 100, "unit": "%",
                                      "help": "How much of this layer shows (0 = none)."})
        self.strength.value_label.setText("")
        self.mode.changed.connect(lambda v: self._edit(blend=v))
        self.strength.changed.connect(lambda v: self._edit(opacity=v))
        self.reset_clicked.connect(lambda: self._edit(blend="normal", opacity=1.0, sync=True))
        self.add(self.mode)
        self.add(self.strength)
        self.sync()

    def _edit(self, sync=False, **kw):
        if self.model.node(self.node_id) is not None:
            self.model.set_active(self.node_id)
            self.model.set_blend(self.node_id, **kw)
            if sync:
                self.sync()
            self._count()

    def _count(self):
        n = self.model.node(self.node_id)
        self.set_count(0 if n is None else int(n["blend"] != "normal") + int(n["opacity"] < 1.0))
        if n is not None:
            self.strength.value_label.setText(f"{round(n['opacity'] * 100)}%")

    def sync(self):
        n = self.model.node(self.node_id)
        if n is None:
            return
        with QSignalBlocker(self.mode), QSignalBlocker(self.strength):
            self.mode.set_value(n["blend"])
            self.strength.set_value(n["opacity"])
        self._count()


class ColorPreview(QWidget):
    """The colours an Image or Gradient source resolves to; Image swatches can
    be pinned (added to the `locked` param) by clicking."""

    PER_ROW = 9

    def __init__(self, panel: ParamPanel, input_thumb, seed: int, parent=None):
        super().__init__(parent)
        self.panel = panel
        self._thumb_fn = input_thumb        # callable: the picture this layer sees
        self._thumb = None
        self.seed = seed
        self.colors: list[str] = []
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 2, 0, 2)
        lay.setSpacing(4)
        self.title = QLabel()
        self.title.setObjectName("paramName")
        lay.addWidget(self.title)
        host = QWidget()
        self.grid = QGridLayout(host)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setSpacing(5)
        lay.addWidget(host)
        self.note = QLabel()
        self.note.setObjectName("helpText")
        self.note.setWordWrap(True)
        lay.addWidget(self.note)
        row = QHBoxLayout()
        row.addStretch(1)
        self.keep = QToolButton()
        self.keep.setObjectName("smallButton")
        self.keep.setText("Use as custom palette")
        self.keep.setToolTip("Freeze these colors: switch to a custom palette that keeps them "
                             "even when the picture changes")
        self.keep.clicked.connect(self.use_as_custom)
        row.addWidget(self.keep)
        lay.addLayout(row)
        panel.edited.connect(lambda _ch: self.refresh())
        self.refresh()

    @property
    def thumb(self):
        if self._thumb is None and self._thumb_fn is not None:
            self._thumb = self._thumb_fn()
            self._thumb_fn = None
        return self._thumb

    def relevant(self) -> bool:
        v = self.panel.values()
        return (v.get("color_mode") == "color" and v.get("color_limit") == "palette"
                and v.get("source") in ("image", "gradient"))

    def show(self) -> None:
        if self.parentWidget() is not None:     # never as a window of its own
            super().show()

    def refresh(self) -> None:
        while self.grid.count():
            w = self.grid.takeAt(0).widget()
            if w is not None:
                w.hide()
                w.deleteLater()
        if not self.relevant():
            self.colors = []
            self.hide()
            return
        v = self.panel.values()
        image = v["source"] == "image"
        if image and self.thumb is None:
            self.colors = []
            self.title.setText("Colors from the picture")
            self.note.setText("Open a picture to see its colors here.")
            self.keep.hide()
            self.show()
            return
        self.colors = engine.preview_colors(v, self.thumb if image else None, self.seed)
        pinned = set(v.get("locked", [])) if image else set()
        self.title.setText("Colors from the picture" if image else "Colors used")
        self.note.setText("Click a color to pin it (always kept); click again to unpin."
                          if image else "")
        self.note.setVisible(image)
        self.keep.setVisible(len(self.colors) >= 2)
        for i, c in enumerate(self.colors):
            sw = Swatch(c, 24)
            if c in pinned:
                sw.setObjectName("swatchPinned")
                sw.setText("•")
            sw.setToolTip(f"{c}  ({'pinned, click to unpin' if c in pinned else 'click to pin'})"
                          if image else c)
            if image:
                sw.clicked.connect(lambda _=False, c=c: self.toggle_pin(c))
            self.grid.addWidget(sw, i // self.PER_ROW, i % self.PER_ROW)
        self.show()

    def use_as_custom(self) -> None:
        if len(self.colors) < 2:
            return
        changes = {"source": "palette", "palette": "custom", "colors": list(self.colors)}
        self.panel.set_values(changes)
        self.panel.edited.emit(changes)

    def toggle_pin(self, color: str) -> None:
        locked = list(self.panel.values().get("locked", []))
        locked = [c for c in locked if c != color] if color in locked else locked + [color]
        self.panel.set_param("locked", locked)


# -- cards ----------------------------------------------------------------------------------
class _CardBase(QWidget):
    """Folder tab + coloured header + body."""

    toggled = Signal(bool)

    def __init__(self, tab_text: str, family: str, parent=None):
        super().__init__(parent)
        self.family = family
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        self.tab = _Clickable(tab_text)
        self.tab.setObjectName("folderTab")
        self.tab.setProperty("family", family)
        self.tab.setToolTip("Click to open or close")
        self.tab.clicked.connect(lambda: self.set_open(not self.is_open()))
        row.addWidget(self.tab)
        row.addStretch(1)
        lay.addLayout(row)
        self.header = QFrame()
        self.header.setObjectName("cardHeader")
        self.header.setProperty("family", family)
        self.head = QHBoxLayout(self.header)
        self.head.setContentsMargins(12, 4, 8, 4)
        self.head.setSpacing(6)
        lay.addWidget(self.header)
        self.body = QFrame()
        self.body.setObjectName("cardBody")
        self.body.setProperty("family", family)
        self.body_layout = QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(14, 12, 14, 12)
        self.body_layout.setSpacing(8)
        lay.addWidget(self.body)
        self.chevron = None

    def on_color(self):
        return theme.QColor(theme.current()["on"])

    def add_chevron(self):
        self.chevron = _icon_button("chevron_up", "Open or close", lambda:
                                    self.set_open(not self.is_open()), self.on_color())
        self.head.addWidget(self.chevron)

    def is_open(self) -> bool:
        return not self.body.isHidden()

    def set_open(self, on: bool) -> None:
        if on == self.is_open():
            return
        self.body.setVisible(on)
        self.header.setProperty("open", "true" if on else "false")
        self.header.style().unpolish(self.header)
        self.header.style().polish(self.header)
        if self.chevron is not None:
            self.chevron.setIcon(icons.icon("chevron_up" if on else "chevron_down",
                                            self.on_color(), 16))
        if on:
            self.build_body()
        self.toggled.emit(on)

    def build_body(self):
        pass


class SourceCard(_CardBase):
    """Tone adjustments applied before every layer (the Adjust node)."""

    def __init__(self, model: StackModel, parent=None):
        super().__init__("Source", "tone", parent)
        self.model = model
        self.panel: ParamPanel | None = None
        lock = QLabel()
        lock.setPixmap(icons.pixmap("lock", self.on_color(), 15))
        self.head.addWidget(lock)
        self.summary = _Clickable()
        self.summary.setObjectName("cardHeaderText")
        self.summary.clicked.connect(lambda: self.set_open(not self.is_open()))
        self.head.addWidget(self.summary, 1)
        self.add_chevron()
        self.body.hide()
        self.header.setProperty("open", "false")
        self.chevron.setIcon(icons.icon("chevron_down", self.on_color(), 16))
        self.show_state()

    def show_state(self) -> None:
        node = self.model.node(SOURCE_ID)
        if node is None:
            self.summary.setText("Before every layer")
            return
        defaults = {p["name"]: p["default"] for p in self.model.schema(node["effect"])["params"]}
        n = sum(1 for k, v in node["params"].items() if defaults.get(k) != v)
        self.summary.setText("Before every layer · " + (f"{n} changed" if n else "untouched"))

    def text(self) -> str:
        return self.summary.text()

    def build_body(self):
        if self.panel is not None:
            return
        node = self.model.node(SOURCE_ID)
        if node is None:
            return
        self.panel = ParamPanel(self.model.schema(node["effect"]), node["params"])
        self.panel.edited.connect(lambda ch: self.model.update_params(SOURCE_ID, **ch))
        self.body_layout.addWidget(self.panel)


class LayerCard(_CardBase):
    """One layer: everything about it in one place."""

    def __init__(self, panel: "LayersPanel", node: dict, parent=None):
        model = panel.model
        schema = model.schema(node["effect"])
        super().__init__(schema["label"], theme.family_key(schema["category"]), parent)
        self.lp = panel
        self.model = model
        self.node_id = node["id"]
        self.effect = node["effect"]
        self.panel: ParamPanel | None = None
        self.color_preview: ColorPreview | None = None
        self.blend: BlendSection | None = None
        self.picker: MethodCombo | None = None
        on = self.on_color()
        self.head.addWidget(_Grip(self))
        self.summary = _Clickable()
        self.summary.setObjectName("cardHeaderText")
        self.summary.setToolTip("Click to open or close")
        self.summary.clicked.connect(lambda: self.set_open(not self.is_open()))
        self.head.addWidget(self.summary, 1)
        self.moving = QLabel("∿ moving")
        self.moving.setObjectName("movingChip")
        self.moving.setToolTip("Some of this layer's settings move during the animation "
                               "(Motion…)")
        self.moving.hide()
        self.head.addWidget(self.moving)
        self.up_button = _icon_button("arrow_up", "Move this layer up (applied earlier)",
                                      lambda: panel.move_by(self.node_id, -1), on, 16)
        self.down_button = _icon_button("arrow_down", "Move this layer down (applied later)",
                                        lambda: panel.move_by(self.node_id, 1), on, 16)
        self.head.addWidget(self.up_button)
        self.head.addWidget(self.down_button)
        self.eye = _icon_button("eye", "Show or hide this layer", None, on, 16)
        self.eye.clicked.connect(self._toggle_enabled)
        self.head.addWidget(self.eye)
        self.head.addWidget(_icon_button("duplicate", "Duplicate this layer",
                                         lambda: model.duplicate(self.node_id), on, 16))
        self.remove_button = _icon_button("trash", "Remove this layer (Ctrl+Z brings it back)",
                                          lambda: model.remove_node(self.node_id), on, 16)
        self.head.addWidget(self.remove_button)
        self.add_chevron()
        self.body.hide()
        self.header.setProperty("open", "false")
        self.chevron.setIcon(icons.icon("chevron_down", on, 16))
        self.show_state()

    # -- header ---------------------------------------------------------------------
    def show_state(self) -> None:
        node = self.model.node(self.node_id)
        if node is None:
            return
        self.summary.setText(f"{_BLEND[node['blend']]} · {round(node['opacity'] * 100)}%")
        self.eye.setIcon(icons.icon("eye" if node["enabled"] else "eye_off", self.on_color(), 16))
        self.eye.setToolTip("Hide this layer" if node["enabled"] else "Show this layer")
        self.tab.setEnabled(True)
        dim = "" if node["enabled"] else "color: rgba(0,0,0,0.45);"
        self.tab.setStyleSheet(dim)
        self.moving.setVisible(self.node_id in self.lp.moving_nodes())
        if self.blend is not None:
            self.blend.sync()

    def _toggle_enabled(self):
        node = self.model.node(self.node_id)
        if node is not None:
            self.model.set_enabled(self.node_id, not node["enabled"])

    def set_active(self, on: bool) -> None:
        self.body.setProperty("active", "true" if on else "false")
        self.body.style().unpolish(self.body)
        self.body.style().polish(self.body)

    def mousePressEvent(self, e):
        self.model.set_active(self.node_id)
        super().mousePressEvent(e)

    # -- body (built when first opened) ---------------------------------------------------
    def build_body(self):
        if self.panel is not None:
            return
        node = self.model.node(self.node_id)
        if node is None:
            return
        row = QHBoxLayout()
        row.setSpacing(4)
        self.picker = MethodCombo(self.lp.methods(), show_name=False)
        self.picker.setToolTip("Family of this layer's effect (named on the tab above). "
                               "Click to pick another effect")
        self.picker.setCurrentIndex(self.picker.index_of(self.effect))
        self.picker.currentIndexChanged.connect(self._picked)
        row.addWidget(self.picker, 1)
        row.addWidget(_icon_button("chevron_left", "Previous effect in this family",
                                   lambda: self.picker.step(-1)))
        row.addWidget(_icon_button("chevron_right", "Next effect in this family",
                                   lambda: self.picker.step(1)))
        dice = _icon_button("dice", "Shuffle this layer's settings (click), or pick another "
                            "kind of shuffle from the arrow", self._shuffle)
        dice.setPopupMode(QToolButton.MenuButtonPopup)
        dice.setObjectName("diceButton")
        menu = QMenu(dice)
        menu.addAction("Shuffle settings", self._shuffle)
        menu.addAction("Random colors", lambda: self.lp.random_colors(self.node_id))
        menu.addAction("Random method", lambda: self.lp.random_method(self.node_id))
        menu.addSeparator()
        menu.addAction("Variations…", lambda: self.lp.variations(self.node_id))
        dice.setMenu(menu)
        row.addWidget(dice)
        self.body_layout.addLayout(row)
        schema = self.model.schema(self.effect)
        self.panel = ParamPanel(schema, node["params"], title="Settings")
        nid = self.node_id
        self.panel.edited.connect(lambda ch: (self.model.set_active(nid),
                                              self.model.update_params(nid, **ch)))
        self.panel.library_changed.connect(self.lp.library_changed)
        self.body_layout.addWidget(self.panel)
        if "locked" in self.panel.widgets and "Color" in self.panel.sections:
            # Parented from the start: a parentless widget that shows itself
            # flashes up as a tiny window of its own.
            self.color_preview = ColorPreview(self.panel, lambda: self.lp.layer_input(nid),
                                              self.model.settings.get("seed", 1),
                                              parent=self.panel.sections["Color"])
            body = self.panel.sections["Color"].body_layout
            anchor = self.panel.widgets.get("count")
            idx = body.indexOf(anchor) if anchor is not None else -1
            body.insertWidget(idx + 1 if idx >= 0 else body.count(), self.color_preview)
        self.blend = BlendSection(self.model, nid)
        self.body_layout.addWidget(self.blend)

    def _picked(self, i):
        eid = self.picker.model().item(i).data(ROLE_ID)
        if eid and eid != self.effect:
            self.model.set_active(self.node_id)
            self.model.set_layer_effect(eid)

    def _shuffle(self):
        self.lp.shuffle(self.node_id)

    def select_method(self, effect_id: str) -> None:
        """Same as picking `effect_id` in this card's picker."""
        self.set_open(True)
        self.picker.setCurrentIndex(self.picker.index_of(effect_id))


# -- the column -----------------------------------------------------------------------------
class _CardList(QWidget):
    """The cards, plus the line that shows where a dragged card will land."""

    def __init__(self, panel: "LayersPanel"):
        super().__init__()
        self.lp = panel
        self.lay = QVBoxLayout(self)
        self.lay.setContentsMargins(0, 0, 0, 0)
        self.lay.setSpacing(10)
        self.marker = QFrame(self)
        self.marker.setObjectName("dropMarker")
        self.marker.setFixedHeight(4)
        self.marker.hide()

    def index_at(self, y: float) -> int:
        """Where a card dropped at height `y` (this widget's coordinates) goes.
        Anything above the first card's middle, the Source card and the
        buttons included, means "first"; below the last card means "last"."""
        cards = self.lp.cards
        for i, c in enumerate(cards):
            if y < c.geometry().center().y():
                return i
        return len(cards)

    def show_marker(self, i: int) -> None:
        cards = self.lp.cards
        if not cards:
            return
        y = cards[i].geometry().top() - 7 if i < len(cards) else cards[-1].geometry().bottom() + 3
        self.marker.setGeometry(0, max(0, int(y)), self.width(), 4)
        self.marker.show()
        self.marker.raise_()

    def drop(self, node_id: str, i: int) -> None:
        ids = [c.node_id for c in self.lp.cards]
        if node_id not in ids:
            return
        cur = ids.index(node_id)
        target = i - 1 if i > cur else i
        if target != cur:
            self.lp.model.move_layer(node_id, target)


class _DropRouter(QObject):
    """Handles a layer drag anywhere over the right-hand column.

    Installed on the application only while a card is dragged. Without it
    the drop belonged to the card list alone, so the gap above the first
    card, the Source card and any setting inside an open card that takes
    drops of its own (text boxes) showed the "not allowed" cursor."""

    def __init__(self, target: _CardList):
        super().__init__(target)
        self.target = target

    def _pos(self, obj, e):
        """The event's position in the card list, or None when it is outside
        the column."""
        if not isinstance(obj, QWidget):
            return None
        gp = obj.mapToGlobal(e.position().toPoint())
        panel = self.target.lp
        if not panel.rect().contains(panel.mapFromGlobal(gp)):
            return None
        return self.target.mapFromGlobal(gp)

    def eventFilter(self, obj, e):
        t = e.type()
        if t not in (QEvent.DragEnter, QEvent.DragMove, QEvent.Drop) or \
                not e.mimeData().hasFormat(MIME):
            return False
        try:
            pos = self._pos(obj, e)
        except RuntimeError:               # the list was rebuilt away
            return False
        if pos is None:
            self.target.marker.hide()
            e.ignore()
            return True
        i = self.target.index_at(pos.y())
        e.setDropAction(Qt.MoveAction)
        e.accept()
        if t == QEvent.Drop:
            self.target.marker.hide()
            nid = bytes(e.mimeData().data(MIME)).decode("utf-8")
            QTimer.singleShot(0, lambda: self.target.drop(nid, i))   # after the drag ends
        else:
            self.target.show_marker(i)
        return True


class LayersPanel(QFrame):
    add_requested = Signal()          # "Add effect" tile / "+ Add"
    presets_requested = Signal()
    variations_requested = Signal()   # for the active layer
    library_changed = Signal()

    def __init__(self, model: StackModel, parent=None):
        super().__init__(parent)
        self.setObjectName("rightPanel")
        self.setFixedWidth(PANEL_WIDTH)
        self.model = model
        self.cards: list[LayerCard] = []
        self._open: dict[str, bool] = {}
        self._methods = None
        import random
        self._shuffle_seed = random.randrange(1 << 20)   # different rolls each session
        self.thumbnail = None
        self._follow = None
        self._thumb_scale = 1.0
        self.moving_provider = lambda: set()
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        page = QWidget()
        page.setObjectName("panelPage")
        lay = QVBoxLayout(page)
        lay.setContentsMargins(16, 16, 14, 16)
        lay.setSpacing(12)
        tiles = QHBoxLayout()
        tiles.setSpacing(5)
        self.add_tile = Tile("Add effect", "plus")
        self.add_tile.setToolTip("Browse every effect and add one as a new layer")
        self.add_tile.clicked.connect(self.add_requested)
        self.presets_tile = Tile("Presets", "grid")
        self.presets_tile.setToolTip("Ready-made looks and your saved ones")
        self.presets_tile.clicked.connect(self.presets_requested)
        self.random_tile = Tile("Randomize", "dice", menu=True)
        self.random_tile.setToolTip("Shuffle the active layer: its settings, its colors or "
                                    "its method")
        self.random_tile.clicked.connect(self._random_menu)
        self.variations_tile = Tile("Variations", "sparkle")
        self.variations_tile.setToolTip("Four random takes on the active layer to pick from")
        self.variations_tile.clicked.connect(lambda: self.variations(self.model.active))
        for t in (self.add_tile, self.presets_tile, self.random_tile, self.variations_tile):
            tiles.addWidget(t)
        lay.addLayout(tiles)
        head = QHBoxLayout()
        head.setSpacing(8)
        title = QLabel("Effect layers")
        title.setObjectName("blockTitle")
        head.addWidget(title)
        self.count = QLabel("0")
        self.count.setObjectName("countBadge")
        head.addWidget(self.count)
        head.addStretch(1)
        lay.addLayout(head)
        self.help = QLabel("Applied top to bottom · drag the dotted grip or use the "
                           "arrows to reorder · click a name to open/close")
        self.help.setObjectName("helpText")
        self.help.setWordWrap(True)
        lay.addWidget(self.help)
        self.source_card = SourceCard(model)
        lay.addWidget(self.source_card)
        self.list = _CardList(self)
        lay.addWidget(self.list)
        self.empty = QLabel("No layers yet. Pick Add effect to start: the picture is shown as "
                            "it is until then.")
        self.empty.setObjectName("helpText")
        self.empty.setWordWrap(True)
        lay.addWidget(self.empty)
        lay.addStretch(1)
        self.scroll.setWidget(page)
        outer.addWidget(self.scroll)
        model.changed.connect(self._changed)
        model.active_changed.connect(lambda _n: (self._show_active(), self._update_tiles()))
        theme.manager.changed.connect(lambda _t: self.rebuild())
        self.rebuild()

    # -- data for the cards ---------------------------------------------------------------
    def methods(self):
        if self._methods is None:
            self._methods = method_model(self.model.pickable(), parent=self)
        return self._methods

    def moving_nodes(self) -> set:
        try:
            return set(self.moving_provider())
        except Exception:
            return set()

    def set_thumbnail(self, thumb, scale: float = 1.0) -> None:
        """A small copy of the source (scale = its size / full size), used to
        preview the colors an Image source extracts."""
        self.thumbnail = thumb
        self._thumb_scale = scale
        self._update_tiles()
        for c in self.cards:
            if c.color_preview is not None:
                c.color_preview._thumb = None
                c.color_preview._thumb_fn = lambda nid=c.node_id: self.layer_input(nid)
                c.color_preview.refresh()

    def layer_input(self, node_id: str):
        """The thumbnail as this layer sees it: Source and the layers before it."""
        if self.thumbnail is None:
            return None
        s = self.model.snapshot()
        ids = [n["id"] for n in s["stack"]]
        if node_id not in ids:
            return self.thumbnail
        s["stack"] = s["stack"][:ids.index(node_id)]
        try:
            return engine.render(self.thumbnail, s, scale=self._thumb_scale)
        except Exception:  # a preview only: fall back to the plain picture
            return self.thumbnail

    # -- randomize (seeded; every click is one undo step) -----------------------------------
    def _next_seed(self) -> int:
        self._shuffle_seed += 1
        return self.model.settings.get("seed", 1) * 100003 + self._shuffle_seed

    def shuffle(self, node_id: str | None = None) -> None:
        if node_id:
            self.model.set_active(node_id)
        self.model.shuffle_active(self._next_seed())

    def random_colors(self, node_id: str | None = None) -> None:
        if node_id:
            self.model.set_active(node_id)
        self.model.random_colors_active(self._next_seed())

    def random_method(self, node_id: str | None = None) -> None:
        if node_id:
            self.model.set_active(node_id)
        self.model.random_method_active(self._next_seed())

    def variations(self, node_id: str | None = None) -> None:
        if node_id:
            self.model.set_active(node_id)
        self.variations_requested.emit()

    def random_menu(self) -> QMenu:
        menu = QMenu(self)
        has = self.model.active_node() is not None
        menu.addAction("Shuffle settings", self.shuffle).setEnabled(has)
        menu.addAction("Random colors", self.random_colors).setEnabled(has)
        menu.addAction("Random method" if has else "Random method (new layer)",
                       self.random_method)
        menu.addSeparator()
        menu.addAction("Variations…", self.variations).setEnabled(has)
        return menu

    def _random_menu(self):
        self.random_menu().exec(self.random_tile.mapToGlobal(QPoint(0, self.random_tile.height())))

    # -- building ----------------------------------------------------------------------
    def _changed(self, structural: bool) -> None:
        if structural:
            self.rebuild()
            return
        self.source_card.show_state()        # param edits: only labels change
        for c in self.cards:
            c.show_state()

    def refresh_moving(self) -> None:
        for c in self.cards:
            c.show_state()

    def rebuild(self) -> None:
        self._methods = None
        bar = self.scroll.verticalScrollBar()
        pos = bar.value()
        for c in self.cards:
            self._open[c.node_id] = c.is_open()
            self.list.lay.removeWidget(c)
            c.hide()
            c.deleteLater()
        self.cards = []
        src_open = self.source_card.is_open()
        old = self.source_card
        self.source_card = SourceCard(self.model)
        old.parentWidget().layout().replaceWidget(old, self.source_card)
        old.hide()
        old.deleteLater()
        if src_open:
            self.source_card.set_open(True)
        layers = self.model.layers()
        ids = {n["id"] for n in layers}
        self._open = {k: v for k, v in self._open.items() if k in ids}
        for node in layers:
            card = LayerCard(self, node)
            self.list.lay.addWidget(card)
            self.cards.append(card)
            if self._open.get(node["id"], node["id"] == self.model.active):
                card.set_open(True)
        for i, card in enumerate(self.cards):
            card.up_button.setEnabled(i > 0)
            card.down_button.setEnabled(i < len(self.cards) - 1)
            card.up_button.setVisible(len(self.cards) > 1)
            card.down_button.setVisible(len(self.cards) > 1)
        self.count.setText(str(len(layers)))
        self.empty.setVisible(not layers)
        self.help.setVisible(len(layers) >= 2)      # reordering means something from two
        self._show_active()
        self._update_tiles()
        bar.setValue(pos)

    def _update_tiles(self) -> None:
        """Randomize and Variations work on the active layer of an open picture:
        greyed out (with the reason in the tooltip) until both exist."""
        if not hasattr(self, "random_tile"):
            return
        ready = getattr(self, "thumbnail", None) is not None and \
            self.model.active_node() is not None
        why = "Open an image first" if getattr(self, "thumbnail", None) is None else \
            "Add an effect first"
        for tile, tip in ((self.random_tile, "Shuffle the active layer: its settings, its "
                           "colors or its method"),
                          (self.variations_tile, "Four random takes on the active layer to "
                           "pick from")):
            tile.setEnabled(ready)
            tile.setToolTip(tip if ready else f"{why}: {tip[0].lower()}{tip[1:]}")
            tile.update()

    def _show_active(self) -> None:
        for c in self.cards:
            c.set_active(c.node_id == self.model.active)

    def move_by(self, node_id: str, step: int) -> None:
        """Move a layer one place up (-1) or down (+1); one undo step."""
        ids = self.rows()
        if node_id not in ids:
            return
        i = ids.index(node_id) + step
        if 0 <= i < len(ids):
            self.model.set_active(node_id)
            self.model.move_layer(node_id, i)

    # -- helpers for the window and tests ---------------------------------------------------
    def rows(self) -> list[str]:
        return [c.node_id for c in self.cards]

    def card(self, node_id: str | None = None) -> LayerCard | None:
        """The card of `node_id` (default: the active layer), opened."""
        node_id = node_id or self.model.active
        c = next((c for c in self.cards if c.node_id == node_id), None)
        if c is not None:
            c.set_open(True)
        return c

    def open_card(self, node_id: str) -> None:
        c = self.card(node_id)
        if c is not None:
            # after the rebuilt list has its new geometry (or the scroll lands short):
            # bring the card's tab to the top of the column
            # Cards fill in their bodies a moment later, which moves the new card down:
            # keep following it while the column's height settles.
            self._follow = c
            bar = self.scroll.verticalScrollBar()
            if not getattr(self, "_follow_hooked", False):
                bar.rangeChanged.connect(lambda _a, _b: self._follow and
                                         self._scroll_to(self._follow))
                self._follow_hooked = True
            QTimer.singleShot(0, lambda c=c: self._scroll_to(c))
            QTimer.singleShot(400, lambda c=c: setattr(self, "_follow", None)
                              if self._follow is c else None)

    def _scroll_to(self, card) -> None:
        try:
            if not card.isVisible():
                return
        except RuntimeError:                 # the card was rebuilt away meanwhile
            self._follow = None
            return
        page = self.scroll.widget()
        page.layout().activate()
        top = card.mapTo(self.scroll.viewport(), QPoint(0, 0)).y()
        if 0 <= top <= self.scroll.viewport().height() - 120:
            return                           # its tab and header are already in view
        y = card.mapTo(page, QPoint(0, 0)).y()
        self.scroll.verticalScrollBar().setValue(max(0, y - 8))
