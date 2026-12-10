"""Effects tab: edits the active layer.

A method picker lists "None" and every dither and post effect, grouped by
family (rarer variants sit in a "more" group). Below it come the method's
params (its Color group included) and a Blend section (layer style and
strength). All controls are generated from the effect schema.

For a palette taken from the picture or from a gradient, a row of swatches
under the color count shows the colors the layer will use. With the Image
source, clicking one of them pins it (it is then always kept when the colors
are extracted again); clicking a pinned one unpins it. "Use as custom
palette" freezes the shown colors as a custom palette.
"""
from __future__ import annotations

from PySide6.QtCore import QRect, QSignalBlocker, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPen, QStandardItem, QStandardItemModel
from PySide6.QtWidgets import (QComboBox, QGridLayout, QHBoxLayout, QLabel, QMenu, QStyle,
                               QStyledItemDelegate, QToolButton, QVBoxLayout, QWidget)

import engine

from ..param_panel import CollapsibleSection, ParamPanel
from ..stack_model import StackModel
from ..widgets.params import ChoiceWidget, SliderWidget, Swatch, shrink_combo
from .common import scroll_page

NONE_LABEL = "None (original)"
ROLE_ID, ROLE_SUMMARY, ROLE_HEADER = Qt.UserRole, Qt.UserRole + 1, Qt.UserRole + 2


class MethodDelegate(QStyledItemDelegate):
    """Two-line rows: method name and a one-line summary; bold family headers."""

    def sizeHint(self, option, index):
        if index.data(ROLE_HEADER):
            return QSize(option.rect.width(), 26)
        return QSize(option.rect.width(), 40 if index.data(ROLE_SUMMARY) else 28)

    def paint(self, p, option, index):
        p.save()
        r = option.rect
        if index.data(ROLE_HEADER):
            f = QFont(option.font)
            f.setBold(True)
            f.setPointSizeF(f.pointSizeF() * 0.85)
            p.setFont(f)
            p.setPen(QColor("#8b8d98"))
            p.drawText(r.adjusted(8, 0, -4, 0), Qt.AlignVCenter | Qt.AlignLeft,
                       index.data(Qt.DisplayRole))
            p.restore()
            return
        if option.state & QStyle.State_Selected or option.state & QStyle.State_MouseOver:
            p.fillRect(r, QColor("#2c2e38"))
        name, summary = index.data(Qt.DisplayRole), index.data(ROLE_SUMMARY)
        f = QFont(option.font)
        p.setFont(f)
        p.setPen(QColor("#f2f2f5"))
        if summary:
            p.drawText(QRect(r.left() + 16, r.top() + 3, r.width() - 20, 18),
                       Qt.AlignVCenter | Qt.AlignLeft, name)
            f2 = QFont(option.font)
            f2.setPointSizeF(f2.pointSizeF() * 0.85)
            p.setFont(f2)
            p.setPen(QPen(QColor("#9a9ca8")))
            p.drawText(QRect(r.left() + 16, r.top() + 20, r.width() - 20, 16),
                       Qt.AlignVCenter | Qt.AlignLeft, summary)
        else:
            p.drawText(r.adjusted(16, 0, -4, 0), Qt.AlignVCenter | Qt.AlignLeft, name)
        p.restore()


def method_model(model: StackModel, parent=None) -> QStandardItemModel:
    m = QStandardItemModel(parent)
    none = QStandardItem(NONE_LABEL)
    none.setData(None, ROLE_ID)
    none.setData("No effect: the picture as it is", ROLE_SUMMARY)
    m.appendRow(none)
    current = None
    for e in sorted(model.pickable(), key=lambda e: 0):  # list_effects() is already ordered
        head = e["category"] + (" · more" if e.get("more") else "")
        if head != current:
            current = head
            h = QStandardItem(head.upper())
            h.setFlags(Qt.NoItemFlags)
            h.setData(True, ROLE_HEADER)
            m.appendRow(h)
        it = QStandardItem(e["label"])
        it.setData(e["id"], ROLE_ID)
        it.setData(e.get("summary") or "", ROLE_SUMMARY)
        if e.get("help"):
            it.setToolTip(e["help"])
        m.appendRow(it)
    return m


class BlendSection(CollapsibleSection):
    """Layer style (blend mode) and strength (opacity) of the active layer."""

    def __init__(self, model: StackModel, parent=None):
        super().__init__("Blend", with_reset=True, parent=parent)
        self.model = model
        modes = engine.blend_modes()
        self.mode = ChoiceWidget({"type": "choice", "name": "blend", "label": "Layer style",
                                  "default": "normal",
                                  "help": "How this layer mixes with the picture under it.",
                                  "options": [{"value": k, "label": v} for k, v in modes]})
        self.strength = SliderWidget({"type": "float", "name": "opacity", "label": "Strength",
                                      "default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01,
                                      "help": "How much of this layer shows (0 = none)."})
        self.mode.changed.connect(lambda v: self._edit(blend=v))
        self.strength.changed.connect(lambda v: self._edit(opacity=v))
        self.reset_clicked.connect(lambda: self._edit(blend="normal", opacity=1.0, sync=True))
        self.add(self.mode)
        self.add(self.strength)

    def _edit(self, sync=False, **kw):
        n = self.model.active_node()
        if n is not None:
            self.model.set_blend(n["id"], **kw)
            if sync:
                self.sync()
            self._count()

    def _count(self):
        n = self.model.active_node()
        self.set_count(0 if n is None else int(n["blend"] != "normal") + int(n["opacity"] < 1.0))

    def sync(self):
        n = self.model.active_node()
        if n is None:
            return
        with QSignalBlocker(self.mode), QSignalBlocker(self.strength):
            self.mode.set_value(n["blend"])
            self.strength.set_value(n["opacity"])
        self._count()


class ColorPreview(QWidget):
    """The colors an Image or Gradient source resolves to; Image swatches can
    be pinned (added to the `locked` param) by clicking."""

    PER_ROW = 8

    def __init__(self, panel: ParamPanel, input_thumb, seed: int, parent=None):
        super().__init__(parent)
        self.panel = panel
        self.thumb = input_thumb
        self.seed = seed
        self.colors: list[str] = []
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 2, 0, 2)
        lay.setSpacing(3)
        self.title = QLabel()
        self.title.setObjectName("paramName")
        lay.addWidget(self.title)
        host = QWidget()
        self.grid = QGridLayout(host)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setSpacing(4)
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

    def relevant(self) -> bool:
        v = self.panel.values()
        return (v.get("color_mode") == "color" and v.get("color_limit") == "palette"
                and v.get("source") in ("image", "gradient"))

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
            sw = Swatch(c, 22)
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


class EffectsTab(QWidget):
    method_picked = Signal(object)
    variations_requested = Signal()

    def __init__(self, model: StackModel, parent=None):
        super().__init__(parent)
        self.model = model
        self.panel: ParamPanel | None = None
        self.color_preview: ColorPreview | None = None
        self.thumbnail = None            # small copy of the source picture
        self._thumb_scale = 1.0
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        page, self.page_layout = scroll_page()
        outer.addWidget(page)

        self.method_section = CollapsibleSection("Method", with_reset=True)
        self.method_section.reset_clicked.connect(self.reset_params)
        row = QHBoxLayout()
        row.setSpacing(4)
        self.picker = QComboBox()
        self.picker.setObjectName("methodPicker")
        shrink_combo(self.picker)
        self.picker.setItemDelegate(MethodDelegate(self.picker))
        self.picker.setModel(method_model(model, self))
        self.picker.setMaxVisibleItems(16)
        self.picker.currentIndexChanged.connect(self._picked)
        row.addWidget(self.picker, 1)
        self.prev_button = self._tool("‹", "Previous method", lambda: self.step(-1))
        self.next_button = self._tool("›", "Next method", lambda: self.step(1))
        row.addWidget(self.prev_button)
        row.addWidget(self.next_button)
        self._shuffle_seed = 0
        self.shuffle_button = self._tool("⚄", "Shuffle this layer's settings (click), or pick "
                                         "another kind of shuffle from the arrow", self.shuffle)
        self.shuffle_button.setPopupMode(QToolButton.MenuButtonPopup)
        menu = QMenu(self.shuffle_button)
        menu.addAction("Shuffle settings", self.shuffle)
        menu.addAction("Random colors", self.random_colors)
        menu.addAction("Random method", self.random_method)
        menu.addSeparator()
        menu.addAction("Variations…", self.variations_requested.emit)
        self.shuffle_button.setMenu(menu)
        row.addWidget(self.shuffle_button)
        holder = QWidget()
        holder.setLayout(row)
        row.setContentsMargins(0, 0, 0, 0)
        self.method_section.add(holder)
        self.layer_label = QLabel()
        self.layer_label.setObjectName("helpText")
        self.method_section.add(self.layer_label)
        self.help = QLabel()
        self.help.setObjectName("helpText")
        self.help.setWordWrap(True)
        self.method_section.add(self.help)
        self.page_layout.addWidget(self.method_section)
        self.blend = BlendSection(model)
        self.page_layout.addWidget(self.blend)
        self.page_layout.addStretch(1)

        model.changed.connect(self._model_changed)
        self.rebuild()

    def _tool(self, text, tip, slot):
        b = QToolButton()
        b.setObjectName("toolButton")
        b.setText(text)
        b.setToolTip(tip)
        b.clicked.connect(slot)
        return b

    # -- picker ---------------------------------------------------------------
    def _rows(self):
        m = self.picker.model()
        return [i for i in range(m.rowCount()) if m.item(i).isEnabled()]

    def _index_of(self, effect_id):
        m = self.picker.model()
        for i in self._rows():
            if m.item(i).data(ROLE_ID) == effect_id:
                return i
        return 0

    def _picked(self, i):
        eid = self.picker.model().item(i).data(ROLE_ID)
        if eid != self.model.active_effect():
            self.model.set_layer_effect(eid)
            self.method_picked.emit(eid)

    def select_method(self, effect_id: str | None) -> None:
        self.picker.setCurrentIndex(self._index_of(effect_id))

    def step(self, delta: int) -> None:
        rows = self._rows()
        cur = rows.index(self._index_of(self.model.active_effect()))
        self.picker.setCurrentIndex(rows[(cur + delta) % len(rows)])

    # -- shuffle (seeded; every click is one undo step) ----------------------------------
    def _next_seed(self) -> int:
        self._shuffle_seed += 1
        return self.model.settings.get("seed", 1) * 100003 + self._shuffle_seed

    def shuffle(self) -> None:
        self.model.shuffle_active(self._next_seed())

    def random_colors(self) -> None:
        self.model.random_colors_active(self._next_seed())

    def random_method(self) -> None:
        eid = self.model.random_method_active(self._next_seed())
        self.method_picked.emit(eid)

    def reset_params(self):
        n = self.model.active_node()
        if n is not None:
            self.model.update_params(n["id"], **engine.get_effect(n["effect"]).defaults())
            self.rebuild()

    # -- color preview ----------------------------------------------------------
    def set_thumbnail(self, thumb, scale: float = 1.0) -> None:
        """A small copy of the source (scale = its size / full size), used to
        preview the colors an Image source extracts."""
        self.thumbnail = thumb
        self._thumb_scale = scale
        self.rebuild()

    def _layer_input(self, node_id: str):
        """The thumbnail as this layer sees it: Source and the layers before it."""
        if self.thumbnail is None:
            return None
        s = self.model.snapshot()
        ids = [n["id"] for n in s["stack"]]
        s["stack"] = s["stack"][:ids.index(node_id)]
        try:
            return engine.render(self.thumbnail, s, scale=self._thumb_scale)
        except Exception:  # a preview only: fall back to the plain picture
            return self.thumbnail

    def _add_color_preview(self, node_id: str) -> None:
        if "locked" not in self.panel.widgets or "Color" not in self.panel.sections:
            return
        self.color_preview = ColorPreview(self.panel, self._layer_input(node_id),
                                          self.model.settings.get("seed", 1))
        body = self.panel.sections["Color"].body_layout
        anchor = self.panel.widgets.get("count")
        idx = body.indexOf(anchor) if anchor is not None else -1
        body.insertWidget(idx + 1 if idx >= 0 else body.count(), self.color_preview)

    # -- rebuild --------------------------------------------------------------
    def _model_changed(self, structural):
        if structural:
            self.rebuild()

    def rebuild(self):
        node = self.model.active_node()
        eid = node["effect"] if node else None
        with QSignalBlocker(self.picker):
            self.picker.setCurrentIndex(self._index_of(eid))
        if self.panel is not None:
            self.page_layout.removeWidget(self.panel)
            self.panel.hide()
            self.panel.deleteLater()
            self.panel = None
            self.color_preview = None
        layers = self.model.layers()
        if len(layers) > 1 and node is not None:
            pos = [n["id"] for n in layers].index(node["id"]) + 1
            self.layer_label.setText(f"Editing layer {pos} of {len(layers)} (see the Stack tab)")
            self.layer_label.show()
        else:
            self.layer_label.hide()
        self.blend.setVisible(node is not None)
        if node is None:
            self.help.setText("The picture is shown as it is. Pick a method to start.")
            return
        schema = self.model.schema(eid)
        self.help.setText(schema.get("help", ""))
        self.panel = ParamPanel(schema, node["params"], title="Settings")
        nid = node["id"]
        self.panel.edited.connect(lambda ch: self.model.update_params(nid, **ch))
        self.panel.library_changed.connect(self.model.refresh_schemas)
        self._add_color_preview(nid)
        self.page_layout.insertWidget(1, self.panel)
        self.blend.sync()
