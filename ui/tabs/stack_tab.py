"""Stack tab: the layers, applied top to bottom after the Source adjustments.

The full ordered stack: a fixed Source row (the tone adjustments, opened in
the Source tab) and then every layer. Each layer row has an enable toggle,
the layer's method and blend, and buttons to duplicate or remove it. Drag
rows to reorder. Clicking a row makes it the layer the Effects tab edits
("+ Add layer" adds one and opens it there).
"""
from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QHBoxLayout, QLabel, QListWidget,
                               QListWidgetItem, QMenu, QPushButton, QSizePolicy, QToolButton,
                               QVBoxLayout,
                               QWidget)

import engine

from ..stack_model import SOURCE_ID, StackModel

_BLEND = dict(engine.blend_modes())


class LayerRow(QWidget):
    def __init__(self, model: StackModel, node: dict, index: int, active: bool, parent=None):
        super().__init__(parent)
        self.setObjectName("layerRowActive" if active else "layerRow")
        self.node_id = node["id"]
        self.blend_state = (node["blend"], node["opacity"])
        lay = QHBoxLayout(self)
        lay.setContentsMargins(6, 4, 4, 4)
        lay.setSpacing(6)
        self.enabled = QCheckBox()
        self.enabled.setObjectName("toggle")
        self.enabled.setToolTip("Show or hide this layer")
        self.enabled.setChecked(node["enabled"])
        self.enabled.toggled.connect(lambda on: model.set_enabled(self.node_id, on))
        lay.addWidget(self.enabled)
        schema = model.schema(node["effect"])
        text = f"{index}. {schema['label']}"
        sub = schema["category"]
        if node["blend"] != "normal" or node["opacity"] < 1.0:
            sub += f" · {_BLEND[node['blend']]} {round(node['opacity'] * 100)}%"
        self.label = QLabel(f"{text}<br><span style='color:#9a9ca8'>{sub}</span>")
        self.label.setTextFormat(Qt.RichText)
        lay.addWidget(self.label, 1)
        for name, tip, slot in (("⧉", "Duplicate layer", lambda: model.duplicate(self.node_id)),
                                ("✕", "Remove layer", lambda: model.remove_node(self.node_id))):
            b = QToolButton()
            b.setObjectName("removeButton" if name == "✕" else "toolButton")
            b.setText(name)
            b.setToolTip(tip)
            b.clicked.connect(slot)
            lay.addWidget(b)


class SourceRow(QPushButton):
    """The first, fixed entry of the stack: Source adjustments."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("sourceRow")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setToolTip("Tone adjustments applied before every layer (click to edit)")

    def show_state(self, model: StackModel) -> None:
        node = model.node(SOURCE_ID)
        if node is None:
            self.setText("Source")
            return
        defaults = {p["name"]: p["default"] for p in model.schema(node["effect"])["params"]}
        n = sum(1 for k, v in node["params"].items() if defaults.get(k) != v)
        self.setText("Source · tone adjustments" + (f" ({n} changed)" if n else " (untouched)"))


class StackTab(QWidget):
    open_layer = Signal(str)   # a layer was clicked: show it in the Effects tab
    open_source = Signal()     # the Source row was clicked

    def __init__(self, model: StackModel, parent=None):
        super().__init__(parent)
        self.model = model
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(8)
        self.add_button = QToolButton()
        self.add_button.setObjectName("addEffect")
        self.add_button.setText("+ Add layer")
        self.add_button.setPopupMode(QToolButton.InstantPopup)
        self.add_button.setMenu(self._menu())
        lay.addWidget(self.add_button)
        self.help = QLabel("Layers are applied top to bottom, after the Source adjustments. "
                           "Drag to reorder; click a layer to edit it.")
        self.help.setObjectName("helpText")
        self.help.setWordWrap(True)
        lay.addWidget(self.help)
        self.source_row = SourceRow()
        self.source_row.clicked.connect(self.open_source)
        lay.addWidget(self.source_row)
        self.list = QListWidget()
        self.list.setObjectName("layerList")
        self.list.setDragDropMode(QAbstractItemView.InternalMove)
        self.list.setDefaultDropAction(Qt.MoveAction)
        self.list.setSelectionMode(QAbstractItemView.SingleSelection)
        self.list.model().rowsMoved.connect(self._rows_moved)
        self.list.itemClicked.connect(self._clicked)
        lay.addWidget(self.list, 1)
        self.empty = QLabel("No layers yet. Pick a method in the Effects tab, or add a layer.")
        self.empty.setObjectName("helpText")
        self.empty.setWordWrap(True)
        lay.addWidget(self.empty)
        model.changed.connect(self._changed)
        self.rebuild()

    def _changed(self, structural: bool) -> None:
        if structural:
            self.rebuild()
        else:                       # param edits: only the labels can change
            self.source_row.show_state(self.model)
            for i in range(self.list.count()):
                row = self.list.itemWidget(self.list.item(i))
                node = self.model.node(row.node_id) if row is not None else None
                if node is not None and (row.enabled.isChecked() != node["enabled"]
                                         or row.blend_state != (node["blend"], node["opacity"])):
                    self.rebuild()
                    return

    def _menu(self) -> QMenu:
        menu = QMenu(self)
        current = None
        for e in self.model.pickable():
            if e["category"] != current:
                current = e["category"]
                menu.addSection(current)
            act = menu.addAction(e["label"])
            act.setToolTip(e.get("summary") or e.get("help", ""))
            act.triggered.connect(lambda _=False, eid=e["id"]: self._add(eid))
        return menu

    def _add(self, eid):
        nid = self.model.add_layer(eid)
        self.open_layer.emit(nid)

    def _clicked(self, item):
        nid = item.data(Qt.UserRole)
        self.model.set_active(nid)
        self.open_layer.emit(nid)

    def _rows_moved(self, *_):
        order = [self.list.item(i).data(Qt.UserRole) for i in range(self.list.count())]
        current = [n["id"] for n in self.model.layers()]
        if order != current:
            for i, nid in enumerate(order):
                if [n["id"] for n in self.model.layers()].index(nid) != i:
                    self.model.move_layer(nid, i)

    def rebuild(self):
        self.source_row.show_state(self.model)
        self.list.blockSignals(True)
        self.list.clear()
        for i, node in enumerate(self.model.layers(), start=1):
            item = QListWidgetItem()
            item.setData(Qt.UserRole, node["id"])
            row = LayerRow(self.model, node, i, node["id"] == self.model.active)
            hint = row.sizeHint()
            hint.setHeight(max(hint.height(), 50))
            item.setSizeHint(hint)
            self.list.addItem(item)
            self.list.setItemWidget(item, row)
            if node["id"] == self.model.active:
                item.setSelected(True)
        self.list.blockSignals(False)
        self.empty.setVisible(self.list.count() == 0)
        self.list.setVisible(self.list.count() > 0)

    def rows(self) -> list[str]:
        return [self.list.item(i).data(Qt.UserRole) for i in range(self.list.count())]
