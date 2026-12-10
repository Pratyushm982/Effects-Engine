"""Source tab: tone adjustments applied before the dither (the Adjust node)."""
from __future__ import annotations

from PySide6.QtWidgets import QVBoxLayout, QWidget

from ..param_panel import ParamPanel
from ..stack_model import SOURCE_ID, StackModel
from .common import scroll_page


class SourceTab(QWidget):
    def __init__(self, model: StackModel, parent=None):
        super().__init__(parent)
        self.model = model
        self.panel: ParamPanel | None = None
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        page, self.page_layout = scroll_page()
        outer.addWidget(page)
        self.page_layout.addStretch(1)
        model.changed.connect(lambda structural: self.rebuild() if structural else None)
        self.rebuild()

    def rebuild(self):
        if self.panel is not None:
            self.page_layout.removeWidget(self.panel)
            self.panel.hide()
            self.panel.deleteLater()
            self.panel = None
        node = self.model.node(SOURCE_ID)
        if node is None:
            return
        self.panel = ParamPanel(self.model.schema(node["effect"]), node["params"], title="Tone")
        self.panel.edited.connect(lambda ch: self.model.update_params(SOURCE_ID, **ch))
        self.page_layout.insertWidget(0, self.panel)
