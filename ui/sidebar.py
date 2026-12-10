"""Fixed-width right sidebar: header (app name, menu, about) and the tabs
Effects (the active layer's method) / Source (tone before the effects) /
Stack (all layers) / Presets (built-in and saved looks)."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QFrame, QHBoxLayout, QLabel, QMenu, QTabWidget, QToolButton,
                               QVBoxLayout)

from .stack_model import StackModel
from .tabs import EffectsTab, PresetsTab, SourceTab, StackTab

SIDEBAR_WIDTH = 340


class Sidebar(QFrame):
    def __init__(self, model: StackModel, parent=None):
        super().__init__(parent)
        self.setObjectName("sidebar")
        self.setFixedWidth(SIDEBAR_WIDTH)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        head = QFrame()
        head.setObjectName("sidebarHeader")
        hl = QHBoxLayout(head)
        hl.setContentsMargins(12, 8, 8, 8)
        title = QLabel("Effects Engine <span style='color:#ff7a45'>E²</span>")
        title.setObjectName("appTitle")
        title.setTextFormat(Qt.RichText)
        hl.addWidget(title)
        hl.addStretch(1)
        self.menu_button = QToolButton()
        self.menu_button.setObjectName("toolButton")
        self.menu_button.setText("☰")
        self.menu_button.setToolTip("Menu")
        self.menu_button.setPopupMode(QToolButton.InstantPopup)
        self.menu = QMenu(self)
        self.menu_button.setMenu(self.menu)
        hl.addWidget(self.menu_button)
        self.about_button = QToolButton()
        self.about_button.setObjectName("toolButton")
        self.about_button.setText("?")
        self.about_button.setToolTip("About")
        hl.addWidget(self.about_button)
        lay.addWidget(head)

        self.tabs = QTabWidget()
        self.tabs.setObjectName("sidebarTabs")
        self.tabs.setDocumentMode(True)
        self.effects_tab = EffectsTab(model)
        self.source_tab = SourceTab(model)
        self.stack_tab = StackTab(model)
        self.presets_tab = PresetsTab(model)
        self.tabs.addTab(self.effects_tab, "Effects")
        self.tabs.addTab(self.source_tab, "Source")
        self.tabs.addTab(self.stack_tab, "Stack")
        self.tabs.addTab(self.presets_tab, "Presets")
        self.stack_tab.open_layer.connect(lambda _nid: self.tabs.setCurrentWidget(self.effects_tab))
        lay.addWidget(self.tabs, 1)
