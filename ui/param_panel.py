"""Param panel generated from an effect schema.

Params are split into collapsible sections by their `group` (no group = the
main section). Each section has a reset button and an "N changed" counter.
Params marked `advanced` sit in a collapsed "Advanced" sub-section. Params with
`show_if` are hidden while their condition does not hold.

Presets: picking an option of a choice with `fills` (e.g. a library palette)
also sets the params it fills; editing a param with `custom_of` (e.g. the
swatches) switches that choice to "custom". Both arrive in one `edited` dict.
"""
from __future__ import annotations

import re

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (QFrame, QHBoxLayout, QLabel, QToolButton, QVBoxLayout, QWidget)

import engine

from .widgets import create


def _lightness(c: str) -> float:
    from PySide6.QtGui import QColor
    return QColor(c).lightnessF()


class CollapsibleSection(QFrame):
    reset_clicked = Signal()

    def __init__(self, title: str, expanded: bool = True, with_reset: bool = True,
                 sub: bool = False, parent=None):
        super().__init__(parent)
        self.setObjectName("subsection" if sub else "section")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8 if not sub else 0, 6, 8 if not sub else 0, 6)
        lay.setSpacing(4)
        head = QHBoxLayout()
        head.setSpacing(6)
        self.toggle = QToolButton()
        self.toggle.setObjectName("sectionToggle")
        self.title = title
        self.toggle.setText(title.upper() if not sub else title)
        f = self.toggle.font()
        f.setLetterSpacing(QFont.AbsoluteSpacing, 0.8)
        self.toggle.setFont(f)
        self.toggle.setCursor(Qt.PointingHandCursor)
        self.toggle.setCheckable(True)
        self.toggle.setChecked(expanded)
        self.toggle.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.toggle.setArrowType(Qt.DownArrow if expanded else Qt.RightArrow)
        self.toggle.toggled.connect(self.set_expanded)
        head.addWidget(self.toggle)
        head.addStretch(1)
        self.counter = QLabel()
        self.counter.setObjectName("changedCounter")
        head.addWidget(self.counter)
        self.reset = None
        if with_reset:
            from . import icons
            self.reset = QToolButton()
            self.reset.setObjectName("resetButton")
            self.reset.setIcon(icons.icon("reset", "#9a9aa4", 14))
            self.reset.setToolTip("Reset this section")
            self.reset.clicked.connect(self.reset_clicked)
            head.addWidget(self.reset)
        lay.addLayout(head)
        self.body = QWidget()
        self.body_layout = QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(0, 0, 0, 0)
        self.body_layout.setSpacing(6)
        lay.addWidget(self.body)
        self.set_expanded(expanded)
        self.set_count(0)

    def add(self, widget: QWidget) -> None:
        self.body_layout.addWidget(widget)

    def set_title(self, title: str) -> None:
        self.toggle.setText(title.upper() if self.objectName() == "section" else title)

    def set_expanded(self, on: bool) -> None:
        self.body.setVisible(on)
        self.toggle.setArrowType(Qt.DownArrow if on else Qt.RightArrow)
        if self.toggle.isChecked() != on:
            self.toggle.setChecked(on)

    def is_expanded(self) -> bool:
        return self.toggle.isChecked()

    def set_count(self, n: int) -> None:
        self.counter.setText(f"{n} changed" if n else "")
        if self.reset is not None:
            self.reset.setEnabled(n > 0)


class ParamPanel(QWidget):
    """All params of one effect. `edited(dict)` carries {name: value} of every
    param the user just changed (one, or several on a section reset)."""

    edited = Signal(dict)
    library_changed = Signal()      # the user saved a palette or gradient

    def __init__(self, schema: dict, values: dict, title: str | None = None,
                 leading: QWidget | None = None, parent=None):
        super().__init__(parent)
        self.schema = schema
        self.specs = {p["name"]: p for p in schema["params"]}
        self.defaults = {n: p["default"] for n, p in self.specs.items()}
        self._values = {n: values.get(n, d) for n, d in self.defaults.items()}
        self.widgets: dict = {}
        self.sections: dict[str, CollapsibleSection] = {}
        self._advanced: dict[str, CollapsibleSection] = {}

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        groups: list[str] = []
        for p in schema["params"]:
            g = p.get("group", "")
            if g not in groups:
                groups.append(g)
        if "" in groups:  # main section first
            groups.remove("")
        groups.insert(0, "")

        for g in groups:
            sec = CollapsibleSection((title or schema["label"]) if g == "" else g)
            sec.reset_clicked.connect(lambda g=g: self.reset_group(g))
            if g == "" and leading is not None:
                sec.add(leading)
            self.sections[g] = sec
            lay.addWidget(sec)
            for p in schema["params"]:
                if p.get("group", "") != g:
                    continue
                w = create(p)
                w.set_value(self._values[p["name"]])
                w.changed.connect(lambda v, n=p["name"]: self._on_widget(n, v))
                if hasattr(w, "saved"):
                    w.saved.connect(lambda new_id, n=p["name"]: self._on_saved(n, new_id))
                self.widgets[p["name"]] = w
                if p.get("advanced"):
                    if g not in self._advanced:
                        self._advanced[g] = CollapsibleSection("Advanced", expanded=False,
                                                               with_reset=False, sub=True)
                    self._advanced[g].add(w)
                else:
                    sec.add(w)
            if g in self._advanced:
                sec.add(self._advanced[g])
            if g == "" and not any(p.get("group", "") == "" for p in schema["params"]) \
                    and leading is None:
                sec.hide()
        lay.addStretch(1)
        self._refresh()

    # -- state ----------------------------------------------------------------
    def values(self) -> dict:
        return dict(self._values)

    def set_values(self, values: dict) -> None:
        """Update the controls from outside (no `edited` signal)."""
        for n, v in values.items():
            if n in self.widgets:
                self._values[n] = v
                self.widgets[n].set_value(v)
        self._refresh()

    def changed_count(self, group: str) -> int:
        return sum(1 for n, p in self.specs.items()
                   if p.get("group", "") == group and self._values[n] != self.defaults[n])

    def reset_group(self, group: str) -> None:
        changes = {n: self.defaults[n] for n, p in self.specs.items()
                   if p.get("group", "") == group and self._values[n] != self.defaults[n]}
        if changes:
            self.set_values(changes)
            self.edited.emit(changes)

    def set_param(self, name: str, value) -> None:
        """Same as a user edit of one control (used by tests and the smoke test)."""
        self.widgets[name].set_value(value)
        self._on_widget(name, self.widgets[name].value())

    # -- internals ------------------------------------------------------------
    def _on_widget(self, name, value):
        changes = {name: value}
        spec = self.specs[name]
        fill = (spec.get("fills") or {}).get(value) if spec["type"] == "choice" else None
        if fill:
            changes.update({k: v for k, v in fill.items() if k in self.widgets})
        owner = spec.get("custom_of")
        if owner in self.specs and self._values.get(owner) != "custom"                 and "custom" in [o["value"] for o in self.specs[owner]["options"]]:
            changes[owner] = "custom"
        self._values[name] = value
        extra = {k: v for k, v in changes.items() if k != name}
        if extra:
            self.set_values(extra)
        else:
            self._refresh()
        self.edited.emit(changes)

    def _on_saved(self, name: str, new_id: str) -> None:
        """A palette or gradient was saved to the library: refresh the picker
        that owns it and select the new item."""
        owner = self.specs[name].get("custom_of")
        self.library_changed.emit()
        if not owner or owner not in self.widgets:
            return
        fresh = next((p for p in engine.get_effect(self.schema["id"]).schema()["params"]
                      if p["name"] == owner), None)
        if fresh is None:
            return
        self.specs[owner] = fresh
        if hasattr(self.widgets[owner], "set_options"):
            self.widgets[owner].set_options(fresh)
        self.set_values({owner: new_id})
        self.edited.emit({owner: new_id})

    def _visible(self, spec, depth: int = 0) -> bool:
        """show_if holds, and every param it depends on is itself visible
        (e.g. the library palette only shows in Palette mode)."""
        cond = spec.get("show_if") or {}
        for k, allowed in cond.items():
            if self._values.get(k) not in allowed:
                return False
            if k in self.specs and depth < 8 and not self._visible(self.specs[k], depth + 1):
                return False
        return True

    def _part_count(self, count_param):
        """(number of parts, a color per part or None) for a `splits` param. The
        count param may depend on another param ({"by": name, value: param})
        and may be a list (its length counts; a list of colors also paints)."""
        if isinstance(count_param, dict):
            count_param = count_param.get(str(self._values.get(count_param.get("by"))))
        v = self._values.get(count_param) if count_param else None
        if isinstance(v, list):
            uniq = list(dict.fromkeys(v))
            return len(uniq), sorted(uniq, key=lambda c: _lightness(c))
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return int(v), None
        return 0, None

    def _part_labels(self, name: str, count: int):
        """Text for each part of a band bar: the shape each band draws, when the
        effect has "band_N" shape choices (Shape Dither); else None."""
        labels = []
        for i in range(1, max(0, count) + 1):
            key = next((k for k in (f"band_{i}", f"band{i}_shape") if k in self._values
                        and self.specs[k]["type"] == "choice"), None)
            if key is None:
                return None
            spec = self.specs[key]
            opts = {o["value"]: o["label"] for o in spec.get("options", [])}
            labels.append(opts.get(self._values[key], str(self._values[key])))
        return labels or None

    def _refresh(self):
        for n, w in self.widgets.items():
            w.setVisible(self._visible(self.specs[n]))
            if hasattr(w, "set_sample_count") and "count" in self._values:
                w.set_sample_count(self._values["count"])
            count_param = self.specs[n].get("count_param")
            if hasattr(w, "set_part_count") and count_param:
                count, colors = self._part_count(count_param)
                if count:
                    w.set_part_count(count)
                if hasattr(w, "set_colors"):
                    w.set_colors(colors)
                if hasattr(w, "set_labels"):
                    w.set_labels(self._part_labels(n, count))
        for g, sec in self.sections.items():
            sec.set_count(self.changed_count(g))
            m = re.fullmatch(r"Band (\d+)", g)
            key = f"band_{m.group(1)}" if m else None
            if key in self.specs and self.specs[key]["type"] == "choice":
                opts = {o["value"]: o["label"] for o in self.specs[key].get("options", [])}
                sec.set_title(f"{g} · {opts.get(self._values[key], self._values[key])}")
            if g:  # a section whose every control is hidden is hidden too
                sec.setVisible(any(self._visible(p) for p in self.specs.values()
                                   if p.get("group", "") == g))
        for g, adv in self._advanced.items():
            adv.setVisible(any(self._visible(p) for p in self.specs.values()
                               if p.get("group", "") == g and p.get("advanced")))
