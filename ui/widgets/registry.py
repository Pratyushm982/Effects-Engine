"""Param type -> widget registry (PLAN.md §5.8, D22).

The UI never has effect-specific code: every control is built from a param's
JSON schema (`engine.list_effects()`) by the factory registered for its type.
A brand-new param type needs one widget registered here once:

    from ui.widgets.registry import register, ParamWidget

    @register("my_type")
    class MyTypeWidget(ParamWidget):
        ...
"""
from __future__ import annotations

from typing import Callable

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

_FACTORIES: dict[str, Callable[[dict], "ParamWidget"]] = {}


class ParamWidget(QWidget):
    """Base class: one control for one param. `changed` fires on user edits
    only; `set_value` updates the control silently."""

    changed = Signal(object)

    def __init__(self, spec: dict, parent=None):
        super().__init__(parent)
        self.spec = spec
        self.name = spec["name"]
        self.setObjectName("paramRow")
        if spec.get("help"):
            self.setToolTip(spec["help"])

    def value(self):  # pragma: no cover - overridden
        raise NotImplementedError

    def set_value(self, value) -> None:  # pragma: no cover - overridden
        raise NotImplementedError


def register(type_name: str):
    """Class decorator: use this widget class for params of `type_name`
    ("int:stepper" = an int param whose schema asks for widget "stepper")."""
    def deco(cls):
        _FACTORIES[type_name] = cls
        return cls
    return deco


def registered_types() -> list[str]:
    _load_builtin()
    return sorted(_FACTORIES)


def create(spec: dict, parent=None) -> ParamWidget:
    """Build the widget for a param schema (falls back to a read-only label)."""
    _load_builtin()
    hint = spec.get("widget")
    cls = _FACTORIES.get(f"{spec['type']}:{hint}") if hint else None
    cls = cls or _FACTORIES.get(spec["type"], _Unsupported)
    return cls(spec, parent)


def _load_builtin():
    from . import params  # noqa: F401  (registers the built-in widgets)


class _Unsupported(ParamWidget):
    def __init__(self, spec, parent=None):
        super().__init__(spec, parent)
        self._value = spec.get("default")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(QLabel(f"{spec.get('label', spec['name'])}: no control for "
                             f"type '{spec['type']}'"))

    def value(self):
        return self._value

    def set_value(self, value):
        self._value = value
