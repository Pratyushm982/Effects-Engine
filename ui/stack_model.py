"""The one settings stack that the effect layer cards edit.

Layout of the stack:

    [Source node "source"]  ->  layer 1  ->  layer 2  ->  ...

- Source card: the Adjust node with id "source". It is enabled only while one
  of its params differs from the default, so an untouched Adjust costs nothing.
- Layer cards: one per layer (add, remove, duplicate, reorder, enable, change
  its effect, edit its settings). The *active* layer is the one last touched:
  randomize and variations act on it.

A new image starts with no layers, so it is shown as it is until an effect is
picked.
"""
from __future__ import annotations

import copy

from PySide6.QtCore import QObject, Signal

import engine
from engine import stack as st

from .history import History

SOURCE_ID = "source"
SOURCE_EFFECT = "tone.adjust"


def effect_schemas() -> dict[str, dict]:
    return {e["id"]: e for e in engine.list_effects()}


class StackModel(QObject):
    """Holds the settings dict. `changed(structural)` fires after every edit;
    structural=True means layers were added, removed, replaced or reordered,
    or the active layer changed."""

    changed = Signal(bool)
    active_changed = Signal(object)   # the layer that randomize / variations act on

    def __init__(self, seed: int = 1, parent=None):
        super().__init__(parent)
        self.schemas = effect_schemas()
        s = st.empty_settings(seed)
        s["stack"] = [engine.make_node(SOURCE_EFFECT, id=SOURCE_ID, enabled=False)]
        self._settings = engine.validate_settings(s)
        self.active: str | None = None
        self.history = History()

    # -- reading ------------------------------------------------------------
    @property
    def settings(self) -> dict:
        return self._settings

    def snapshot(self) -> dict:
        return copy.deepcopy(self._settings)

    def node(self, node_id: str | None) -> dict | None:
        return next((n for n in self._settings["stack"] if n["id"] == node_id), None)

    def refresh_schemas(self) -> None:
        """Re-read the schemas (the palette / gradient library changed)."""
        self.schemas = effect_schemas()

    def schema(self, effect_id: str) -> dict:
        return self.schemas[effect_id]

    def layers(self) -> list[dict]:
        return [n for n in self._settings["stack"] if n["id"] != SOURCE_ID]

    def active_node(self) -> dict | None:
        return self.node(self.active)

    def active_effect(self) -> str | None:
        n = self.active_node()
        return n["effect"] if n else None

    def pickable(self) -> list[dict]:
        """Effects a layer can use: every dither and post effect."""
        return [e for e in self.schemas.values() if e["stage"] in ("dither", "effect")]

    # -- undo / redo ----------------------------------------------------------
    def _state(self) -> tuple:
        return (copy.deepcopy(self._settings), self.active)

    def _record(self, key=None) -> None:
        self.history.record(self._state(), key)

    def _restore(self, state) -> bool:
        if state is None:
            return False
        self._settings, active = copy.deepcopy(state[0]), state[1]
        self.active = active if self.node(active) is not None else None
        if self.active is None and self.layers():
            self.active = self.layers()[-1]["id"]
        self.changed.emit(True)
        return True

    def undo(self) -> bool:
        return self._restore(self.history.undo(self._state()))

    def redo(self) -> bool:
        return self._restore(self.history.redo(self._state()))

    def can_undo(self) -> bool:
        return self.history.can_undo()

    def can_redo(self) -> bool:
        return self.history.can_redo()

    # -- editing ------------------------------------------------------------
    def _commit(self, settings: dict, structural: bool) -> None:
        self._settings = engine.validate_settings(settings)
        self._settings.pop("animate", None)   # the window's Playback keeps the animation
        self._settings.pop("time", None)
        self._settings.pop("frame", None)
        if self.node(self.active) is None:
            lay = self.layers()
            self.active = lay[-1]["id"] if lay else None
        self.changed.emit(structural)

    @staticmethod
    def with_source(settings: dict) -> dict:
        """Settings whose first node is the Source node: a leading Adjust node
        becomes it, otherwise a disabled one is added (stack files and presets
        made outside the app may not have one)."""
        s = engine.validate_settings(settings)
        if any(n["id"] == SOURCE_ID for n in s["stack"]):
            src = next(n for n in s["stack"] if n["id"] == SOURCE_ID)
            s["stack"] = [src] + [n for n in s["stack"] if n["id"] != SOURCE_ID]
            return s
        if s["stack"] and s["stack"][0]["effect"] == SOURCE_EFFECT:
            old_id = s["stack"][0]["id"]
            s["stack"][0]["id"] = SOURCE_ID
            for tr in (s.get("animate") or {}).get("tracks", []):   # moving settings follow
                if tr["node"] == old_id:
                    tr["node"] = SOURCE_ID
        else:
            s["stack"].insert(0, engine.make_node(SOURCE_EFFECT, id=SOURCE_ID, enabled=False))
        return engine.validate_settings(s)

    def set_settings(self, settings: dict, active: str | None = None) -> None:
        """Replace the whole stack (an opened stack file, a preset, a
        variation); undoable. `active`: the layer to edit afterwards (default:
        the last one)."""
        settings = self.with_source(settings)
        self._record()
        self.active = active
        self._commit(settings, True)

    # -- randomize (seeded; each one is a single undo step) ---------------------------
    def _replace_params(self, node_id: str, params: dict) -> None:
        s = self.snapshot()
        n = next(n for n in s["stack"] if n["id"] == node_id)
        n["params"] = params
        self._record()
        self._commit(s, True)

    def shuffle_active(self, seed: int) -> bool:
        n = self.active_node()
        if n is None:
            return False
        self._replace_params(n["id"], engine.shuffle_params(n["effect"], n["params"], seed))
        return True

    def random_colors_active(self, seed: int) -> bool:
        n = self.active_node()
        if n is None:
            return False
        new = engine.random_palette(n["effect"], n["params"], seed)
        if new == n["params"]:
            return False
        self._replace_params(n["id"], new)
        return True

    def random_method_active(self, seed: int) -> str:
        """Give the active layer (or a new one) a random dither method."""
        return self.set_layer_effect(engine.random_method(seed, exclude=self.active_effect()))

    def set_active(self, node_id: str | None) -> None:
        """Pick the layer that randomize and variations act on (not an edit:
        no undo step, no re-render)."""
        if node_id != self.active and (node_id is None or self.node(node_id)):
            self.active = node_id
            self.active_changed.emit(node_id)

    def add_layer(self, effect_id: str, params: dict | None = None) -> str:
        s, nid = st.add_node(self._settings, effect_id, params=params)
        self._record()
        self.active = nid
        self._commit(s, True)
        return nid

    def set_layer_effect(self, effect_id: str | None) -> str | None:
        """Give the active layer another effect (params with the same name and a
        valid value carry over, e.g. the Color group). With no active layer a new
        one is added. None removes the active layer."""
        node = self.active_node()
        if effect_id is None:
            if node is not None:
                self.remove_node(node["id"])
            return None
        if node is None:
            return self.add_layer(effect_id)
        if node["effect"] == effect_id:
            return node["id"]
        s = self.snapshot()
        i = next(i for i, n in enumerate(s["stack"]) if n["id"] == node["id"])
        new = engine.make_node(effect_id, id=node["id"], enabled=node["enabled"],
                               opacity=node["opacity"], blend=node["blend"])
        spec = engine.get_effect(effect_id)
        for name, p in spec.param_map.items():
            if name in node["params"] and name not in ("method",):
                try:
                    new["params"][name] = p.validate(node["params"][name])
                except Exception:  # different meaning in the new effect: keep its default
                    pass
        s["stack"][i] = new
        self._record()
        self._commit(s, True)
        return node["id"]

    def add_effect(self, effect_id: str) -> str:  # kept for callers of the old API
        return self.add_layer(effect_id)

    def remove_node(self, node_id: str) -> None:
        if node_id == SOURCE_ID or self.node(node_id) is None:
            return
        self._record()
        if node_id == self.active:
            lay = [n["id"] for n in self.layers()]
            i = lay.index(node_id)
            rest = lay[:i] + lay[i + 1:]
            self.active = rest[min(i, len(rest) - 1)] if rest else None
        self._commit(st.remove_node(self._settings, node_id), True)

    def duplicate(self, node_id: str) -> str:
        s, nid = st.duplicate_node(self._settings, node_id)
        self._record()
        self.active = nid
        self._commit(s, True)
        return nid

    def move_layer(self, node_id: str, layer_index: int) -> None:
        """Move a layer to position `layer_index` among the layers (0 = first)."""
        self._record()
        self._commit(st.move_node(self._settings, node_id, 1 + max(0, layer_index)), True)

    def set_enabled(self, node_id: str, enabled: bool) -> None:
        if self.node(node_id) is None or self.node(node_id)["enabled"] == bool(enabled):
            return
        self._record()
        self._settings = st.toggle_node(self._settings, node_id, enabled)
        self.changed.emit(False)

    def set_blend(self, node_id: str, blend: str | None = None,
                  opacity: float | None = None) -> None:
        s = self.snapshot()
        n = next(n for n in s["stack"] if n["id"] == node_id)
        if blend is not None:
            n["blend"] = blend
        if opacity is not None:
            n["opacity"] = float(opacity)
        self._record(("blend", node_id, blend is not None, opacity is not None))
        self._settings = engine.validate_settings(s)
        self.changed.emit(False)

    def update_params(self, node_id: str, **params) -> None:
        s = st.update_params(self._settings, node_id, **params)
        if s == self._settings:
            return
        self._record(("params", node_id, tuple(sorted(params))))
        if node_id == SOURCE_ID:
            n = next(n for n in s["stack"] if n["id"] == SOURCE_ID)
            defaults = {p["name"]: p["default"] for p in self.schemas[n["effect"]]["params"]}
            n["enabled"] = n["params"] != defaults
        self._settings = s
        self.changed.emit(False)
