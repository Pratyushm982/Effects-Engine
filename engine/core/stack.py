"""Stack operations on settings dicts, by node id. Each returns a new dict."""
from __future__ import annotations

import copy

from .settings import make_node, validate_settings


def _index(settings: dict, node_id: str) -> int:
    for i, n in enumerate(settings["stack"]):
        if n["id"] == node_id:
            return i
    raise KeyError(f"no node with id {node_id!r}")


def _used_ids(settings):
    return {n["id"] for n in settings["stack"]}


def _fresh_id(settings) -> str:
    used, i = _used_ids(settings), 1
    while f"n{i}" in used:
        i += 1
    return f"n{i}"


def empty_settings(seed: int = 0) -> dict:
    return {"schema": 1, "seed": seed, "stack": []}


def add_node(settings: dict, effect_id: str, index: int | None = None,
             params: dict | None = None) -> tuple[dict, str]:
    s = copy.deepcopy(settings)
    nid = _fresh_id(s)
    node = make_node(effect_id, params, id=nid)
    s["stack"].insert(len(s["stack"]) if index is None else index, node)
    return validate_settings(s), nid


def remove_node(settings: dict, node_id: str) -> dict:
    s = copy.deepcopy(settings)
    del s["stack"][_index(s, node_id)]
    return s


def move_node(settings: dict, node_id: str, new_index: int) -> dict:
    s = copy.deepcopy(settings)
    node = s["stack"].pop(_index(s, node_id))
    new_index = max(0, min(len(s["stack"]), new_index))
    s["stack"].insert(new_index, node)
    return s


def toggle_node(settings: dict, node_id: str, enabled: bool | None = None) -> dict:
    s = copy.deepcopy(settings)
    n = s["stack"][_index(s, node_id)]
    n["enabled"] = (not n["enabled"]) if enabled is None else bool(enabled)
    return s


def duplicate_node(settings: dict, node_id: str) -> tuple[dict, str]:
    s = copy.deepcopy(settings)
    i = _index(s, node_id)
    node = copy.deepcopy(s["stack"][i])
    node["id"] = _fresh_id(s)
    s["stack"].insert(i + 1, node)
    return s, node["id"]


def update_params(settings: dict, node_id: str, **params) -> dict:
    s = copy.deepcopy(settings)
    s["stack"][_index(s, node_id)]["params"].update(params)
    return validate_settings(s)
