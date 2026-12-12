"""Plug-in effect registry (PLAN.md §5.8, D22).

An effect is one class in one module under `engine/effects/` or `engine/dither/`:

    @effect(id="tone.adjust", label="Adjust", category="Tone", stage="source")
    class Adjust:
        params = [Float("brightness", -1, 1, 0)]
        def apply(self, img, p, ctx): ...

`discover()` imports every module in those packages, so adding a file is all it
takes for the effect to appear in `list_effects()`, the CLI and the UI.
"""
from __future__ import annotations

import importlib
import pkgutil
import re
from dataclasses import dataclass, field
from typing import Any, Callable

from .params import Param

STAGES = ("source", "dither", "effect")

# Picker order of categories (unlisted categories follow alphabetically).
CATEGORY_ORDER = ["Error diffusion", "Noise & space-filling", "Ordered & threshold", "Pattern",
                  "Halftone", "Lines & modulation", "Drawing", "ASCII / text",
                  "Glitch dither", "Tone", "Color", "Light", "Texture", "Signal", "Glitch", "Time"]

# Old effect ids that were renamed: old -> new. Effect ids never change otherwise.
ALIASES: dict[str, str] = {}


class UnknownEffectError(KeyError):
    pass


@dataclass
class EffectSpec:
    id: str
    label: str
    category: str
    stage: str
    version: int
    cls: type
    params: list[Param]
    help: str = ""
    time_budget_s: float = 1.0
    scale_tolerance: float = 0.08
    summary: str = ""
    order: int = 100
    more: bool = False
    _instance: Any = field(default=None, repr=False)

    @property
    def param_map(self) -> dict[str, Param]:
        return {p.name: p for p in self.params}

    def instance(self):
        if self._instance is None:
            inst = self.cls()
            prepare = getattr(inst, "prepare", None)
            if callable(prepare):
                prepare()
            self._instance = inst
        return self._instance

    def defaults(self) -> dict:
        return {p.name: p.default for p in self.params}

    def migrate(self, params: dict, from_version: int) -> dict:
        fn = getattr(self.cls, "migrate", None)
        if callable(fn) and from_version < self.version:
            return fn(dict(params), from_version)
        return params

    def schema(self) -> dict:
        return {"id": self.id, "label": self.label, "category": self.category,
                "stage": self.stage, "version": self.version, "help": self.help,
                "summary": self.summary, "order": self.order, "more": self.more,
                "params": [p.schema() for p in self.params]}


_REGISTRY: dict[str, EffectSpec] = {}
_DISCOVERED = False
PACKAGES = ("engine.effects", "engine.dither")


def _prose(doc: str) -> str:
    """A docstring as display text: the source's line breaks inside a
    paragraph become spaces (the UI wraps it), blank lines stay paragraph breaks."""
    paras = [" ".join(p.split()) for p in re.split(r"\n\s*\n", doc.strip())]
    return "\n\n".join(p for p in paras if p)


def effect(*, id: str, label: str, category: str, stage: str = "effect",
           version: int = 1, help: str = "", aliases: tuple = (),
           time_budget_s: float = 1.0, scale_tolerance: float = 0.08,
           summary: str = "", order: int = 100, more: bool = False) -> Callable:
    """Class decorator that registers an effect.

    `summary` is the one-line description shown in pickers, `order` sorts
    effects inside their category, `more` tucks an effect behind "show more"."""
    if stage not in STAGES:
        raise ValueError(f"{id}: stage must be one of {STAGES}")

    def deco(cls):
        if id in _REGISTRY and _REGISTRY[id].cls.__qualname__ != cls.__qualname__:
            raise ValueError(f"Duplicate effect id {id!r}")
        params = list(getattr(cls, "params", []))
        names = [p.name for p in params]
        if len(set(names)) != len(names):
            raise ValueError(f"{id}: duplicate param names")
        if not callable(getattr(cls, "apply", None)):
            raise TypeError(f"{id}: effect class needs an apply(img, p, ctx) method")
        _REGISTRY[id] = EffectSpec(id=id, label=label, category=category, stage=stage,
                                   version=version, cls=cls, params=params,
                                   help=help or _prose(cls.__doc__ or ""),
                                   time_budget_s=time_budget_s,
                                   scale_tolerance=scale_tolerance, summary=summary,
                                   order=order, more=more)
        for old in aliases:
            ALIASES[old] = id
        cls.effect_id = id
        return cls

    return deco


def discover() -> None:
    """Import every module of the effect packages (once)."""
    global _DISCOVERED
    if _DISCOVERED:
        return
    for pkg_name in PACKAGES:
        pkg = importlib.import_module(pkg_name)
        for mod in pkgutil.iter_modules(pkg.__path__):
            if not mod.name.startswith("_"):
                importlib.import_module(f"{pkg_name}.{mod.name}")
    _DISCOVERED = True


def get_effect(effect_id: str) -> EffectSpec:
    discover()
    eid = ALIASES.get(effect_id, effect_id)
    try:
        return _REGISTRY[eid]
    except KeyError:
        raise UnknownEffectError(effect_id) from None


def all_effects() -> list[EffectSpec]:
    discover()
    def cat(c):
        return (CATEGORY_ORDER.index(c), c) if c in CATEGORY_ORDER else (len(CATEGORY_ORDER), c)
    return sorted(_REGISTRY.values(),
                  key=lambda s: (STAGES.index(s.stage), cat(s.category), s.more, s.order, s.label))


def list_effects() -> list[dict]:
    """JSON-serialisable schema of every effect."""
    return [s.schema() for s in all_effects()]


def unregister(effect_id: str) -> None:
    """Remove an effect (used by tests for throwaway effects)."""
    _REGISTRY.pop(effect_id, None)
    for k in [k for k, v in ALIASES.items() if v == effect_id]:
        del ALIASES[k]
