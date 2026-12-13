"""Parameter types.

Every effect declares its settings as a list of these. They validate and clamp
values, and export a JSON schema so the UI, CLI and presets can be generated
without effect-specific code.

`pixel_unit=True` marks a size measured in full-resolution pixels. The pipeline
multiplies such values by the render scale, so a 0.5x preview matches the
full-resolution export.
"""
from __future__ import annotations

import math
import re
from typing import Any

_HEX = re.compile(r"^#?([0-9a-fA-F]{6})$")


class ParamError(ValueError):
    pass


class Param:
    type_name = "param"

    def __init__(self, name: str, default: Any, *, label: str | None = None,
                 help: str = "", group: str = "", advanced: bool = False,
                 show_if: dict | None = None, widget: str = "", custom_of: str = ""):
        self.name = name
        self.label = label or name.replace("_", " ").capitalize()
        self.help = help
        self.group = group
        self.advanced = advanced
        self.show_if = show_if or {}
        self.widget = widget        # UI hint, e.g. "stepper"
        self.custom_of = custom_of  # editing this sets that preset choice to "custom"
        self.default = self.validate(default)

    pixel_unit = False

    def validate(self, value: Any) -> Any:  # pragma: no cover - overridden
        return value

    def extremes(self) -> list:
        """Values the contract tests try (min/max/every option)."""
        return [self.default]

    def schema(self) -> dict:
        d = {"type": self.type_name, "name": self.name, "label": self.label,
             "default": self.default}
        if self.help:
            d["help"] = self.help
        if self.group:
            d["group"] = self.group
        if self.advanced:
            d["advanced"] = True
        if self.show_if:
            d["show_if"] = self.show_if
        if self.widget:
            d["widget"] = self.widget
        if self.custom_of:
            d["custom_of"] = self.custom_of
        return d


class Float(Param):
    type_name = "float"

    def __init__(self, name, min, max, default=None, *, step=0.01,
                 pixel_unit=False, unit="", **kw):
        if min >= max:
            raise ParamError(f"{name}: min must be < max")
        self.min, self.max, self.step = float(min), float(max), float(step)
        self.pixel_unit = pixel_unit
        self.unit = unit
        super().__init__(name, min if default is None else default, **kw)

    def validate(self, value):
        try:
            v = float(value)
        except (TypeError, ValueError):
            raise ParamError(f"{self.name}: expected a number, got {value!r}")
        if not math.isfinite(v):
            raise ParamError(f"{self.name}: value must be finite")
        return min(self.max, max(self.min, v))

    def extremes(self):
        return [self.min, self.max]

    def schema(self):
        d = super().schema()
        d.update(min=self.min, max=self.max, step=self.step)
        if self.pixel_unit:
            d["pixel_unit"] = True
        if self.unit:
            d["unit"] = self.unit
        return d


class Int(Float):
    type_name = "int"

    def __init__(self, name, min, max, default=None, *, step=1, **kw):
        super().__init__(name, int(min), int(max), default, step=step, **kw)

    def validate(self, value):
        return int(round(super().validate(value)))

    def extremes(self):
        return [int(self.min), int(self.max)]


class Angle(Float):
    type_name = "angle"

    def __init__(self, name, default=0.0, **kw):
        super().__init__(name, 0.0, 360.0, default, step=1.0, unit="°", **kw)

    def validate(self, value):
        try:
            v = float(value)
        except (TypeError, ValueError):
            raise ParamError(f"{self.name}: expected an angle, got {value!r}")
        if not math.isfinite(v):
            raise ParamError(f"{self.name}: value must be finite")
        return v % 360.0


class Bool(Param):
    type_name = "bool"

    def validate(self, value):
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)) and value in (0, 1):
            return bool(value)
        if isinstance(value, str) and value.lower() in ("true", "false", "on", "off"):
            return value.lower() in ("true", "on")
        raise ParamError(f"{self.name}: expected true/false, got {value!r}")

    def extremes(self):
        return [False, True]


class Choice(Param):
    type_name = "choice"

    def __init__(self, name, options, default=None, *, labels=None, fills=None, **kw):
        if not options:
            raise ParamError(f"{name}: needs at least one option")
        self.options = [str(o) for o in options]
        self.labels = dict(labels or {})
        # option -> {param: value}: picking the option in the UI also sets those
        # params (a preset picker, e.g. a library palette fills the swatches)
        self.fills = dict(fills or {})
        super().__init__(name, self.options[0] if default is None else default, **kw)

    def validate(self, value):
        v = str(value)
        if v not in self.options:
            raise ParamError(f"{self.name}: {value!r} is not one of {self.options}")
        return v

    def extremes(self):
        return list(self.options)

    def schema(self):
        d = super().schema()
        d["options"] = [{"value": o, "label": self.labels.get(o, o.replace("_", " ").capitalize())}
                        for o in self.options]
        if self.fills:
            d["fills"] = self.fills
        return d


def normalize_hex(value) -> str:
    if isinstance(value, (list, tuple)) and len(value) == 3:
        r, g, b = (int(max(0, min(255, round(float(c))))) for c in value)
        return f"#{r:02x}{g:02x}{b:02x}"
    m = _HEX.match(str(value).strip())
    if not m:
        raise ParamError(f"expected a #rrggbb color, got {value!r}")
    return "#" + m.group(1).lower()


def hex_to_rgb01(h: str) -> tuple[float, float, float]:
    h = normalize_hex(h)
    return tuple(int(h[i:i + 2], 16) / 255.0 for i in (1, 3, 5))


class Color(Param):
    type_name = "color"

    def validate(self, value):
        try:
            return normalize_hex(value)
        except ParamError as e:
            raise ParamError(f"{self.name}: {e}")


class Palette(Param):
    type_name = "palette"

    def __init__(self, name, default, *, min_colors=2, max_colors=256, **kw):
        self.min_colors, self.max_colors = min_colors, max_colors
        super().__init__(name, default, **kw)

    def validate(self, value):
        if not isinstance(value, (list, tuple)):
            raise ParamError(f"{self.name}: expected a list of colors")
        try:
            cols = [normalize_hex(c) for c in value]
        except ParamError as e:
            raise ParamError(f"{self.name}: {e}")
        if len(cols) < self.min_colors:
            raise ParamError(f"{self.name}: needs at least {self.min_colors} colors")
        return cols[: self.max_colors]

    def schema(self):
        d = super().schema()
        d.update(min_colors=self.min_colors, max_colors=self.max_colors)
        return d


class Gradient(Param):
    """List of [position 0-1, "#rrggbb"] or [position, "#rrggbb", midpoint]
    stops, sorted by position. The midpoint (0.05-0.95) is where, between this
    stop and the next, the two colors mix half and half (default 0.5)."""
    type_name = "gradient"

    def validate(self, value):
        if not isinstance(value, (list, tuple)) or len(value) < 2:
            raise ParamError(f"{self.name}: a gradient needs at least 2 stops")
        stops = []
        for s in value:
            try:
                pos, col, *rest = s
                stop = [round(min(1.0, max(0.0, float(pos))), 4), normalize_hex(col)]
                if rest and abs(float(rest[0]) - 0.5) > 1e-6:
                    stop.append(round(min(0.95, max(0.05, float(rest[0]))), 4))
                stops.append(stop)
            except (TypeError, ValueError) as e:
                raise ParamError(f"{self.name}: bad stop {s!r} ({e})")
        stops.sort(key=lambda t: t[0])
        return stops


def even_cuts(parts: int, spacing: str = "even") -> list[float]:
    """Cut points (0-100) that split 0-100 into `parts` parts. "even": equal
    parts. "ramp": where a dark-to-light ramp of `parts` colors changes from one
    color to the next on its own (half-size end parts), so these cuts change
    nothing (see Splits)."""
    parts = max(1, int(parts))
    if spacing == "ramp" and parts > 1:
        return [round(100.0 * (i - 0.5) / (parts - 1), 2) for i in range(1, parts)]
    return [round(100.0 * i / parts, 2) for i in range(1, parts)]


class Splits(Param):
    """Ascending cut points in 0-100 that split a range into parts (e.g. where
    each tone band starts). `count_param` names the param that holds the number
    of parts: a list of a different length than that count minus one means
    "split evenly" (see `cuts_for`), so changing the count never breaks it.
    `count_param` may also be a dict {"by": param, value: count param, ...}
    when the count lives in different params (the UI reads it; a list-valued
    count param counts its items). `spacing` is how the default split is laid
    out ("even" or "ramp", see `even_cuts`)."""

    type_name = "splits"

    def __init__(self, name, default, *, count_param="", min_gap=1.0, max_cuts=16,
                 spacing="even", **kw):
        self.count_param, self.min_gap, self.max_cuts = count_param, float(min_gap), max_cuts
        self.spacing = spacing
        super().__init__(name, default, **kw)

    def validate(self, value):
        if not isinstance(value, (list, tuple)):
            raise ParamError(f"{self.name}: expected a list of cut points")
        try:
            cuts = sorted(float(v) for v in value)
        except (TypeError, ValueError):
            raise ParamError(f"{self.name}: cut points must be numbers, got {value!r}")
        if not all(math.isfinite(c) for c in cuts):
            raise ParamError(f"{self.name}: cut points must be finite")
        return [round(min(100.0, max(0.0, c)), 2) for c in cuts[: self.max_cuts]]

    def extremes(self):
        return [self.default, []]

    @staticmethod
    def cuts_for(value, parts: int, spacing: str = "even") -> list[float]:
        """The cut points to use for `parts` parts: `value` if it has the right
        length, otherwise the default split."""
        parts = max(1, int(parts))
        return list(value) if len(value) == parts - 1 else even_cuts(parts, spacing)

    def schema(self):
        d = super().schema()
        d.update(min_gap=self.min_gap, max_cuts=self.max_cuts, spacing=self.spacing)
        if self.count_param:
            d["count_param"] = self.count_param
        return d


class Text(Param):
    """A short line of text (e.g. a custom character set). `picker` optionally
    lists groups of characters, [label, [items]], that the UI offers in a grid
    (for scripts the user may not have a keyboard for)."""

    type_name = "text"

    def __init__(self, name, default="", *, max_length=200, picker=None, **kw):
        self.max_length = max_length
        self.picker = [[str(label), [str(c) for c in items]] for label, items in (picker or [])]
        super().__init__(name, default, **kw)

    def validate(self, value):
        if value is None:
            value = ""
        if not isinstance(value, str):
            raise ParamError(f"{self.name}: expected text, got {value!r}")
        return value[: self.max_length]

    def extremes(self):
        return [self.default, ""]

    def schema(self):
        d = super().schema()
        d["max_length"] = self.max_length
        if self.picker:
            d["picker"] = self.picker
        return d
