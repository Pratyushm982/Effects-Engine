"""Scaffold a new effect: effect file + test + sample settings JSON.

    .\\.venv\\Scripts\\python tools\\new_effect.py my_effect --stage effect --category "Light & Color"

The effect appears in `engine.cli list`, the UI and the contract tests as soon
as the file exists. See docs/ADDING_AN_EFFECT.md.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREFIX = {"source": "tone", "dither": "dither", "effect": "effect"}
FOLDER = {"source": "effects", "dither": "dither", "effect": "effects"}

EFFECT_TEMPLATE = '''"""{label}: describe what this effect does."""
import numpy as np

from engine.core import Choice, Float, effect


@effect(id="{eid}", label="{label}", category="{category}", stage="{stage}")
class {cls}:
    """One line shown as the effect's help text."""

    params = [
        Float("amount", 0.0, 1.0, 0.0, help="0 = no change"),
        Choice("mode", ["soft", "hard"], default="soft"),
        # Sizes in pixels: add pixel_unit=True so previews match exports, e.g.
        # Float("radius", 0, 50, 4, pixel_unit=True),
    ]

    def apply(self, img, p, ctx):
        """img: HxWx3 float32 RGB 0-1 (do not modify it in place).
        p: validated params (pixel-unit values already scaled).
        ctx: ctx.scale, ctx.seed, ctx.rng() for seeded randomness."""
        gray = img.mean(axis=2, keepdims=True)
        if p["mode"] == "hard":
            gray = (gray > 0.5).astype(np.float32)
        out = img + (gray - img) * p["amount"]
        return out.astype(np.float32)
'''

TEST_TEMPLATE = '''import numpy as np

import engine
from engine.core.contract import check_effect, sample_image


def test_{name}_contract():
    check_effect("{eid}")


def test_{name}_default_is_identity():
    src = sample_image()
    s = {{"schema": 1, "stack": [{{"effect": "{eid}"}}]}}
    assert np.array_equal(engine.render(src, s), src)
'''


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Create a new effect from a template.")
    ap.add_argument("name", help="snake_case module name, e.g. my_effect")
    ap.add_argument("--stage", choices=sorted(PREFIX), default="effect")
    ap.add_argument("--category", default="Other")
    ap.add_argument("--label", default=None)
    ap.add_argument("--root", default=str(ROOT), help="repository root (for tests)")
    args = ap.parse_args(argv)

    if not re.fullmatch(r"[a-z][a-z0-9_]*", args.name):
        print("name must be snake_case (a-z, 0-9, _)", file=sys.stderr)
        return 2
    root = Path(args.root)
    eid = f"{PREFIX[args.stage]}.{args.name}"
    label = args.label or args.name.replace("_", " ").title()
    cls = "".join(w.capitalize() for w in args.name.split("_"))
    files = {
        root / "engine" / FOLDER[args.stage] / f"{args.name}.py":
            EFFECT_TEMPLATE.format(eid=eid, label=label, category=args.category,
                                   stage=args.stage, cls=cls),
        root / "tests" / f"test_{args.name}.py": TEST_TEMPLATE.format(name=args.name, eid=eid),
        root / "tests" / "data" / f"{args.name}.json": json.dumps(
            {"schema": 1, "seed": 1, "stack": [
                {"id": "n1", "effect": eid, "params": {"amount": 0.5}}]}, indent=2) + "\n",
    }
    existing = [str(f) for f in files if f.exists()]
    if existing:
        print("refusing to overwrite: " + ", ".join(existing), file=sys.stderr)
        return 1
    for path, text in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        print(f"created {path}")
    print(f"effect id: {eid}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
