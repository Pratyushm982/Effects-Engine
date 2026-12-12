# Adding a new effect

An effect is **one Python file**. You don't edit the UI, the CLI, presets or any list: the engine finds the file at start-up.

## 1. Scaffold it

```powershell
.\.venv\Scripts\python tools\new_effect.py my_effect --stage effect --category "Light & Color"
```

This creates:
- `engine/effects/my_effect.py` (or `engine/dither/` for `--stage dither`): the effect;
- `tests/test_my_effect.py`: runs the contract checks plus one behaviour test;
- `tests/data/my_effect.json`: sample settings for the CLI.

`--stage` decides where it runs: `source` (tone before the dither), `dither`, or `effect` (after the dither). `--category` is its family in **Add effect** and the effect picker.

No UI code is needed. The layer card builds every control from the effect's `params` (sliders, chips, dropdowns, toggles, colours, palettes, gradients, range bars, text and file fields), and Add effect lists it with a preview. A new `--category` becomes a new family by itself and gets one of the theme's card colours; to give it its own colour, add it to `CATEGORY_KEYS` in `ui/theme.py` (and to `CATEGORY_ORDER` in `engine/core/registry.py` to place it in the list).

## 2. Write the effect

```python
from engine.core import Float, Choice, effect

@effect(id="effect.my_effect", label="My Effect", category="Light & Color", stage="effect")
class MyEffect:
    """Help text shown in the UI."""
    params = [
        Float("amount", 0, 1, 0.5),
        Float("radius", 0, 50, 4, pixel_unit=True),   # sizes in full-res pixels
        Choice("mode", ["soft", "hard"]),
    ]

    def apply(self, img, p, ctx):
        # img: HxWx3 float32 RGB 0-1. Never modify it in place.
        # p:   validated params; pixel_unit values are already scaled for previews.
        # ctx: ctx.scale, ctx.seed, ctx.rng() (seeded randomness), ctx.full_size.
        return img.copy()
```

**Rules:**
- Return a float32 array with the same shape as `img`. The pipeline clips it to 0–1, handles alpha, opacity and blending.
- Never use `np.random` directly. Use `ctx.rng()`, so the same seed gives the same picture.
- Mark sizes in pixels with `pixel_unit=True`, so a half-size preview looks like the export.
- Param types: `Float`, `Int`, `Angle`, `Bool`, `Choice`, `Color`, `Palette`, `Gradient`. Options: `label`, `help`, `group` (a collapsible section), `advanced`, `show_if={"mode": ["hard"]}`.
- Optional: `prepare(self)` builds lookup tables once; `migrate(params, from_version)` (a staticmethod) upgrades settings saved by an older `version`.
- If the effect is legitimately slow or changes average color with scale, set `time_budget_s=` or `scale_tolerance=` in `@effect(...)`.

## 3. Check it

```powershell
.\.venv\Scripts\python -m engine.cli list
```
```powershell
.\.venv\Scripts\python -m pytest -q tests\test_my_effect.py tests\test_effect_contract.py
```
```powershell
.\.venv\Scripts\python -m engine.cli render tests\data\sample.jpg --settings tests\data\my_effect.json --out out\my_effect.png
```

The contract tests run automatically for every effect: defaults validate, output shape/dtype, no NaN, input not modified, alpha kept, same seed gives the same output, every param's min/max/options don't crash, a 0.5× preview has the same average color as full res, and a 512×512 render stays within the time budget.

## Ids never change

The `id` is stored in saved settings and presets. To rename an effect, keep the old id working by adding it to `aliases=("old.id",)` in `@effect(...)`.
