"""Themes (Phase 16, D50): every colour of the app comes from the active theme.

A theme has 11 app colours (APP_KEYS), the neutral image-area colour
(`canvas`, never edited: the area around the picture stays grey so a theme
never changes how the picture looks) and one colour per effect family
(FAMILY_KEYS) plus `on`, the text drawn on those colours.

Families come from the engine's effect categories (`family_key`). A category
this file doesn't know (a new effect family) still gets a colour: one of the
16 card colours, picked from its name, so new effects need no UI change.

The 7 built-in themes match the Figma design ("Effects Engine GUI v1").
User themes are JSON files in %APPDATA%\\EffectsEngine\\themes; the chosen
theme is remembered in %APPDATA%\\EffectsEngine\\ui.json.
"""
from __future__ import annotations

import colorsys
import json
import zlib
from dataclasses import dataclass, field
from pathlib import Path

from PySide6.QtCore import QEvent, QObject, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPalette
from PySide6.QtWidgets import QWidget

from engine.core.userdata import read_items, slug, user_dir, write_item

APP_KEYS = ["bg", "panel", "card", "inset", "line", "line2", "text", "text2", "muted",
            "accent", "onAccent"]
APP_LABELS = {"bg": "Background", "panel": "Panels", "card": "Blocks and cards",
              "inset": "Fields and insets", "line": "Lines", "line2": "Strong lines",
              "text": "Text", "text2": "Secondary text", "muted": "Hints and labels",
              "accent": "Accent: buttons, selection, sliders", "onAccent": "Text on accent"}
FAMILY_KEYS = ["tone", "errordiffusion", "noise", "ordered", "pattern", "halftone", "lines",
               "drawing", "ascii", "glitchdither", "color", "light", "texture", "signal",
               "glitch", "time"]
FAMILY_LABELS = {"tone": "Tone (Source)", "errordiffusion": "Error diffusion",
                 "noise": "Noise & space-filling", "ordered": "Ordered & threshold",
                 "pattern": "Pattern", "halftone": "Halftone", "lines": "Lines & modulation",
                 "drawing": "Drawing", "ascii": "ASCII / text", "glitchdither": "Glitch dither",
                 "color": "Color", "light": "Light", "texture": "Texture", "signal": "Signal",
                 "glitch": "Glitch", "time": "Time (video)"}
# engine category -> family key
CATEGORY_KEYS = {"Tone": "tone", "Error diffusion": "errordiffusion",
                 "Noise & space-filling": "noise", "Ordered & threshold": "ordered",
                 "Pattern": "pattern", "Halftone": "halftone", "Lines & modulation": "lines",
                 "Drawing": "drawing", "ASCII / text": "ascii", "Glitch dither": "glitchdither",
                 "Color": "color", "Light": "light", "Texture": "texture", "Signal": "signal",
                 "Glitch": "glitch", "Time": "time"}


def family_key(category: str) -> str:
    """The card colour key of an effect category (unknown ones get a stable pick)."""
    if category in CATEGORY_KEYS:
        return CATEGORY_KEYS[category]
    return FAMILY_KEYS[zlib.crc32(category.encode("utf-8")) % len(FAMILY_KEYS)]


def _t(app: str, fam: str) -> dict:
    keys = APP_KEYS[:9] + ["canvas", "accent", "onAccent"]
    out = dict(zip(keys, app.split()))
    out.update(zip(FAMILY_KEYS + ["on"], fam.split()))
    return out


# bg panel card inset line line2 text text2 muted canvas accent onAccent
# tone errordiffusion noise ordered pattern halftone lines drawing ascii glitchdither color
# light texture signal glitch time on
BUILTIN = {
    "Dusk": _t("#111113 #19191c #222226 #141416 #26262b #3a3a41 #ededef #c9c9cf #9a9aa4 "
               "#1a1a1a #c9e26a #141414",
               "#a9c7a2 #d6cf96 #d9b8e0 #b6ace2 #c2d88e #e3b596 #9fc2dd #c7b9a6 #cfcfd4 "
               "#dfa6bd #e9a88f #ead58a #a7cfc6 #9db0e8 #e39aa6 #c5a3d9 #151515"),
    "Graphite": _t("#0d0d0d #161616 #1f1f1f #111111 #2a2a2a #3d3d3d #f2f2f2 #c4c4c4 #8c8c8c "
                   "#1a1a1a #f2f2f2 #0d0d0d",
                   "#d9d9d9 #f0f0f0 #cfcfcf #bdbdbd #e3e3e3 #c7c7c7 #b0b0b0 #d4d4d4 #e8e8e8 "
                   "#a8a8a8 #dedede #f5f5f5 #bababa #c2c2c2 #a3a3a3 #cccccc #0d0d0d"),
    "Paper": _t("#f3efe6 #fbf8f1 #ffffff #efeadf #e3ddd0 #cfc7b6 #1d1b17 #4a453c #857e70 "
                "#d6d6d6 #1d1b17 #fbf8f1",
                "#7cc48f #f2c94c #e09ad6 #a99cf0 #b6d36a #ff8a70 #74b3e8 #c9a385 #aab3bd "
                "#ff8cc0 #f7a95a #f7dc6a #6cc9c2 #8a9cf0 #f07a72 #c39ae6 #1d1b17"),
    "Midnight": _t("#070a1a #0d1228 #141a36 #0a0e22 #1d2546 #2c3766 #e8ecff #b6bfe6 #7a85b3 "
                   "#161616 #3df5ff #04121a",
                   "#3dffa8 #fff03d #ff5cf0 #8f6bff #b8ff3d #ff7a3d #3db8ff #ffb03d #c8d0ff "
                   "#ff3d8f #ff5c5c #ffe23d #3dffd8 #5c7aff #ff3d5c #c43dff #06081a"),
    "Forest": _t("#0e1410 #141c16 #1b251d #0f1611 #243027 #344537 #e9efe6 #c1ccbc #8a9886 "
                 "#1a1a1a #e3b04b #1a1205",
                 "#8fbf7a #d9b35b #b58fa8 #7fa3a0 #a8c26b #d98c5f #6f9fb8 #b89b74 #b7c0ae "
                 "#c97a7a #e0915a #e8cf72 #77b59a #8396c4 #c4685f #9c86b8 #101510"),
    "Rose": _t("#1c0f14 #26141b #321a23 #1f1016 #3d2230 #57324a #fbe9ef #e3c2cf #b08797 "
               "#1a1a1a #ff8fb1 #2a0a16",
               "#f7b2c4 #ffc9a8 #e7a0e0 #c79bf2 #f5d38a #ff8f7a #f2a6d0 #e8b8a0 #f0d5de "
               "#ff6f9c #ff9e8f #ffd6a0 #d8a3b8 #b8a3f0 #ff7a8a #d38fd6 #2a0d18"),
    "Vivid": _t("#0b0b0c #161618 #1e1e21 #111113 #2a2a2e #3a3a40 #ffffff #d2d2d6 #9a9aa2 "
                "#1a1a1a #d7f23c #0b0b0c",
                "#7cf28f #ffe45c #ff7ad9 #b57bff #d7f23c #ff7a5c #5cb8ff #ffb35c #b9f2dc "
                "#ff6fa8 #ff8a3d #fff27a #63e6f2 #6f8bff #ff5c6a #cfc8ff #0b0b0c"),
}
DEFAULT = "Dusk"
LIGHT = {"Paper"}            # shown as "Light" in Appearance


@dataclass
class Theme:
    name: str
    colors: dict
    base: str = DEFAULT              # the built-in it started from (user themes)
    builtin: bool = False
    path: Path | None = field(default=None, repr=False)

    def __getitem__(self, key: str) -> str:
        return self.colors.get(key) or BUILTIN[DEFAULT][key]

    def family(self, category_or_key: str) -> str:
        key = category_or_key if category_or_key in FAMILY_KEYS else family_key(category_or_key)
        return self[key]

    def is_light(self) -> bool:
        return QColor(self["bg"]).lightnessF() > 0.5

    def copy(self, name: str | None = None) -> "Theme":
        return Theme(name or self.name, dict(self.colors), self.base if not self.builtin
                     else self.name)

    def to_dict(self) -> dict:
        return {"schema": 1, "kind": "e2-theme", "name": self.name, "base": self.base,
                "colors": {k: self[k] for k in APP_KEYS + ["canvas"] + FAMILY_KEYS + ["on"]}}


def _clean(colors: dict, base: str) -> dict:
    ref = BUILTIN.get(base, BUILTIN[DEFAULT])
    out = {}
    for k, v in ref.items():
        c = QColor(str(colors.get(k, v)))
        out[k] = c.name() if c.isValid() else v
    return out


def theme_from_dict(d: dict, path: Path | None = None) -> Theme:
    if not isinstance(d, dict) or not isinstance(d.get("colors"), dict):
        raise ValueError("not an Effects Engine theme file")
    name = str(d.get("name") or "My theme").strip()[:40] or "My theme"
    base = d.get("base") if d.get("base") in BUILTIN else DEFAULT
    return Theme(name, _clean(d["colors"], base), base, False, path)


def builtin_themes() -> list[Theme]:
    return [Theme(n, dict(c), n, True) for n, c in BUILTIN.items()]


def user_themes() -> list[Theme]:
    out = []
    for d in read_items("themes"):
        try:
            out.append(theme_from_dict(d))
        except ValueError:
            continue
    return out


def all_themes() -> list[Theme]:
    return builtin_themes() + user_themes()


def find_theme(name: str) -> Theme:
    for t in all_themes():
        if t.name == name:
            return t
    return builtin_themes()[0]


def save_user_theme(theme: Theme) -> Theme:
    """Save (or replace) a user theme; built-in names get " (mine)" added."""
    if theme.name in BUILTIN:
        theme = theme.copy(theme.name + " (mine)")
    theme.builtin = False
    theme.path = write_item("themes", theme.name, theme.to_dict())
    return theme


def delete_user_theme(name: str) -> None:
    p = user_dir("themes") / f"{slug(name)}.json"
    if p.exists():
        p.unlink()


def export_theme(theme: Theme, path) -> None:
    Path(path).write_text(json.dumps(theme.to_dict(), indent=2), encoding="utf-8")


def import_theme(path) -> Theme:
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ValueError(f"Could not read the theme file: {e}") from None
    return theme_from_dict(d)


# -- quick sets for the theme editor ----------------------------------------------------
def _hsl(c: str):
    q = QColor(c)
    h, l, s = colorsys.rgb_to_hls(q.redF(), q.greenF(), q.blueF())
    return h, l, s


def _from_hls(h, l, s) -> str:
    r, g, b = colorsys.hls_to_rgb(h % 1.0, min(1, max(0, l)), min(1, max(0, s)))
    return QColor.fromRgbF(r, g, b).name()


def quick_set(colors: dict, mode: str, seed: int = 1) -> dict:
    """Card colours changed together: "brighter", "softer", "one" (one hue in
    steps of lightness, from the accent) or "shuffle"."""
    out = dict(colors)
    keys = FAMILY_KEYS
    if mode == "brighter":
        for k in keys:
            h, l, s = _hsl(colors[k])
            out[k] = _from_hls(h, l + (0.62 - l) * 0.35, s + (1 - s) * 0.45)
    elif mode == "softer":
        for k in keys:
            h, l, s = _hsl(colors[k])
            out[k] = _from_hls(h, l + (0.74 - l) * 0.45, s * 0.55)
    elif mode == "one":
        h, _l, s = _hsl(colors["accent"])
        for i, k in enumerate(keys):
            out[k] = _from_hls(h, 0.52 + 0.3 * (i % 4) / 3, max(0.35, s * 0.8))
    elif mode == "shuffle":
        import random
        vals = [colors[k] for k in keys]
        random.Random(seed).shuffle(vals)
        out.update(zip(keys, vals))
    return out


# -- the current theme -------------------------------------------------------------
def _ui_settings_path() -> Path:
    return user_dir("") / "ui.json"


def saved_theme_name() -> str:
    try:
        return json.loads(_ui_settings_path().read_text(encoding="utf-8")).get("theme", DEFAULT)
    except (OSError, ValueError, AttributeError):
        return DEFAULT


def remember_theme(name: str) -> None:
    p = _ui_settings_path()
    try:
        data = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    except (OSError, ValueError):
        data = {}
    data["theme"] = name
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(data, indent=2), encoding="utf-8")
    except OSError:
        pass


class ThemeManager(QObject):
    """Holds the current theme; `changed` fires after a new one is applied."""

    changed = Signal(object)

    def __init__(self):
        super().__init__()
        self.theme = find_theme(DEFAULT)


manager = ThemeManager()


def current() -> Theme:
    return manager.theme


def color(key: str) -> QColor:
    return QColor(manager.theme[key])


def family_color(category: str) -> QColor:
    return QColor(manager.theme.family(category))


# The Figma design's fonts, bundled in ui/resources/fonts (all SIL OFL 1.1):
# Inter for text, Space Grotesk for window titles, JetBrains Mono for numbers.
UI_FONT = "Inter"
TITLE_FONT = "Space Grotesk"
MONO_FONT = "JetBrains Mono"
FONTS_DIR = Path(__file__).resolve().parent / "resources" / "fonts"
_fonts_loaded = False


def load_fonts() -> None:
    """Register the bundled fonts with Qt (once)."""
    global _fonts_loaded
    if _fonts_loaded:
        return
    from PySide6.QtGui import QFontDatabase
    _fonts_loaded = True
    for path in sorted(FONTS_DIR.glob("*.ttf")):
        QFontDatabase.addApplicationFont(str(path))


def ui_font(size: float = 9, weight: QFont.Weight = QFont.Normal,
            family: str = UI_FONT) -> QFont:
    load_fonts()
    f = QFont(family)
    f.setFamilies([family, "Segoe UI Variable Text", "Segoe UI", "Arial"])
    f.setPointSizeF(size)
    f.setWeight(weight)
    return f


def title_font(size: float = 16.5) -> QFont:
    return ui_font(size, QFont.Bold, TITLE_FONT)


def mono_font(size: float = 9) -> QFont:
    return ui_font(size, QFont.Normal, MONO_FONT)


class FocusMarker(QObject):
    """Marks the widget that got focus from the keyboard (Tab / Shift+Tab) with
    the `kbfocus` property, so the stylesheet draws a focus ring only then (a
    mouse click never shows one)."""

    KEYBOARD = (Qt.TabFocusReason, Qt.BacktabFocusReason)

    def eventFilter(self, obj, ev):
        t = ev.type()
        if t in (QEvent.FocusIn, QEvent.FocusOut) and isinstance(obj, QWidget):
            on = t == QEvent.FocusIn and ev.reason() in self.KEYBOARD
            if (obj.property("kbfocus") == "true") != on:
                obj.setProperty("kbfocus", "true" if on else "false")
                obj.style().unpolish(obj)
                obj.style().polish(obj)
                obj.update()
        return False


def apply(app, theme: Theme, remember: bool = False) -> None:
    """Make `theme` the app's theme: palette, stylesheet and painted widgets."""
    from . import icons
    if getattr(app, "_focus_marker", None) is None:
        app._focus_marker = FocusMarker(app)
        app.installEventFilter(app._focus_marker)
    manager.theme = theme
    icons.clear_cache()
    app.setFont(ui_font())
    pal = QPalette()
    roles = [(QPalette.Window, "bg"), (QPalette.Base, "inset"), (QPalette.AlternateBase, "card"),
             (QPalette.Button, "card"), (QPalette.Text, "text"), (QPalette.WindowText, "text"),
             (QPalette.ButtonText, "text"), (QPalette.Highlight, "accent"),
             (QPalette.HighlightedText, "onAccent"), (QPalette.ToolTipBase, "card"),
             (QPalette.ToolTipText, "text"), (QPalette.PlaceholderText, "muted"),
             (QPalette.Mid, "line2"), (QPalette.Dark, "line")]
    for role, key in roles:
        pal.setColor(role, QColor(theme[key]))
    pal.setColor(QPalette.Disabled, QPalette.Text, QColor(theme["muted"]))
    pal.setColor(QPalette.Disabled, QPalette.ButtonText, QColor(theme["muted"]))
    pal.setColor(QPalette.Disabled, QPalette.WindowText, QColor(theme["muted"]))
    app.setPalette(pal)
    app.setStyleSheet(stylesheet(theme))
    if remember:
        remember_theme(theme.name)
    manager.changed.emit(theme)


def _rgba(c: str, a: float) -> str:
    q = QColor(c)
    return f"rgba({q.red()}, {q.green()}, {q.blue()}, {int(a * 255)})"


def stylesheet(t: Theme) -> str:
    from . import icons
    img = icons.stylesheet_images(t)
    fam = "\n".join(
        f'#folderTab[family="{k}"], #cardHeader[family="{k}"] {{ background: {t[k]}; }}\n'
        f'#cardBody[family="{k}"] {{ border-color: {t[k]}; }}\n'
        f'QToolButton#tile[family="{k}"] {{ background: {t[k]}; }}\n'
        f'#familyDot[family="{k}"] {{ background: {t[k]}; }}'
        for k in FAMILY_KEYS)
    s = f"""
QWidget {{ color: {t['text']}; }}
QMainWindow, QDialog, #rightPanel, #panelPage, #topBar {{ background: {t['bg']}; }}
QScrollArea, QScrollArea > QWidget > QWidget {{ background: transparent; }}
#topBar {{ border-bottom: 1px solid {t['line']}; }}
#rightPanel {{ border-left: 1px solid {t['line']}; }}
#appTitle {{ font-family: "Space Grotesk"; font-size: 16px; font-weight: 700; }}
#canvasPanel {{ background: {t['canvas']}; border-radius: 12px; }}
#fileChip {{ background: {t['card']}; border-radius: 18px; }}
#fileName {{ font-weight: 600; }}
#fileSize, #paramValue {{ color: {t['muted']}; font-family: "JetBrains Mono", Consolas, monospace;
               font-size: 11px; }}
#helpText, #paramInfo {{ color: {t['muted']}; }}
#paramName {{ color: {t['text2']}; }}
#blockTitle {{ font-size: 14px; font-weight: 600; }}
#countBadge {{ background: {t['card']}; color: {t['muted']}; border-radius: 9px;
               padding: 1px 7px; font-size: 11px; }}
#sectionToggle {{ background: transparent; border: none; color: {t['muted']};
               font-size: 10px; font-weight: 600; padding: 2px 0; }}
#section, #subsection {{ background: transparent; border: none; }}
#changedCounter {{ color: {t['accent']}; font-size: 10px; }}
#dialogTitle {{ font-family: "Space Grotesk"; font-size: 22px; font-weight: 700; }}
#familyDot {{ border-radius: 5px; }}

QToolButton#tile {{ border: none; border-radius: 12px; color: {t['on']}; font-weight: 500;
               padding: 10px 8px 10px 12px; text-align: left; }}
QToolButton#tile:hover {{ border: 2px solid {_rgba(t['text'], 0.35)}; }}
QToolButton#tile:pressed {{ padding-top: 11px; }}

#folderTab {{ color: {t['on']}; font-weight: 600; font-size: 13px; padding: 6px 14px 5px 14px;
               border-top-left-radius: 9px; border-top-right-radius: 9px; }}
#cardHeader {{ border-top-right-radius: 9px; }}
#cardHeader[open="false"] {{ border-bottom-left-radius: 9px; border-bottom-right-radius: 9px; }}
#cardHeader QLabel, #cardHeader QToolButton {{ color: {t['on']}; background: transparent;
               border: none; }}
#cardHeader QToolButton {{ padding: 6px; border-radius: 8px; }}
#cardHeader QToolButton:hover {{ background: {_rgba(t['on'], 0.12)}; }}
#cardHeaderText {{ font-size: 12px; }}
#cardHeader #movingChip {{ background: {t['on']}; color: {t['accent']};
               border-radius: 9px; padding: 1px 8px; font-size: 11px; }}
#cardBody {{ background: {t['panel']}; border: 1px solid {t['line2']}; border-top: none;
               border-bottom-left-radius: 9px; border-bottom-right-radius: 9px; }}
#dropMarker {{ background: {t['accent']}; border-radius: 2px; }}

QPushButton, QToolButton {{ background: transparent; border: 1px solid {t['line2']};
               border-radius: 14px; padding: 6px 14px; color: {t['text']}; }}
QPushButton:hover, QToolButton:hover {{ border-color: {t['muted']}; }}
QPushButton:disabled, QToolButton:disabled {{ color: {t['muted']}; border-color: {t['line']}; }}
QPushButton:checked {{ border-color: {t['accent']}; }}
QPushButton#primaryButton {{ background: {t['accent']}; border-color: {t['accent']};
               color: {t['onAccent']}; font-weight: 600; }}
QPushButton#primaryButton:disabled {{ background: {t['card']}; border-color: {t['card']};
               color: {t['muted']}; }}
QToolButton#primaryTool {{ background: {t['accent']}; border-color: {t['accent']};
               color: {t['onAccent']}; font-weight: 600; }}
QToolButton#primaryTool::menu-indicator {{ image: none; width: 0; }}
QPushButton#flatButton, QToolButton#flatButton {{ border: none; color: {t['text2']};
               padding: 6px 8px; }}
QPushButton#flatButton:hover, QToolButton#flatButton:hover {{ color: {t['text']}; }}
QPushButton#flatButton:disabled, QToolButton#flatButton:disabled {{ color: {t['muted']}; }}
QToolButton#diceButton {{ border: none; border-radius: 8px; padding: 5px 18px 5px 5px; }}
QToolButton#diceButton::menu-button {{ border: none; width: 14px; }}
QToolButton#diceButton::menu-arrow {{ image: url({img['chevron']}); width: 10px; height: 10px; }}
QToolButton#iconButton, QToolButton#toolButton {{ border: none; border-radius: 8px;
               padding: 5px; }}
QToolButton#iconButton:hover, QToolButton#toolButton:hover {{ background: {t['card']}; }}
QToolButton#iconButton:checked, QToolButton#toolButton:checked {{ background: {t['card']}; }}
QToolButton#iconButton::menu-indicator, QToolButton#tile::menu-indicator {{ image: none;
               width: 0; }}
QToolButton#removeButton, QToolButton#resetButton {{ background: transparent; border: none;
               color: {t['muted']}; padding: 2px 4px; }}
QToolButton#removeButton:hover, QToolButton#resetButton:hover {{ color: {t['text']}; }}
QToolButton#smallButton {{ padding: 4px 10px; font-size: 11px; border-radius: 11px; }}
QToolButton#stepButton {{ padding: 2px 8px; border-radius: 8px; }}
QToolButton#addEffect {{ border: none; color: {t['muted']}; padding: 4px 6px; }}
QToolButton#addEffect:hover {{ color: {t['text']}; }}

QPushButton#segment {{ border-radius: 14px; padding: 6px 14px; color: {t['text2']};
               border: 1px solid {t['line2']}; margin-right: 4px; }}
QPushButton#segment:checked {{ border-color: {t['accent']}; color: {t['text']};
               background: {_rgba(t['accent'], 0.08)}; }}

QComboBox {{ background: {t['inset']}; border: 1px solid {t['line2']}; border-radius: 9px;
               padding: 0 10px; min-height: 34px; color: {t['text']}; }}
QComboBox:hover {{ border-color: {t['muted']}; }}
QComboBox::drop-down {{ border: none; width: 26px; }}
QComboBox::down-arrow {{ image: url({img['chevron']}); width: 12px; height: 12px; }}
QComboBox QAbstractItemView {{ background: {t['card']}; border: 1px solid {t['line2']};
               selection-background-color: {t['line2']}; selection-color: {t['text']};
               outline: none; padding: 4px; }}
QLineEdit, QSpinBox, QDoubleSpinBox {{ background: {t['inset']}; border: 1px solid {t['line2']};
               border-radius: 9px; padding: 0 10px; min-height: 34px;
               selection-background-color: {t['accent']}; selection-color: {t['onAccent']}; }}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus {{ border-color: {t['accent']}; }}
QSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::up-button,
QDoubleSpinBox::down-button {{ width: 0; border: none; }}
QPlainTextEdit, QTextEdit, QTextBrowser, QListWidget, QTreeWidget, QTableWidget {{
               background: {t['inset']}; border: 1px solid {t['line']}; border-radius: 9px; }}
QListWidget::item:selected {{ background: {t['line2']}; color: {t['text']}; }}

QSlider {{ min-height: 22px; }}
QSlider::groove:horizontal {{ height: 4px; background: {t['line2']}; border-radius: 2px;
               margin: 0; }}
QSlider::sub-page:horizontal {{ height: 4px; background: {t['muted']}; border-radius: 2px; }}
QSlider::add-page:horizontal {{ height: 4px; background: {t['line2']}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {t['text']}; width: 6px; margin: -8px 0;
               border-radius: 3px; }}
QSlider::handle:horizontal:hover {{ background: #ffffff; }}
QSlider[keys="true"]::handle:horizontal {{ background: {t['accent']}; }}
QSlider#frameScrubber::sub-page:horizontal {{ background: {t['accent']}; }}

QCheckBox {{ spacing: 8px; }}
QCheckBox::indicator {{ width: 16px; height: 16px; image: url({img['check_off']}); }}
QCheckBox::indicator:checked {{ image: url({img['check_on']}); }}
QCheckBox#toggle::indicator {{ width: 30px; height: 18px; image: url({img['switch_off']}); }}
QCheckBox#toggle::indicator:checked {{ image: url({img['switch_on']}); }}

QToolButton#swatch {{ border: 1px solid {t['line2']}; border-radius: 6px; padding: 0; }}
QToolButton#swatchPinned {{ border: 2px solid {t['accent']}; border-radius: 6px; padding: 0;
               color: #ffffff; font-weight: 600; }}

#canvasToolbar {{ background: {_rgba(t['panel'], 0.94)}; border: 1px solid {t['line2']};
               border-radius: 12px; }}
#canvasToolbar QToolButton {{ background: transparent; border: none; padding: 4px 7px;
               border-radius: 7px; }}
#canvasToolbar QToolButton:hover, #canvasToolbar QToolButton:checked {{
               background: {t['card']}; }}
#canvasToolbar QToolButton#zoomPercent {{ background: {t['card']}; font-family: "JetBrains Mono",
               Consolas, monospace; font-size: 11px; }}
#playbackBar {{ background: {t['bg']}; border-top: 1px solid {t['line']}; }}
QToolButton#playButton {{ background: {t['accent']}; border: none; border-radius: 16px;
               min-width: 32px; min-height: 32px; padding: 0; }}
#loadingBar {{ background: {_rgba(t['panel'], 0.96)}; border: 1px solid {t['line2']};
               border-radius: 10px; }}
QProgressBar {{ background: {t['inset']}; border: none; border-radius: 3px; max-height: 6px;
               text-align: center; color: transparent; }}
QProgressBar::chunk {{ background: {t['accent']}; border-radius: 3px; }}
QProgressBar#renderBusy {{ border-radius: 2px; max-height: 4px; }}
QProgressBar#renderBusy::chunk {{ border-radius: 2px; }}
QStatusBar {{ background: {t['bg']}; color: {t['muted']}; border-top: 1px solid {t['line']}; }}
QStatusBar QLabel {{ color: {t['muted']}; }}
QStatusBar::item {{ border: none; }}
QMenu {{ background: {t['card']}; border: 1px solid {t['line2']}; border-radius: 10px;
               padding: 6px; }}
QMenu::item {{ padding: 7px 26px 7px 12px; border-radius: 6px; }}
QMenu::item:selected {{ background: {t['line2']}; }}
QMenu::item:disabled {{ color: {t['muted']}; }}
QMenu::separator {{ height: 1px; background: {t['line2']}; margin: 5px 6px; }}
QMenu::section {{ color: {t['muted']}; padding: 6px 10px 2px 10px; font-size: 10px;
               font-weight: 600; }}
QMenu::indicator {{ width: 14px; height: 14px; left: 6px; }}
QToolTip {{ background: {t['card']}; color: {t['text']}; border: 1px solid {t['line2']};
               padding: 5px 7px; border-radius: 6px; }}
QScrollBar:vertical {{ background: transparent; width: 9px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {t['line2']}; border-radius: 3px; min-height: 28px; }}
QScrollBar::handle:vertical:hover {{ background: {t['muted']}; }}
QScrollBar:horizontal {{ background: transparent; height: 9px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: {t['line2']}; border-radius: 3px; min-width: 28px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
QTabWidget::pane {{ border: none; }}
QTabBar::tab {{ background: transparent; color: {t['muted']}; padding: 8px 14px; border: none;
               border-bottom: 2px solid transparent; }}
QTabBar::tab:selected {{ color: {t['text']}; border-bottom: 2px solid {t['accent']}; }}

#pill {{ border-radius: 13px; padding: 5px 12px; }}
#themeCard {{ background: {t['card']}; border: 2px solid transparent; border-radius: 12px; }}
#themeCard[selected="true"] {{ border-color: {t['accent']}; }}
#newThemeCard {{ background: transparent; border: 1px dashed {t['line2']}; border-radius: 12px; }}
#effectTile {{ background: {t['card']}; border: 2px solid transparent; border-radius: 12px; }}
#effectTile[selected="true"] {{ border-color: {t['accent']}; }}
#effectTile:hover {{ border-color: {t['line2']}; }}
#familyRow {{ background: transparent; border: none; border-radius: 8px; padding: 7px 10px;
               text-align: left; }}
#familyRow:checked {{ background: {t['card']}; }}
#colorRow {{ background: transparent; border: 1px solid transparent; border-radius: 8px;
               text-align: left; padding: 4px 8px; }}
#colorRow:checked {{ border-color: {t['accent']}; }}
#sideLabel {{ color: {t['muted']}; font-size: 10px; font-weight: 600; }}

#paramValue[changed="true"] {{ color: {t['accent']}; }}
QLineEdit#valueEdit {{ min-height: 20px; padding: 0 4px; border-radius: 6px;
               font-family: "JetBrains Mono", Consolas, monospace; font-size: 11px; }}
QPushButton[kbfocus="true"], QToolButton[kbfocus="true"], QComboBox[kbfocus="true"],
QPushButton#segment[kbfocus="true"], QToolButton#swatch[kbfocus="true"],
QToolButton#smallButton[kbfocus="true"], QToolButton#stepButton[kbfocus="true"] {{
               border-color: {t['accent']}; }}
QPushButton#primaryButton[kbfocus="true"], QToolButton#primaryTool[kbfocus="true"],
QPushButton#segment[kbfocus="true"]:checked {{ border-color: {t['text']}; }}
QToolButton#iconButton[kbfocus="true"], QToolButton#toolButton[kbfocus="true"] {{
               border: 1px solid {t['accent']}; padding: 4px; }}
QPushButton#flatButton[kbfocus="true"], QToolButton#flatButton[kbfocus="true"] {{
               border: 1px solid {t['accent']}; padding: 5px 7px; }}
QToolButton#diceButton[kbfocus="true"] {{ border: 1px solid {t['accent']};
               padding: 4px 17px 4px 4px; }}
QToolButton#addEffect[kbfocus="true"] {{ border: 1px solid {t['accent']}; padding: 3px 5px; }}
QToolButton#removeButton[kbfocus="true"], QToolButton#resetButton[kbfocus="true"] {{
               border: 1px solid {t['accent']}; padding: 1px 3px; }}
#cardHeader QToolButton[kbfocus="true"] {{ border: 1px solid {t['on']}; padding: 5px; }}
#canvasToolbar QToolButton[kbfocus="true"] {{ border: 1px solid {t['accent']}; padding: 3px 6px; }}
#familyRow[kbfocus="true"] {{ border: 1px solid {t['accent']}; padding: 6px 9px; }}
QCheckBox[kbfocus="true"] {{ color: {t['accent']}; }}
"""
    return s + fam
