<div align="center">

# Effects Engine (E²)

Turn photos into dithered, printed, glitched or glowing pictures on Windows, with a live preview and full-resolution export.

[![Release](https://img.shields.io/github/v/release/Pratyushm982/photo-edit?color=c6e86b)](https://github.com/Pratyushm982/photo-edit/releases)
[![Windows](https://img.shields.io/badge/Windows-10%20%7C%2011-0078D6?logo=windows&logoColor=white)](#-download-and-install)
[![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-GPL--3.0-blue)](LICENSE)

[Download](#-download-and-install) •
[Tour](#-a-quick-tour) •
[Features](#-what-it-can-do) •
[How it works](#-how-it-works) •
[Command line](#-command-line) •
[Work on it](#-work-on-it) •
[Docs](#-documentation) •
[Built on](#-built-on) •
[Licence](#-licence)

<img src="docs/images/main-window.png" width="100%" alt="Effects Engine main window with a halftone effect on a photo of the moon">

</div>

## What it is

Effects Engine is a desktop app for making images look like something else: newspaper halftone, a 1-bit dither, a riso print, an old CRT, a glitched VHS frame, ASCII or Hindi text. You open a picture, stack effects on it like layers, tune each one with sliders while the preview updates, and save the result at full size.

It runs entirely on your computer. Nothing is uploaded. Besides still images it also handles animated GIFs, image sequences and video, and it can animate a still picture.

## ⬇ Download and install

Get the app from the **[Releases page](https://github.com/Pratyushm982/photo-edit/releases)**. You don't need Python. Don't use GitHub's green **Code → Download ZIP** button: that gives you the source code, not the app.

| Download | What to do |
|---|---|
| `EffectsEngine-<version>-win64-setup.exe` (recommended) | Run it. Choose **for me only** (no admin needed) or **for all users**. It adds a Start menu entry. Uninstall it from **Settings → Apps**. |
| `EffectsEngine-<version>-win64.zip` (portable) | Unzip it anywhere you can write to and run `EffectsEngine\EffectsEngine.exe`. To remove it, delete the folder. |

- The app isn't code-signed yet, so Windows may say *"Windows protected your PC"*. Click **More info → Run anyway**.
- The first start takes a little longer while the effects are compiled in the background. Later starts are quick.
- Requirements: 64-bit Windows 10 or 11 and 4 GB RAM (8 GB for photos above 20 MP).
- Your presets, palettes and themes are kept in `%APPDATA%\EffectsEngine`.

## 🧭 A quick tour

**1. Open a picture.** Use **Open**, drag and drop, or paste (Ctrl+V). The preview fills the left side. The floating toolbar has zoom, split view, show-original and a pixel inspector.

**2. Add effects as layers.** **Add effect** opens a browser of all 85 effects, grouped into families, each with a preview. Every effect becomes a card in **Effect layers**. You can open several cards at once, drag them to reorder, hide them, duplicate them, and set each one's blend mode and strength. The **Source** card at the top sets the photo's tone before any layer.

<img src="docs/images/add-effect.png" width="100%" alt="Add effect browser showing the error diffusion family">

**3. Or start from a look.** **Presets** shows ready-made looks (print, riso, CRT, VHS, terminal text, glow and more) on the same sample picture. Click one to try it and **Done** to keep it. You can save, import and export your own. **Randomize** shuffles the active layer, and **Variations** shows four random takes to pick from.

<img src="docs/images/presets.png" width="100%" alt="Presets window with a grid of looks applied to the moon photo">

**4. Export.** **Export** renders the full-resolution image, **Copy** puts it on the clipboard, and **Batch export** runs the same stack over a whole folder.

**5. Make it yours.** **Appearance** has seven themes, and you can build and save your own. The area around the picture always stays neutral grey, so a theme never changes how your image looks.

<img src="docs/images/themes.png" width="70%" alt="Appearance window with seven themes">

### Hindi text art: Devanagari Art (हिंदी)

Redraw a picture with real, properly formed Hindi letters: by tone with a letter set (consonants, vowels, barakhadi, conjuncts), or as a phrase such as सत्यमेव जयते repeated across the picture. The **अ** button gives you a letter grid, so no Hindi keyboard is needed.

<img src="docs/images/devanagari-art.png" width="100%" alt="Devanagari Art: the moon in green Hindi letters, with close-ups of the letters and of a repeated phrase in ink">

Every button, slider and shortcut is explained in the **[user guide](docs/USER_GUIDE.md)**.

## ✨ What it can do

| Area | What's included |
|---|---|
| **Dithering** (64 methods) | Error diffusion (Floyd–Steinberg, Atkinson, Jarvis–Judice–Ninke, Stucki, Ostromoukhov and more), noise and space-filling (blue noise, Riemersma, dot diffusion, Direct Binary Search), ordered and threshold (Bayer, clustered dot), patterns, halftone (AM, CMYK, riso, shape dither), lines and modulation, drawing, ASCII and Hindi (Devanagari) text art, glitch dithers |
| **Color** | Ink and paper, palettes taken from the picture, from another image, from a gradient or from the built-in library; color ranges you can drag; gradient maps |
| **Effects** (22) | Glow and bloom, chromatic aberration, CRT, VHS, pixel sort, grain, blur, edges, bevel, vignette, pixelate and more |
| **Layers** | An ordered stack with 14 blend modes, per-layer strength, show/hide, undo/redo, and stack files you can save and reopen |
| **Export** | PNG, JPG, WebP, BMP, TIFF, plus SVG for flat-color results. Integer upscale that keeps dots crisp, transparent background, DPI |
| **Motion** | Animated GIFs, numbered image sequences, video (MP4, MOV, WebM, MKV, AVI), seamless loops from a still picture, and time effects such as trails, afterglow, strobe and datamosh. Export to GIF, PNG frames or H.264 MP4 with sound |

## ⚙ How it works

```
 picture ──► Source (tone) ──► layer 1 ──► layer 2 ──► … ──► preview / export
                                 │           │
                          each layer = one effect + its settings + blend mode
```

- **The stack is just settings.** A stack is a list of effects with their settings, saved as JSON. Presets and stack files are the same thing, so a look made in the app renders the same way from the command line.
- **The engine and the app are separate.** `engine/` is pure Python (NumPy, OpenCV, Numba): image and settings in, image out. It never imports anything from the interface. `ui/` is the PySide6 (Qt) app and uses only the engine's public API.
- **Speed.** Per-pixel algorithms such as error diffusion are compiled with Numba, so the preview updates while you drag a slider. The preview renders at reduced size, and sizes are scaled so it matches the full-resolution export.
- **Effects are plug-ins.** Each effect is one Python file that declares its parameters. The engine finds it at start-up and the app builds its controls from those parameters, so adding an effect needs no interface code.
- **Repeatable.** All randomness is seeded, so the same settings always give the same picture.

## 💻 Command line

Everything the app renders can also be rendered from a terminal. After [setting up from source](#run-from-source):

```powershell
.\.venv\Scripts\python -m engine.cli render tests\data\sample.jpg --preset example-neon-ridgeline --out out\neon.png
```
```powershell
.\.venv\Scripts\python -m engine.cli render tests\data\clip.mp4 --settings tests\data\p4_bayer_palette.json --out out\clip.mp4
```
```powershell
.\.venv\Scripts\python -m engine.cli batch path\to\photos --settings tests\data\p3_palette4.json --out out\batch
```

The output format comes from the file extension (`.gif` writes an animated GIF, `.mp4` a video). Other commands: `list` (every effect), `presets` (every preset) and `bench --all` (time every effect). Add `--help` to any command for its options.

## 🛠 Work on it

### Run from source

Needs Windows, [Python 3.14 (64-bit)](https://www.python.org/downloads/windows/) and about 1.5 GB of disk for the libraries.

```powershell
git clone https://github.com/Pratyushm982/photo-edit.git
```
```powershell
cd photo-edit
```
```powershell
py -3.14 -m venv .venv
```
```powershell
.\.venv\Scripts\python -m pip install -r requirements-dev.txt
```
```powershell
.\.venv\Scripts\python main.py
```

Always run commands with `.\.venv\Scripts\python`, not the bare `py` launcher. You can pass an image to open: `main.py path\to\image.jpg`.

### Run the tests

```powershell
.\.venv\Scripts\python -m pytest -q
```

Every effect is checked automatically: valid defaults, correct output shape, no NaNs, input left untouched, the same seed gives the same result, a half-size preview matches the full render, and it stays within a time budget.

### Add an effect

An effect is one file. Scaffold it, fill in `apply()`, and it shows up in the app, the command line and the tests:

```powershell
.\.venv\Scripts\python tools\new_effect.py my_effect --stage effect --category "Light"
```

The step-by-step guide, with the rules every effect follows, is **[docs/ADDING_AN_EFFECT.md](docs/ADDING_AN_EFFECT.md)**.

### Where things live

| Folder | What's in it |
|---|---|
| `engine/` | The processing engine: `core/` (stack, pipeline, parameters), `dither/`, `effects/`, `color/`, `io/`, `presets/`, `cli.py` |
| `ui/` | The PySide6 desktop app |
| `tests/` | pytest suite and sample data |
| `tools/` | Effect scaffold, Windows build script, blue-noise generator |
| `packaging/` | PyInstaller spec, installer script, bundled licence texts |
| `main.py` | Starts the app |

### Build the Windows app

```powershell
powershell -ExecutionPolicy Bypass -File tools\build_windows.ps1
```

This creates `dist\EffectsEngine\EffectsEngine.exe`, the portable zip and, if [Inno Setup 6](https://jrsoftware.org/isinfo.php) is installed, the installer.

### Contributing

To suggest a change, fork the repository, make the change in your fork and open a pull request. To report a bug, open an issue and attach the log file from `%APPDATA%\EffectsEngine\logs\effects_engine.log`.

## 📚 Documentation

| Document | For |
|---|---|
| [User guide](docs/USER_GUIDE.md) | Every part of the app, animation and video, keyboard shortcuts, where your files are kept |
| [Adding an effect](docs/ADDING_AN_EFFECT.md) | Writing a new effect in one file |
| [Third-party software](docs/THIRD_PARTY.md) | What the Windows build bundles, and under which licences |

## 🙏 Built on

The code is our own, but several methods come from published research and open data:

- **Error-diffusion kernels**: the published Floyd–Steinberg, Jarvis–Judice–Ninke, Stucki, Burkes, Sierra, Stevenson–Arce and Atkinson kernels. The Diagonal, Kist, Pigeon, Shiau–Fan, Xot, 2-D and "false" Floyd–Steinberg tables follow the data published with the open-source [libdither](https://github.com/robertkist/libdither) library (data only).
- **Ostromoukhov**: V. Ostromoukhov, *A Simple and Efficient Error-Diffusion Algorithm*, SIGGRAPH 2001 (variable-coefficient table).
- **Direct Binary Search**: M. Analoui and J. Allebach. **Dot diffusion**: D. Knuth. **Riemersma dithering** along a Hilbert curve.
- **Color**: the [Oklab](https://bottosson.github.io/posts/oklab/) color space by Björn Ottosson for perceptual color matching; median cut, k-means and Xiaolin Wu's quantizer for extracting palettes.
- **Fonts** (SIL Open Font License): [Inter](https://github.com/rsms/inter), [Space Grotesk](https://github.com/floriankarsten/space-grotesk) and [JetBrains Mono](https://github.com/JetBrains/JetBrainsMono).
- **Hindi text shaping**: [HarfBuzz](https://harfbuzz.github.io/) through [uharfbuzz](https://github.com/harfbuzz/uharfbuzz), so matras and joined letters in Devanagari Art come out right.
- **Sample picture**: the full-moon photo used in previews and tests is from [Unsplash](https://unsplash.com/photos/full-moon-photography-uIf6H1or1nE) (Unsplash License).

The libraries the app runs on (Python, Qt/PySide6, NumPy, OpenCV, Numba, Pillow, HarfBuzz, FFmpeg) and their licences are listed in [docs/THIRD_PARTY.md](docs/THIRD_PARTY.md).

## 📄 Licence

Effects Engine is free software under the [GNU General Public License v3.0](LICENSE) or (at your option) any later version, with no warranty. The Windows build also bundles third-party software under its own licences: see [docs/THIRD_PARTY.md](docs/THIRD_PARTY.md).
