# Effects Engine (E²)

A Windows desktop app for creative image effects: dithering, palettes, halftone, glitch, glow and more, in an editable effect stack with live preview and full-resolution export.

**Status:** v1.0.0: images, plus animated GIFs, image sequences, moving-picture animation and video with time effects.

## Use the Windows app

Unzip `EffectsEngine-<version>-win64.zip` and run `EffectsEngine\EffectsEngine.exe`: no Python needed. See the [user guide](docs/USER_GUIDE.md). Bundled open-source software and licences: [docs/THIRD_PARTY.md](docs/THIRD_PARTY.md).

## Developer setup (Windows, PowerShell)

Requires Python 3.14 (64-bit).

```powershell
py -3.14 -m venv .venv
```
```powershell
.\.venv\Scripts\python -m pip install -r requirements-dev.txt
```
```powershell
.\.venv\Scripts\python -m pytest -q
```

Always run commands with `.\.venv\Scripts\python`, not the bare `py` launcher.

## Command line

Render one image with a settings file or a preset (the format comes from the extension; `.svg` works for flat-color results):

```powershell
.\.venv\Scripts\python -m engine.cli render assets\test.jpg --preset example-neon-ridgeline --out out\neon.png
```

Animated GIFs, folders of numbered images and settings with an `animate` block (a still made to move) render frame by frame: a `.gif` output writes an animated GIF, `--sequence` a folder of PNG frames, `--frame N` one frame:

```powershell
.\.venv\Scripts\python -m engine.cli render tests\data\anim.gif --settings tests\data\p4_bayer_palette.json --out out\p17.gif
```
```powershell
.\.venv\Scripts\python -m engine.cli render assets\test.jpg --settings tests\data\p17_animate_wave.json --out out\p17_anim.gif --scale 0.5
```

Videos (MP4, MOV, WebM …) stream frame by frame; an `.mp4` output writes H.264 with the clip's sound. `--start`/`--end` trim (frame numbers), `--crf` sets the quality (0–51, default 18), `--no-audio` leaves the sound out:

```powershell
.\.venv\Scripts\python -m engine.cli render tests\data\clip.mp4 --settings tests\data\p4_bayer_palette.json --out out\p18.mp4
```

Render a folder with one stack (exit code 1 when some files fail; see `batch_log.txt`):

```powershell
.\.venv\Scripts\python -m engine.cli batch path\to\photos --settings tests\data\p3_palette4.json --out out\batch
```

Time every effect at preview and full resolution:

```powershell
.\.venv\Scripts\python -m engine.cli bench --all
```

`list` shows every effect and `presets` every preset. Generated files go to `out\` (ignored by git).

## Run the app

```powershell
.\.venv\Scripts\python main.py
```

Open an image with **Open**, drag and drop, or paste (Ctrl+V). Pick a method or effect in the **Effects** tab, adjust the picture's tone in **Source**, stack and reorder layers in **Stack**, or start from a look in **Presets**. **Save** exports at full resolution in the chosen format (⚙ for options), **Copy** puts the result on the clipboard, and the sidebar menu has **Batch export…**. You can also pass an image: `main.py path\to\image.jpg`.

Logs go to `%APPDATA%\EffectsEngine\logs`.

Offscreen self-check (loads, builds a stack, applies a preset, exports `out\smoke.png`, copies to the clipboard):

```powershell
$env:QT_QPA_PLATFORM='offscreen'; .\.venv\Scripts\python main.py assets\test.jpg --smoke-test; Remove-Item Env:QT_QPA_PLATFORM
```

## Build the Windows app

```powershell
powershell -ExecutionPolicy Bypass -File tools\build_windows.ps1
```

This makes `dist\EffectsEngine\EffectsEngine.exe` (PyInstaller, one folder) and `dist\EffectsEngine-<version>-win64.zip`. Test the build and release with [docs/RELEASE.md](docs/RELEASE.md).

## Licence

Effects Engine is free software under the [GNU General Public License v3.0](LICENSE) or (at your option) any later version. It comes with no warranty. The Windows build also bundles third-party software under its own licences: see [docs/THIRD_PARTY.md](docs/THIRD_PARTY.md).
