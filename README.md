# Effects Engine (E²)

A Windows desktop app for creative image effects: dithering, palettes, halftone, glitch, glow and more, in an editable effect stack with live preview and full-resolution export.

**Status:** v1.0.0: images, plus animated GIFs, image sequences, moving-picture animation and video with time effects.

## Download and use (no Python needed)

Open the [Releases page](https://github.com/Pratyushm982/photo-edit/releases) and pick one of the two downloads from the newest release. Don't use GitHub's green **Code → Download ZIP** button: that is the source code, not the app.

**Installer (recommended):** download `EffectsEngine-<version>-win64-setup.exe` and run it.

- It asks whether to install **for you only** (no admin password, goes into your own user folder) or **for all users** of the PC (needs admin).
- It adds the app to the Start menu, with an optional desktop shortcut.
- To remove it, use **Settings → Apps → Installed apps → Effects Engine → Uninstall**. Your presets and themes are kept.

**Zip (portable, nothing installed):** download `EffectsEngine-<version>-win64.zip` (about 180 MB).

- Unzip it anywhere you can write to, for example `Documents\EffectsEngine` (about 470 MB unzipped).
- Run `EffectsEngine\EffectsEngine.exe`. To remove it, delete the folder.

The app is not code-signed yet, so Windows may say "Windows protected your PC" when you run the installer or the app: click **More info → Run anyway**. The very first start takes a little longer while the effects are prepared.

Needs 64-bit Windows 10 or 11 and 4 GB RAM (8 GB or more for photos above 20 MP). Your presets and themes are kept in `%APPDATA%\EffectsEngine`. See the [user guide](docs/USER_GUIDE.md). Bundled open-source software and licences: [docs/THIRD_PARTY.md](docs/THIRD_PARTY.md).

## Run from the source code

For people who want to change the code, or if there is no release yet. Needs Windows, [Python 3.14 (64-bit)](https://www.python.org/downloads/windows/) with the `py` launcher, and about 1.5 GB of disk for the libraries.

1. Get the code: `git clone https://github.com/Pratyushm982/photo-edit.git` (or **Code → Download ZIP** and unzip it), then open PowerShell in that folder.
2. Make a private Python environment and install the libraries (once):

```powershell
py -3.14 -m venv .venv
```
```powershell
.\.venv\Scripts\python -m pip install -r requirements.txt
```

3. Start the app:

```powershell
.\.venv\Scripts\python main.py
```

## Contributing

Anyone can read and download this repository, but only the owner can change it. To suggest a change, fork the repository on GitHub, make the change in your fork, and open a pull request; to report a bug, open an issue and attach the log file (`%APPDATA%\EffectsEngine\logs\effects_engine.log`). Adding an effect needs no UI code: see [docs/ADDING_AN_EFFECT.md](docs/ADDING_AN_EFFECT.md).

## Developer setup (Windows, PowerShell)

Requires Python 3.14 (64-bit). This installs the libraries plus the test tools:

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
.\.venv\Scripts\python -m engine.cli render tests\data\sample.jpg --preset example-neon-ridgeline --out out\neon.png
```

Animated GIFs, folders of numbered images and settings with an `animate` block (a still made to move) render frame by frame: a `.gif` output writes an animated GIF, `--sequence` a folder of PNG frames, `--frame N` one frame:

```powershell
.\.venv\Scripts\python -m engine.cli render tests\data\anim.gif --settings tests\data\p4_bayer_palette.json --out out\p17.gif
```
```powershell
.\.venv\Scripts\python -m engine.cli render tests\data\sample.jpg --settings tests\data\p17_animate_wave.json --out out\p17_anim.gif --scale 0.5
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

Open an image with **Open**, drag and drop, or paste (Ctrl+V). Click **Add effect** to put an effect on as a layer, adjust the picture's tone in the **Source** card, open several layer cards at once and drag them to reorder, or start from a look in **Presets**. **Save** exports at full resolution in the chosen format (☀ for options), **Copy** puts the result on the clipboard, and the ☰ menu has **Batch export…**. **Appearance** switches between seven themes or makes your own. You can also pass an image: `main.py path\to\image.jpg`.

Logs go to `%APPDATA%\EffectsEngine\logs`.

Offscreen self-check (loads, builds a stack, applies a preset, exports `out\smoke.png`, copies to the clipboard):

```powershell
$env:QT_QPA_PLATFORM='offscreen'; .\.venv\Scripts\python main.py tests\data\sample.jpg --smoke-test; Remove-Item Env:QT_QPA_PLATFORM
```

## Build the Windows app

```powershell
powershell -ExecutionPolicy Bypass -File tools\build_windows.ps1
```

This makes `dist\EffectsEngine\EffectsEngine.exe` (PyInstaller, one folder), `dist\EffectsEngine-<version>-win64.zip` and the installer `dist\EffectsEngine-<version>-win64-setup.exe`. The installer needs [Inno Setup 6](https://jrsoftware.org/isinfo.php) (`winget install JRSoftware.InnoSetup`); without it the build skips that step. The installer script is `packaging\installer.iss`.

## Licence

Effects Engine is free software under the [GNU General Public License v3.0](LICENSE) or (at your option) any later version. It comes with no warranty. The Windows build also bundles third-party software under its own licences: see [docs/THIRD_PARTY.md](docs/THIRD_PARTY.md).
