# Release checklist (Windows)

Run from the repo root in PowerShell. Nothing is pushed, tagged or uploaded without the owner's go-ahead.

## 1. Prepare

- [ ] Working tree clean except intentional changes (`git status`).
- [ ] Bump `__version__` in `engine/version.py` (semantic versioning: patch for fixes, minor for new effects or options, major for settings-file breaks).
- [ ] If dependencies changed: pin them in `requirements*.txt`, update `docs/THIRD_PARTY.md`, `ui/about.py` (`THIRD_PARTY`) and `packaging/build_helpers.py` (`BUNDLED`).
- [ ] If the icon changed: `.\.venv\Scripts\python packaging\make_icon.py`.

## 2. Test from source

```powershell
.\.venv\Scripts\python -m pytest -q
```
```powershell
$env:QT_QPA_PLATFORM='offscreen'; .\.venv\Scripts\python main.py assets\test.jpg --smoke-test; Remove-Item Env:QT_QPA_PLATFORM
```

## 3. Build

```powershell
powershell -ExecutionPolicy Bypass -File tools\build_windows.ps1
```

Produces `dist\EffectsEngine\EffectsEngine.exe` and `dist\EffectsEngine-<version>-win64.zip` (about 3 minutes). A warning that `tbb12.dll` can't be found is expected: Numba's optional TBB threading layer isn't installed and Numba uses its own instead.

## 4. Test the build

The exe is a windowed app, so pipe it (`| Out-Host`) to make PowerShell wait for it and set `$LASTEXITCODE`:

```powershell
$env:QT_QPA_PLATFORM='offscreen'; .\dist\EffectsEngine\EffectsEngine.exe assets\test.jpg --smoke-test | Out-Host; "exit $LASTEXITCODE"; Remove-Item Env:QT_QPA_PLATFORM
```
```powershell
powershell -ExecutionPolicy Bypass -File tools\measure_startup.ps1 -Runs 3
```

- [ ] Smoke test exits 0 and says `(frozen)`.
- [ ] Start to window < 8 s.
- [ ] Zip < 400 MB.
- [ ] Unzip into a new folder (a path with a space in it) and run it from there: open an image, apply three presets, export PNG and SVG, open About and **Open licence folder**.
- [ ] Clean first run: delete `%LOCALAPPDATA%\EffectsEngine\numba_cache`, start, and check effects work while the warm-up runs.
- [ ] Microsoft Defender scan of the folder is clean:
  ```powershell
  & "$env:ProgramFiles\Windows Defender\MpCmdRun.exe" -Scan -ScanType 3 -File "$PWD\dist\EffectsEngine" -DisableRemediation
  ```
- [ ] Open a video (`tests\data\clip.mp4`), set In/Out, export an MP4 with sound and play it in the Windows player.
- [ ] Ideally, also test on a second PC with no Python installed.

## 5. Record and publish (only with the owner's go-ahead)

- [ ] Note version, zip size, start time and test results in `docs/PROGRESS.md`; commit "Release <version>".
- [ ] Tag `v<version>`, push, and attach the zip to a GitHub release with short notes (new effects, fixes, known issues, the SmartScreen note from the user guide).
- [ ] FFmpeg (GPL-3.0, D44): attach the FFmpeg source archive of the bundled version to the same release, so the source is offered from the same place as the binary. Check that `licenses\FFMPEG-NOTICE.txt` names the bundled version. This applies to a public GitHub release. A zip given privately to a friend also counts as distributing it, so give them the source archive too.

  Download the source into `out\release\` (not committed):
  ```powershell
  New-Item -ItemType Directory -Force out\release | Out-Null; Invoke-WebRequest https://ffmpeg.org/releases/ffmpeg-9.0.2.tar.xz -OutFile out\release\ffmpeg-9.0.2.tar.xz
  ```
  Then create the release with both files (needs the GitHub CLI, `gh auth login` once):
  ```powershell
  gh release create v1.0.0 dist\EffectsEngine-1.0.0-win64.zip out\release\ffmpeg-9.0.2.tar.xz --title "Effects Engine 1.0.0" --notes-file out\release\notes.md
  ```
  What this covers and what it doesn't: see "FFmpeg and the GPL" in `docs/THIRD_PARTY.md`.

## Known limits of the build

- Not code-signed: SmartScreen warns on first launch, and some antivirus products may flag an unsigned PyInstaller app. Signing needs a code-signing certificate (a cost, the owner's decision).
- One-folder build (D42): about 360 MB unpacked. A single-file exe would unpack to a temp folder on every start (slow, and more antivirus flags) and make the LGPL Qt DLLs harder to replace.
- No installer: an Inno Setup installer is optional and needs the owner's OK (it is an external tool).
