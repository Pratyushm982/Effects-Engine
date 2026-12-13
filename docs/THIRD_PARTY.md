# Third-party software

Effects Engine's own code is licensed under the GPL-3.0-or-later (`LICENSE` in the repo and next to the exe). The projects below keep their own licences.

The Windows build of Effects Engine bundles the projects below. Their full licence texts are copied into `licenses\` next to `EffectsEngine.exe` by `tools\build_windows.ps1` (from each package's own licence files), and the About dialog lists them. Keep this list, `ui/about.py` (`THIRD_PARTY`) and `packaging/build_helpers.py` (`BUNDLED`) in step when a dependency changes.

| Project | Version | Used for | Licence | Notes |
|---|---|---|---|---|
| Python (CPython) | 3.14.3 | runtime | PSF License 2.0 | Python's Windows `LICENSE.txt` also covers the libraries in its build (OpenSSL, libffi, zlib …). |
| Qt 6 (via PySide6-Essentials) | 6.12.1 | user interface | LGPL-3.0 | QtCore, QtGui, QtWidgets and their plugins, used as separate DLLs (see below). |
| PySide6-Essentials, Shiboken6 | 6.12.1 | Qt for Python | LGPL-3.0 | The wheels ship only the commercial-licence notice; the LGPL-3.0 and GPL-3.0 texts are in `licenses\` (`packaging/licenses/`). |
| NumPy | 2.5.5 | image arrays | BSD-3-Clause | Also bundles OpenBLAS (BSD-3-Clause) and small parts under 0BSD, MIT, Zlib and CC0 (each file copied). |
| OpenCV (opencv-python-headless) | 5.1.0.95 | filters, color conversion, image files | Apache-2.0 | The wheel bundles third-party libraries, including FFmpeg under LGPL-2.1 (`LICENSE-3RD-PARTY.txt`). |
| Pillow | 13.0.0 | image files, glyph rendering | MIT-CMU (HPND) | Bundles libjpeg-turbo, libpng, zlib, libtiff, libwebp, FreeType and others (listed in its `LICENSE`). |
| uharfbuzz (HarfBuzz) | 0.57.0 (HarfBuzz 15.0.0) | shaping and drawing Hindi syllables for Devanagari Art (Phase 19, D51) | uharfbuzz: Apache-2.0; HarfBuzz: "Old MIT" | The wheel builds HarfBuzz into `uharfbuzz\_harfbuzz.pyd`; its own `LICENSE` is copied, HarfBuzz's licence is `HARFBUZZ-COPYING.txt` (from the 15.0.0 sources), and `HARFBUZZ-NOTICE.txt` explains both. |
| Numba | 0.68.1 | compiled kernels | BSD-2-Clause | `LICENSES.third-party` lists code it includes. |
| llvmlite (LLVM) | 0.50.0 | Numba's compiler | BSD-2-Clause; LLVM: Apache-2.0 WITH LLVM-exception | |
| imageio-ffmpeg | 0.8.2 | video in and out (Phase 18) | BSD-2-Clause | Python wrapper; it ships the FFmpeg program below. |
| FFmpeg (program) | 9.0.2 (gyan.dev "essentials" build, from the imageio-ffmpeg wheel) | video decoding and encoding (H.264 via x264) | GPL-3.0 (built with `--enable-gpl --enable-version3`, includes x264, x265 and others) | A separate program (`_internal\imageio_ffmpeg\binaries\ffmpeg-win-x86_64-v9.0.2.exe`) that the app starts as a process; see below. |

Build tools (not shipped): PyInstaller 6.22.3 (GPL-2.0 with the bootloader exception, which allows distributing the built app under any licence), Inno Setup 6.7.3 for the installer (its own free licence, which allows distributing installers made with it) and pytest.

## Qt and the LGPL

Qt and PySide6 are used under the LGPL-3.0. The build is one-folder (D42): the Qt and PySide6 DLLs and `.pyd` modules sit unmodified in `_internal\PySide6\`, so a user can replace them with their own compatible build. We don't modify Qt or PySide6. If a release ever has to change that (static linking, a single-file exe, modified Qt), revisit this section first.

## FFmpeg and the GPL (D44)

Video needs an ffmpeg program. The one bundled by imageio-ffmpeg is a GPL-3.0 build (it includes the x264 H.264 encoder, which is GPL). Effects Engine does not link to it: it ships the unmodified `ffmpeg-…exe` as a separate program and talks to it through pipes (frames in, frames out), which the GPL treats as aggregation, so the rest of the app keeps its own licence. What the GPL asks of us when we distribute it:

- ship the GPL-3.0 text (`licenses\GPL-3.0.txt`) and a notice saying what the program is and where its source is (`licenses\FFMPEG-NOTICE.txt`, from `packaging/licenses/`);
- make the corresponding source available: FFmpeg 9.0.2 from https://ffmpeg.org/releases/ and the build scripts/configuration from https://www.gyan.dev/ffmpeg/builds/. For a public release, also attach the FFmpeg 9.0.2 source archive to the release, so the source stays available from the same place as the binary.

`licenses\FFMPEG-NOTICE.txt` also lists the build's full configuration (the external libraries compiled in) and the archived gyan.dev package, whose README gives the library versions.

**The remaining gap (checked 2026-12-11).** The program is a static build. Strictly, its "corresponding source" is FFmpeg *plus* the source of every library compiled into it (x264, x265, libvpx, libaom, opus …, about 45). gyan.dev publishes the FFmpeg commit and the library names, but hosts no library source. So attaching the FFmpeg archive covers the main part, and the notice points to everything else. Fully closing the gap needs one of the following:

1. **Mirror every library's source** at the exact versions in the build's README and attach them to the release. This is complete, but it is a lot of work and hundreds of MB for each release.
2. **Don't ship ffmpeg in the public zip.** Video stays available for users who download ffmpeg themselves; the app would need a "Locate ffmpeg…" setting (a small code change). We carry no GPL duty, and the zip shrinks by about 105 MB.
3. **Ship a smaller LGPL build that encodes H.264 with Windows' own encoder** (`h264_mf`, Media Foundation; the bundled build has it too). This needs an LGPL ffmpeg build from elsewhere (a new binary to vet) and a code change in the exporter. Media Foundation encodes by bitrate, not quality (no CRF), and its output is somewhat lower quality than x264's.
4. **Build our own minimal ffmpeg** (only the decoders and muxers we use, plus x264). Then the corresponding source is two archives: FFmpeg and x264. This needs an MSYS2 toolchain and repeating the build for each update.

**Decision (D47, 2026-12-11): option B. Keep the bundled ffmpeg** and attach the FFmpeg source archive to every release that ships it. The library sources are pointed to (above), not mirrored; the owner accepts that small remaining risk. Options 1–4 stay here in case this is revisited. GPL duties apply only when the zip is given to someone else; personal use carries none.

Users can replace the program: set `IMAGEIO_FFMPEG_EXE` to another `ffmpeg.exe` before starting the app.

## Fonts

The interface uses three fonts bundled in `ui/resources/fonts`, all under the SIL Open Font License 1.1 (free to bundle with any software; the licence texts ship in `licenses\`):

| Font | Version / source | Used for | Licence file |
|---|---|---|---|
| Inter (Regular, Medium, SemiBold) | 4.1, github.com/rsms/inter | all interface text | `OFL-Inter.txt` |
| Space Grotesk (Bold) | github.com/floriankarsten/space-grotesk | app and window titles | `OFL-SpaceGrotesk.txt` |
| JetBrains Mono (Regular) | github.com/JetBrains/JetBrainsMono | slider values, sizes | `OFL-JetBrainsMono.txt` |

The ASCII and Shape dithers and Devanagari Art rasterise glyphs from fonts already installed with Windows at run time: Consolas, Segoe UI Symbol (typed shape characters, and ASCII characters Consolas lacks) and Nirmala UI (Hindi letters). Nothing derived from them is stored or shipped.

## Our own assets

The E² icon (`ui/resources/e2.ico`, `e2.png`) is drawn by `packaging/make_icon.py` from the letter shape in `packaging/e2_letter.png`, the project owner's own letter design. The sample picture used for effect and preset previews (`ui/resources/preview.jpg`, a square crop) , the test picture (`tests/data/sample.jpg`, 1920 × 1442) and the small colour-washed batch test pictures (`tests/data/batch`) are copies of a full-moon photo from Unsplash (https://unsplash.com/photos/full-moon-photography-uIf6H1or1nE), used under the Unsplash License (free to use and modify, no attribution required). Palettes, gradients, presets and the blue-noise texture in `engine/data` and `engine/presets` are our own (the blue noise is generated by `tools/gen_blue_noise.py`).
