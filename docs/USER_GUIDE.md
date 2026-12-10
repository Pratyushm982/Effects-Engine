# Effects Engine (E²): user guide

Effects Engine turns photos into dithered, printed, glitched or glowing pictures. You build a stack of effects, see a live preview, and export at full resolution.

## Install and start

1. Unzip `EffectsEngine-<version>-win64.zip` anywhere you can write to, for example `Documents\EffectsEngine`. No installer and no Python are needed.
2. Run `EffectsEngine\EffectsEngine.exe`.

Windows SmartScreen may say "Windows protected your PC" because the app is not code-signed. Click **More info → Run anyway** if you trust where you got the zip.

On the very first start, the app prepares its effects in the background (up to a minute on a typical PC). Effects you use during that time may take a moment the first time. Later starts are quick.

Requirements: 64-bit Windows 10 or 11, 4 GB RAM (8 GB or more for photos above 20 MP).

## The window

- **Canvas** (left): the preview. Drop an image on it, paste one (Ctrl+V), or click **Open**.
- **Sidebar** (right), four tabs:
  - **Source**: the photo's tone and color (levels, gamma, brightness, contrast, shadows/midtones/highlights, hue, saturation, invert).
  - **Effects**: pick a dither method or an effect, choose a palette or gradient, and set its parameters. The ⚄ button shuffles the layer's settings; its arrow menu has **Shuffle settings**, **Random colors**, **Random method** and **Variations…** (a grid of six takes on the current layer).
  - **Stack**: every layer in order. Reorder, hide, delete, set a layer's blend mode and opacity.
  - **Presets**: ready-made looks (print, riso, CRT, VHS, terminal text, glow …). Click one to apply it; save your own stack as a preset.
- **Bottom bar**: Open, Animate, Copy result, the export format, ⚙ export options, Save.
- **Canvas toolbar** (top-right of the canvas): pixel inspector, compare with the original, split view.

## Shape Dither

**Shape Dither** (Effects tab, *Print & dots*) redraws the picture as a grid of shapes.

- **One shape, sized by tone**: pick a shape (circle, square, diamond, triangle, hexagon, star, sparkle, heart, plus, cross, ring, line, moon, drop, flower). *Smallest* and *Largest* set its size in the lightest and darkest areas; above 100% shapes overlap.
- **A shape per tone band**: the tones are split into 2–6 bands, light to dark (dark to light on a *Dark* background). Drag the handles on the *Band ranges* bar to choose which tones each band covers; double-click the bar to split it evenly again. Each band has its own section:
  - *Shape* and *Size* (*None* leaves the band empty);
  - *Turn*: extra rotation for just this band;
  - *Mix in*: a second shape scattered at random through the band, on *Mix share* of its cells. With *Shape* set to *None*, this leaves the rest of the band empty, for sparse sprinkles;
  - *Color*, when *Color per band* is on.
- **Custom shapes**: three slots, *Custom 1–3*, usable anywhere a shape is picked. Type up to 4 letters or symbols (♥ ★ ✿ ♪ …), or click **…** to pick an image (PNG/JPG/WebP). A picture with transparency uses its opaque part; one without uses its dark part (*Invert images* flips that).
- *Cell size*, *Layout* (grid or offset rows), *Orientation* (fixed angle, random, or following the picture's edges), *Position jitter* and *Size jitter* set how the shapes are laid out. *Edges*: Crisp keeps only the chosen colors (SVG export works); Smooth anti-aliases them.

## Export

**Save** (Ctrl+S) renders the full-resolution image. Formats: PNG, JPG, WebP, BMP, TIFF, and SVG for flat-color results (dithers with a palette). ⚙ **Export options** sets quality, PNG bit depth, DPI, an integer upscale (×1–×8, keeps dots crisp) and a transparent background.

**Batch export** (Ctrl+B) applies the current stack to a folder of images.

## Animation: GIFs, image sequences and moving pictures

- **Open an animated GIF** like any image: a playback bar appears under the picture with ▶ play/pause (Space), a frame slider and the frame number. Every frame gets the same stack.
- **Open image sequence…** (sidebar menu) opens a folder of numbered images (`frame1.png`, `frame2.png` … `frame10.png` are taken in number order). All frames must be the same size.
- **Animate** (bottom bar) makes a still picture move: set **Frames** in one loop and **fps**. **Motion…** picks settings that move through the loop: *Wave* goes from Start to End and back, *Ramp* goes from Start to End (seamless when both ends look the same, such as Hue −180 to 180). Line methods with **Flow** set (Wave Scanlines, Wavy Lines, Rings, Spiral) also slide by one line per loop. Loops are seamless: the frame after the last one is the first.
- **Stable noise / Moving noise**: with Stable, grain, noise and glitches stay put from frame to frame; with Moving they change every frame.
- **Export animation** (playback bar): an **Animated GIF…** (keeps each frame's duration and the loop setting; one palette for the whole GIF, or *a palette per frame* for changing pictures) or a **PNG sequence…** (one file per frame in a new folder). *Half size* renders smaller. The progress window has **Cancel**, which leaves no half-written files.
- **Save** writes the frame on screen. Stack files keep the animation settings.
- Only the frame on screen is rendered, so a heavy stack plays slower than its fps in the window; the exported GIF has the right timing.
- GIFs have at most 256 colors per frame. A dither with a palette keeps its exact colors; photos are reduced to 256. Frames that are exactly the same as the one before are stored once (they play the same).

## Video

- **Open image or video…** (Ctrl+O) also opens MP4, MOV, M4V, WebM, MKV and AVI files. The playback bar plays and scrubs the clip; every frame gets the stack. Scrubbing jumps straight to a frame; playing in order is smoother.
- **In / Out** (playback bar) trim the clip: go to the first frame you want and press **In**, then to the last and press **Out**. Exports use that range; *Use the whole clip* (Export animation menu) clears it.
- **Export animation → Video (MP4)…** (also in the sidebar menu) writes an H.264 MP4 that plays everywhere. *MP4 quality*: Best (larger file), Good, or Smaller file. *Keep the video's sound* copies the clip's sound (trimmed to In/Out). The progress window shows the time left and has **Cancel**, which leaves no half-written file. An animated still or a GIF can be exported as MP4 too.
- A clip can also be exported as a GIF (up to 1000 frames; *Half size* helps) or a PNG sequence.
- MP4 needs even sizes: a picture with an odd width or height loses its last column or row.
- **Time effects** (Effects tab, *Time* group) remember the frames before: **Trails** (moving things leave a fading trail), **Afterglow** (bright parts keep glowing), **Strobe** (hold frames for a choppy look, flashes) and **Datamosh** (motion smears the old picture, like a broken video). They work in a video, GIF or animation, played or exported in order; on a still picture they do nothing.
- Long clips take time: each frame is rendered at full size. Try settings on a short In/Out range first.

## Keyboard shortcuts

| Keys | Action |
|---|---|
| Ctrl+O | Open image or video |
| Ctrl+V | Paste image |
| Ctrl+S | Export image |
| Ctrl+Shift+C | Copy result to the clipboard |
| Ctrl+B | Batch export |
| Space | Play / pause an animation |
| Ctrl+Z / Ctrl+Y (Ctrl+Shift+Z) | Undo / redo |
| Ctrl+Shift+O / Ctrl+Shift+S | Open / save a stack file |
| Ctrl+0 / Ctrl+1 | Fit / actual size |
| Ctrl+= / Ctrl+- | Zoom in / out |
| \ (hold) | Show the original |
| F11 / Esc | Full-screen preview / leave it |
| Ctrl+Q | Quit |

## Large images

Images above 50 megapixels ask whether to downscale first, because the effects need several copies of the picture in memory. Images above about 179 megapixels can't be opened at all (an image-library safety limit).

## Your files

| What | Where |
|---|---|
| Your presets, palettes and gradients | `%APPDATA%\EffectsEngine\` |
| Log file (attach it to bug reports) | `%APPDATA%\EffectsEngine\logs\effects_engine.log` |
| Compiled-effects cache (safe to delete) | `%LOCALAPPDATA%\EffectsEngine\numba_cache` |

To uninstall, delete the app folder, and these folders too if you don't want to keep your presets.

## If something goes wrong

- An unexpected error shows a dialog with the log file's path; the app keeps running. Send that log with a short note of what you were doing.
- If effects are slow after an update, delete the compiled-effects cache folder; the app rebuilds it.
- Licences of the bundled open-source software are in the `licenses` folder next to the exe, and in **About** (the **?** button).
