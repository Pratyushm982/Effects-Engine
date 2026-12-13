# Effects Engine (E²): user guide

Effects Engine turns photos into dithered, printed, glitched or glowing pictures. You build a stack of effects, see a live preview, and export at full resolution.

## Install and start

From the newest release on the [Releases page](https://github.com/Pratyushm982/photo-edit/releases) (not GitHub's **Code → Download ZIP**, which is the source code), download one of:

- **The installer**, `EffectsEngine-<version>-win64-setup.exe`. Run it and choose:
  - **Install for me only** (recommended): no admin password; the app goes into your own user folder and only your Windows account sees it.
  - **Install for all users**: every account on the PC gets it; Windows asks for an admin password.

  Then start **Effects Engine** from the Start menu (or the desktop shortcut, if you ticked it). To install a newer version, run its installer: it replaces the old one.
- **The zip**, `EffectsEngine-<version>-win64.zip`, if you'd rather not install anything. Unzip it anywhere you can write to, for example `Documents\EffectsEngine`, and run `EffectsEngine\EffectsEngine.exe`.

No Python is needed either way.

Windows SmartScreen may say "Windows protected your PC" because the app is not code-signed yet. Click **More info → Run anyway** if you trust where you got it.

On the very first start, the app prepares its effects in the background (up to a minute on a typical PC). Effects you use during that time may take a moment the first time. Later starts are quick.

Requirements: 64-bit Windows 10 or 11, 4 GB RAM (8 GB or more for photos above 20 MP).

## The window

The app opens maximized. On Windows 11 its title bar takes the theme's colors.

- **Top bar**: ☰ menu (every command and its shortcut), **Open**, the open file with its size (✕ closes it), undo and redo. On the right: **Animate**, **Copy** (the full-size result to the clipboard), **Format** (the file format for Export and Batch export), export options (sliders icon), **Export**, 🎨 **Appearance** (themes) and **?** (Help: keyboard shortcuts, this guide, About).
- **Picture** (left): the preview on neutral grey. Drop an image on it, paste one (Ctrl+V), or click **Open image…** in the middle (or **Open** in the top bar); a slim bar shows while a big file or video opens. The floating toolbar at the bottom has the pixel inspector, show original (or hold `\`), split view, zoom (click the % for 1:1), **Fit** and full screen (F11).
- **Right column**:
  - A row of four buttons: **Add effect** (a browser of every effect, with previews, by family; search finds any of them), **Presets** (opens the Presets window), **Randomize ▾** (a menu: shuffle the active layer's settings, colors or method) and **Variations** (four random takes on the active layer, in a 2 × 2 grid; every take is different, each opening rolls new ones, and a line under each take says what it changed). Randomize and Variations are greyed out until a picture is open and there is a layer to change. *Random colors* picks a library palette or gradient, or makes up a new palette, and matches it by brightness so the new colors show on any picture.
  - **Effect layers**, top to bottom. **Source** comes first: the photo's tone and color before every layer (levels, gamma, brightness, contrast, shadows/midtones/highlights, hue, saturation, invert). Then one card per layer, colored by its family. A card's header shows its blend mode and strength, and has move up/down arrows, show/hide, duplicate, remove (the bin; Ctrl+Z brings the layer back) and open/close. Click a card's name to open or close it; several can be open at once. To reorder, click a card's ↑ / ↓ arrows to move it one place, or drag its dotted grip: the card fades and a line shows where it will land. Dropping anywhere above the first card, the Source card included, puts it first.
  - An open card holds everything about its layer: the **effect picker** (it shows the family, since the tab names the effect; switch to another effect; ‹ › step through the family), the dice (shuffle; its arrow has Random colors, Random method and Variations…), the effect's own settings, and **Blend** (layer style and strength).
- **Sliders**: the preview follows a slider while you drag it. Click one, then use ← → for one step, Shift + ← → for ten, Home / End for the ends (the slider's tooltip reminds you). Hold Shift while dragging to move slowly. Click a slider's value to type an exact number (Enter keeps it, Esc cancels); double-click the value to reset it. A value shows in the accent color while it differs from the default. The mouse wheel only changes a slider you have clicked, and never changes a dropdown (open the dropdown to pick), so scrolling the column never changes a setting.
- **Presets window**: ready-made looks (print, riso, CRT, VHS, terminal text, glow …) shown on the same sample picture, with search and category pills. Click one to try it on your picture; **Done** (or a double-click) keeps it and closes the window; **Cancel** (or Esc) puts back the layers you had when the window opened. **Save current…**, **Import…**, **Export…** and **Delete** are for your own.
- **Appearance**: seven themes (Dusk, Graphite, Paper, Midnight, Forest, Rose, Vivid). A theme changes every color of the app, the layer cards included; the area around the picture stays neutral grey. **Customize colors…** opens the theme editor: change any app color or layer-card color, try the quick sets (Brighter, Softer, One color, Shuffle), then **Save theme**. Themes can be imported and exported as .json files. The editor fits the screen: its color lists scroll, and you can resize it from the corner.

## Effect families

Dither methods are grouped as **Error diffusion**, **Noise & space-filling**, **Ordered & threshold**, **Pattern**, **Halftone**, **Lines & modulation**, **Drawing**, **ASCII / text** and **Glitch dither**. The other effects are **Color**, **Light**, **Texture**, **Signal**, **Glitch** and **Time** (video).

**Color ranges**: with a palette and *Match: By brightness*, the *Color ranges* bar under the palette sets how much of the dark-to-light range each color takes. Drag a divider; double-click the bar to share the range evenly again.

**Halftone** dots: *Dot frequency* is how many dots fit across the picture. Fewer dots are bigger, so their *Dot shape* (round, square, ellipse, diamond) is easy to see; many dots give a fine print look. Shapes stay upright whatever the screen angle.

**Error diffusion** methods have *Grain size* (1–8×): higher spreads the error further for clumpier, coarser grain. To make the dots themselves bigger, use *Scale*.

## Shape Dither

**Shape Dither** (*Halftone* family) redraws the picture as a grid of shapes.

- **One shape, sized by tone**: pick a shape (circle, square, diamond, triangle, hexagon, star, sparkle, heart, plus, cross, ring, line, moon, drop, flower). *Size in light areas* and *Size in dark areas* set how big the shape is where the picture is lightest and darkest (sizes in between follow the tone); 0% leaves light areas empty, above 100% shapes overlap.
- **A shape per tone band**: the tones are split into 2–6 bands, light to dark (dark to light on a *Dark* background). Drag the handles on the *Band ranges* bar to choose which tones each band covers; double-click the bar to split it evenly again. Each band has its own section:
  - *Shape* and *Size* (*None* leaves the band empty);
  - *Turn*: extra rotation for just this band.
- **Mix in** (both modes): a second shape scattered at random among all the shapes, on *Mix share* of them, at their size and turn. Empty cells stay empty.
- **Colors** come from the layer's **Color** settings (ink and paper, a palette or a gradient), so each band's shapes take the colors of the tones they stand for. Turn on **Color per band** (under *Band ranges*) to give each band its own *Color* instead.
- **Custom shapes**: three slots, *Custom 1–3*, usable anywhere a shape is picked. Type up to 4 letters or symbols (♥ ★ ✿ ♪ …), or click **…** to pick an image (PNG/JPG/WebP). A picture with transparency uses its opaque part; one without uses its dark part (*Invert images* flips that).
- *Cell size*, *Layout* (grid or offset rows), *Orientation* (fixed angle, random, or following the picture's edges), *Position jitter* and *Size jitter* set how the shapes are laid out. *Edges*: Crisp keeps only the chosen colors (SVG export works); Smooth anti-aliases them.

## Devanagari Art (Hindi)

**Devanagari Art** (*ASCII / text* family) redraws the picture with properly formed Hindi letters and syllables: matras sit where they belong (कि, की, कु), and joined letters such as क्ष, त्र, ज्ञ and स्ते stay whole. It uses the Nirmala UI font that comes with Windows 10 and 11.

- **Tone**: denser letters where the picture needs more ink. Pick a *Letter set*: Consonants, Vowels, Barakhadi (one consonant with every matra: क का कि की…; choose it under *Base letter*), Conjuncts, Numerals, Full, or Custom (type your own letters).
  - *Spacing*: Even gives every letter an equal share of the tones (best for Hindi, where many letters carry similar ink); By ink follows each letter's real ink.
  - *Light fillers* add sparse marks (ं ॰ ।) for the lightest tones.
- **Text**: a word or phrase (*Phrase*, e.g. नमस्ते or सत्यमेव जयते) repeated across the picture in reading order.
  - *Fade by tone* makes the letters fainter where the picture needs little ink.
  - *Hide light areas* removes them there altogether.
  - *Keep word spaces* keeps the gaps between words.
- *Join headlines* carries the top line (शिरोरेखा) on through neighbouring letters, so rows read like real Hindi text.
- *Font weight* (Regular, Light, Bold), *Cell width*, *Character size*, *Background*, *Character fill*, *Cell style* and the **Color** settings work as in ASCII Art.
- **No Hindi keyboard needed**: the **अ** button next to *Phrase* and *Letters* opens a grid of vowels, consonants, matras, signs, numerals and conjuncts. Click to insert at the cursor; *⌫ Delete* removes the character before it. Typing with a Hindi keyboard works too.
- Presets: *Hindi Terminal*, *Hindi Ink Phrase*, *Hindi Color Letters* (category Text).

ASCII Art's own *Characters* field draws single characters only, so a Hindi letter there is drawn on its own, without joining. Use Devanagari Art for Hindi words.

## Export

**Export** (Ctrl+S) renders the full-resolution image. Formats: PNG, JPG, WebP, BMP, TIFF, and SVG for flat-color results (dithers with a palette). **Export options** (the sliders icon) sets quality, PNG bit depth, DPI (Not set, 72 … 600), an integer upscale (×1–×8, keeps dots crisp) and a transparent background; **Done** keeps them.

**Batch export** (Ctrl+B) applies the current stack to a folder of images. **Start** begins, **Stop** halts after the current image.

## Animation: GIFs, image sequences and moving pictures

- **Open an animated GIF** like any image: a playback bar appears under the picture with ▶ play/pause (Space), a frame slider and the frame number. Every frame gets the same stack.
- **Open image sequence…** (☰ menu) opens a folder of numbered images (`frame1.png`, `frame2.png` … `frame10.png` are taken in number order). All frames must be the same size.
- **Animate** (top bar) makes a still picture move: set **Frames** in one loop and **fps**. **Motion…** picks settings that move through the loop: *Wave* goes from Start to End and back, *Ramp* goes from Start to End (seamless when both ends look the same, such as Hue −180 to 180). Line methods with **Flow** set (Wave Scanlines, Wavy Lines, Rings, Spiral) also slide by one line per loop. Loops are seamless: the frame after the last one is the first.
- **Stable noise / Moving noise**: with Stable, grain, noise and glitches stay put from frame to frame; with Moving they change every frame.
- **Export animation** (playback bar): an **Animated GIF…** (keeps each frame's duration and the loop setting; one palette for the whole GIF, or *a palette per frame* for changing pictures) or a **PNG sequence…** (one file per frame in a new folder). *Half size* renders smaller. The progress window has **Cancel**, which leaves no half-written files.
- **Export** writes the frame on screen. Stack files keep the animation settings.
- Only the frame on screen is rendered, so a heavy stack plays slower than its fps in the window; the exported GIF has the right timing.
- GIFs have at most 256 colors per frame. A dither with a palette keeps its exact colors; photos are reduced to 256. Frames that are exactly the same as the one before are stored once (they play the same).

## Video

- **Open image or video…** (Ctrl+O) also opens MP4, MOV, M4V, WebM, MKV and AVI files. The playback bar plays and scrubs the clip; every frame gets the stack. Scrubbing jumps straight to a frame; playing in order is smoother.
- **In / Out** (playback bar) trim the clip: go to the first frame you want and press **In**, then to the last and press **Out**. Exports use that range; *Use the whole clip* (Export animation menu) clears it.
- **Export animation → Video (MP4)…** (also in the ☰ menu) writes an H.264 MP4 that plays everywhere. *MP4 quality*: Best (larger file), Good, or Smaller file. *Keep the video's sound* copies the clip's sound (trimmed to In/Out). The progress window shows the time left and has **Cancel**, which leaves no half-written file. An animated still or a GIF can be exported as MP4 too.
- A clip can also be exported as a GIF (up to 1000 frames; *Half size* helps) or a PNG sequence.
- MP4 needs even sizes: a picture with an odd width or height loses its last column or row.
- **Time effects** (*Time* family in Add effect) remember the frames before: **Trails** (moving things leave a fading trail), **Afterglow** (bright parts keep glowing), **Strobe** (hold frames for a choppy look, flashes) and **Datamosh** (motion smears the old picture, like a broken video). They work in a video, GIF or animation, played or exported in order; on a still picture they do nothing.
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
| Your presets, palettes, gradients and themes | `%APPDATA%\EffectsEngine\` (`presets`, `palettes`, `gradients`, `themes`) |
| The chosen theme | `%APPDATA%\EffectsEngine\ui.json` |
| Log file (attach it to bug reports) | `%APPDATA%\EffectsEngine\logs\effects_engine.log` |
| Compiled-effects cache (safe to delete) | `%LOCALAPPDATA%\EffectsEngine\numba_cache` |

To move your presets to another PC, use **Export…** in the Presets window there and **Import…** on the new PC, or copy the folder. To uninstall, use **Settings → Apps → Installed apps → Effects Engine → Uninstall** (installer) or delete the app folder (zip). Your presets and themes stay in the folders above; delete them too if you don't want to keep them.

## If something goes wrong

- An unexpected error shows a dialog with the log file's path; the app keeps running. Send that log with a short note of what you were doing.
- If effects are slow after an update, delete the compiled-effects cache folder; the app rebuilds it.
- Licences of the bundled open-source software are in the `licenses` folder next to the exe, and in **About** (the **?** button).
