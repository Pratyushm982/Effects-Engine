"""Command-line interface.

    python -m engine.cli list
    python -m engine.cli render <in> (--settings <json> | --preset <id>) --out <path> [--scale S]
                                [export options] [--sequence] [--frame N] [--gif-palette P]

render also takes an animated GIF or a folder of numbered images, and settings
with an "animate" block (a still made to move): a .gif --out writes an
animated GIF, --sequence a folder of PNG frames, --frame N one frame.
    python -m engine.cli batch <in_dir|file ...> (--settings <json> | --preset <id>) --out <dir>
                               [--format F] [--pattern P] [--long-edge N | --size-scale F]
                               [export options]
    python -m engine.cli presets [--json]

Export options: --format (png jpg webp bmp tiff svg; default from --out's
extension), --quality, --subsampling 4:4:4|4:2:2|4:2:0, --lossless,
--png-depth auto|8|16, --dpi, --upscale 1-8, --transparent, --max-elements.

batch exit codes: 0 all written, 1 some files failed (see batch_log.txt), 2 an
error before starting (bad settings, nothing to do).
    python -m engine.cli bench [--effect ID ...] [--family NAME] [--all] [--image PATH]
                               [--res both|preview|full] [--repeat N] [--top N] [--json F]
"""
from __future__ import annotations

import argparse
import json
import sys
import time

from . import (ImageLoadError, ImageSaveError, PresetError, SettingsError, list_effects,
               list_presets, load_image, load_settings, preset_settings)
from .core.image import resize
from .core.pipeline import render
from .io.image_io import ExportOptions, export_image, format_for_path
from .io.svg_export import SvgError, SvgTooComplex


def cmd_list(args) -> int:
    effects = list_effects()
    if args.json:
        print(json.dumps(effects, indent=2))
        return 0
    for e in effects:
        print(f"{e['id']:<28} {e['label']:<24} {e['stage']:<7} {e['category']}  ({len(e['params'])} params)")
    print(f"{len(effects)} effects")
    return 0


def _settings(args) -> dict:
    if bool(args.settings) == bool(args.preset):
        raise SettingsError("give either --settings FILE or --preset ID")
    return preset_settings(args.preset) if args.preset else load_settings(args.settings)


def _options(args, fmt: str) -> ExportOptions:
    return ExportOptions.from_dict({
        "format": fmt, "quality": args.quality, "subsampling": args.subsampling,
        "lossless": args.lossless, "png_depth": args.png_depth, "dpi": args.dpi,
        "upscale": args.upscale, "transparent": args.transparent,
        "max_elements": args.max_elements})


def _animation_kind(args, settings) -> str | None:
    """"gif", "video", "sequence" or "frame" when the render goes through the
    frame renderer (a GIF, a video, a folder of images, or settings with an
    animate block), else None (a plain still)."""
    from pathlib import Path

    from .frames import is_multi_frame
    multi = is_multi_frame(args.input, settings)
    if args.sequence:
        return "sequence"
    if args.out.lower().endswith(".gif"):
        return "gif"
    if args.out.lower().endswith((".mp4", ".mov", ".m4v")) and args.frame is None:
        return "video"
    if multi or args.frame is not None:
        if args.frame is None and multi:
            print("note: writing frame 0 only; use a .gif or .mp4 output or --sequence for every "
                  "frame", file=sys.stderr)
        if Path(args.input).is_dir() or multi:
            return "frame"
    return None


def cmd_render_frames(args, settings, kind) -> int:
    from .frames import export_animation, open_frames
    src = open_frames(args.input, settings)
    if args.start is not None or args.end is not None:
        if src.kind != "video":
            raise SettingsError("--start/--end need a video input")
        src = src.with_range(args.start or 0, args.end)
    fmt = None if kind != "frame" else (args.format or format_for_path(args.out))
    opts = _options(args, fmt) if fmt else None
    t0 = time.perf_counter()

    def progress(done, total):
        if total > 1 and (done == total or done % 10 == 0):
            print(f"  frame {done}/{total}", flush=True)

    path = export_animation(src, settings, args.out, kind, gif_palette=args.gif_palette,
                            frame=args.frame or 0, scale=args.scale, export_options=opts,
                            progress=progress, crf=args.crf, keep_audio=not args.no_audio)
    w, h = src.size
    n = 1 if kind == "frame" else src.count
    print(f"rendered {n} frame(s) of {w}x{h} ({src.kind}) in {time.perf_counter() - t0:.3f}s "
          f"-> {path}")
    return 0


def cmd_render(args) -> int:
    settings = _settings(args)
    if not (0 < args.scale <= 1):
        raise SettingsError("--scale must be in (0, 1]")
    kind = _animation_kind(args, settings)
    if kind is not None:
        return cmd_render_frames(args, settings, kind)
    img = load_image(args.input)
    opts = _options(args, args.format or format_for_path(args.out))
    src = resize(img, args.scale)
    t0 = time.perf_counter()
    out = render(src, settings, scale=args.scale)
    dt = time.perf_counter() - t0
    try:
        path = export_image(out, args.out, opts, settings)
    except SvgTooComplex as e:
        print(f"warning: {e}; writing it anyway", file=sys.stderr)
        path = export_image(out, args.out, opts, settings, force=True)
    print(f"rendered {img.shape[1]}x{img.shape[0]} -> {out.shape[1]}x{out.shape[0]} "
          f"in {dt:.3f}s -> {path}")
    return 0


def cmd_batch(args) -> int:
    from .batch import batch, collect_inputs
    settings = _settings(args)
    if args.long_edge is not None and args.size_scale is not None:
        raise SettingsError("give either --long-edge or --size-scale, not both")
    if not collect_inputs(args.inputs):
        raise SettingsError("no images found in the inputs")
    opts = _options(args, args.format)

    def progress(done, total, current):
        if current is not None:
            print(f"[{done + 1}/{total}] {current.name}", flush=True)

    res = batch(args.inputs, settings, args.out, opts, pattern=args.pattern,
                long_edge=args.long_edge, scale=args.size_scale, progress=progress)
    for src, msg in res.errors:
        print(f"error: {src.name}: {msg}", file=sys.stderr)
    print(f"{len(res.outputs)} written, {len(res.errors)} failed in {res.seconds:.2f}s -> "
          f"{args.out}" + (f" (log: {res.log})" if res.log else ""))
    return 0 if res.ok else 1


def cmd_presets(args) -> int:
    items = list_presets()
    if args.json:
        print(json.dumps(items, indent=2))
        return 0
    for p in items:
        kind = "built-in" if p["builtin"] else "user"
        print(f"{p['id']:<34} {p['name']:<26} {p['category']:<10} {kind}")
    print(f"{len(items)} presets")
    return 0


def _bench_targets(args):
    from .core.registry import all_effects
    specs = all_effects()
    if args.all:
        return specs
    chosen = []
    for s in specs:
        fam = s.id.split(".", 1)[-1]
        by_id = bool(args.effect) and s.id in args.effect
        by_family = bool(args.family) and args.family.lower() in (s.category.lower(), fam)
        if by_id or by_family:
            chosen.append(s)
    if not chosen:
        raise SettingsError("no effects matched; use --effect ID, --family NAME or --all")
    return chosen


def _bench_rows(spec):
    """(variant, color label, params) to time for one effect."""
    sweep = getattr(spec.cls, "bench_param", None)
    options = spec.param_map[sweep].options if sweep else [None]
    if spec.stage == "dither":
        colors = [("mono", {}), ("palette8", {"color_mode": "color", "palette": "retro8_warm"})]
    else:
        colors = [("-", {})]
    for opt in options:
        for cname, cparams in colors:
            params = dict(cparams)
            if sweep:
                params[sweep] = opt
            yield str(opt or "-"), cname, params


def cmd_bench(args) -> int:
    """Median time per effect (and per variant) at preview size (long edge
    1600 px, as the app's preview) and at full size."""
    import statistics

    from .core.contract import sample_image
    from .core.pipeline import Pipeline
    from .core.power import disable_power_throttling

    disable_power_throttling()      # full speed even when the shell is in the background
    full = load_image(args.image)
    if args.scale != 1.0:
        full = resize(full, args.scale)
    h, w = full.shape[:2]
    pscale = min(1.0, 1600 / max(h, w))
    sizes = {"preview": pscale, "full": 1.0}
    if args.res != "both":
        sizes = {args.res: sizes[args.res]}
    warm = sample_image(64, 64)
    print(f"image {w}x{h}; preview = {pscale * 100:.0f}% ({round(w * pscale)}x{round(h * pscale)}); "
          f"median of {args.repeat} run(s) after warm-up")
    cols = "".join(f"{k + ' ms':>12}" for k in sizes)
    print(f"{'effect':<30} {'variant':<22} {'color':<9}{cols}")
    rows = []
    pipe = Pipeline().set_source(full)
    for spec in _bench_targets(args):
        for variant, cname, params in _bench_rows(spec):
            settings = {"schema": 1, "seed": 1, "stack": [{"effect": spec.id, "params": params}]}
            render(warm, settings)
            ms = {}
            for k, sc in sizes.items():
                times = []
                for _ in range(args.repeat):
                    pipe.clear_cache()
                    t0 = time.perf_counter()
                    pipe.render(settings, sc)
                    times.append((time.perf_counter() - t0) * 1000)
                ms[k] = statistics.median(times)
            rows.append((spec.id, variant, cname, ms))
            print(f"{spec.id:<30} {variant:<22} {cname:<9}"
                  + "".join(f"{ms[k]:>12.1f}" for k in sizes), flush=True)
    key = "full" if "full" in sizes else next(iter(sizes))
    if args.top and rows:
        print()
        print(f"slowest {args.top} at {key} size:")
        for eid, variant, cname, ms in sorted(rows, key=lambda r: -r[3][key])[:args.top]:
            print(f"  {eid:<30} {variant:<22} {cname:<9} {ms[key]:>10.1f} ms")
    if args.json:
        import json as _json
        with open(args.json, "w", encoding="utf-8") as f:
            _json.dump([{"effect": e, "variant": v, "color": c, **{f"{k}_ms": round(t, 2)
                         for k, t in ms.items()}} for e, v, c, ms in rows], f, indent=1)
    return 0


def _export_args(p) -> None:
    p.add_argument("--quality", type=int, default=95, help="JPG / WebP quality 1-100")
    p.add_argument("--subsampling", default="4:4:4", choices=["4:4:4", "4:2:2", "4:2:0"])
    p.add_argument("--lossless", action="store_true", help="lossless WebP")
    p.add_argument("--png-depth", default="auto", choices=["auto", "8", "16"])
    p.add_argument("--dpi", type=int, default=0)
    p.add_argument("--upscale", type=int, default=1, help="1-8, nearest neighbour")
    p.add_argument("--transparent", action="store_true",
                   help="make the background color transparent (PNG, WebP, TIFF, SVG)")
    p.add_argument("--max-elements", type=int, default=250_000, help="SVG warning limit")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="engine.cli", description="Effects Engine command line")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("list", help="list registered effects")
    p.add_argument("--json", action="store_true", help="print the full schema as JSON")
    p.set_defaults(fn=cmd_list)
    p = sub.add_parser("render", help="render one image with a settings JSON")
    p.add_argument("input")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--settings", help="settings JSON file")
    src.add_argument("--preset", help="preset id (see the presets command)")
    p.add_argument("--out", required=True)
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--format", default=None, help="default: from --out's extension")
    p.add_argument("--sequence", action="store_true",
                   help="write every frame as PNG files into the folder --out")
    p.add_argument("--frame", type=int, default=None,
                   help="write only this frame of an animation (from 0)")
    p.add_argument("--gif-palette", default="global", choices=["global", "per_frame"],
                   help="one palette for the whole GIF or one per frame")
    p.add_argument("--crf", type=int, default=None,
                   help="MP4 quality, 0 (lossless) to 51 (worst); default 18")
    p.add_argument("--no-audio", action="store_true",
                   help="MP4 from a video: leave the sound out")
    p.add_argument("--start", type=int, default=None,
                   help="video input: first frame to use (from 0)")
    p.add_argument("--end", type=int, default=None,
                   help="video input: stop before this frame")
    _export_args(p)
    p.set_defaults(fn=cmd_render)
    p = sub.add_parser("batch", help="render many images with one settings stack")
    p.add_argument("inputs", nargs="+", help="image files and/or folders")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--settings", help="settings JSON file")
    src.add_argument("--preset", help="preset id")
    p.add_argument("--out", required=True, help="output folder")
    p.add_argument("--format", default="png", help="png jpg webp bmp tiff svg")
    p.add_argument("--pattern", default="{name}_e2",
                   help="output name: {name}, {n} (e.g. {n:03}), {format}")
    p.add_argument("--long-edge", type=int, default=None, help="resize each source first")
    p.add_argument("--size-scale", type=float, default=None, help="resize each source first")
    _export_args(p)
    p.set_defaults(fn=cmd_batch)
    p = sub.add_parser("presets", help="list built-in and user presets")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_presets)
    p = sub.add_parser("bench", help="time effects on an image")
    p.add_argument("--effect", action="append", default=[])
    p.add_argument("--family", default=None)
    p.add_argument("--all", action="store_true")
    p.add_argument("--image", default="tests/data/sample.jpg")
    p.add_argument("--scale", type=float, default=1.0, help="shrink the image first")
    p.add_argument("--res", choices=["both", "preview", "full"], default="both")
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--top", type=int, default=10, help="list the N slowest at the end")
    p.add_argument("--json", default=None, help="also write the timings to this file")
    p.set_defaults(fn=cmd_bench)
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.fn(args)
    except (ImageLoadError, ImageSaveError, SettingsError, PresetError, SvgError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
