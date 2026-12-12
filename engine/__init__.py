"""Effects Engine (E²): pure image-processing engine.

Public API (the UI uses only this):

    import engine
    img = engine.load_image(path)                  # HxWx3|4 uint8 RGB(A)
    out = engine.render(img, settings, scale=1.0)  # same shape/dtype
    engine.list_effects()                          # JSON-serialisable schemas
    engine.validate_settings(d)                    # defaults filled, values clamped
    engine.save_image(out, path, quality=95)
    engine.export_image(out, path, engine.ExportOptions(format="svg"), settings)
    engine.batch([folder], settings, out_dir, options)
    pipe = engine.Pipeline().set_source(img); pipe.render(settings, scale=0.5)

This package must never import ui/, PySide6 or Qt.
"""
from .core.jit import configure_cache as _configure_cache

_configure_cache()      # before numba is imported (frozen app: a writable JIT cache)

from .core.registry import get_effect, list_effects  # noqa: F401
from .core.settings import (SettingsError, load_settings, make_node,  # noqa: F401
                            save_settings, validate_settings)
from .core.pipeline import Pipeline, render  # noqa: F401
from .core import stack  # noqa: F401
from .core.blend import BLEND_MODES, MODES as _BLEND


def blend_modes() -> list[tuple[str, str]]:
    """(id, label) of every layer blend mode."""
    return [(k, v[0]) for k, v in _BLEND.items()]


# -- color libraries (palettes and gradients, with the user's saved ones) --------
def resample_palette(colors: list[str], n: int) -> list[str]:
    """The palette with `n` colors (fewer: the most distinct; more: blends)."""
    from .color.palettes import resample_palette as _r
    return _r(colors, n)


def gradient_lut(stops, size: int = 256):
    """(size, 3) float32 RGB 0-1 along the gradient, midpoints included."""
    from .color.gradients import lut
    return lut(stops, size)


def sample_gradient(stops, n: int) -> list[str]:
    from .color.gradients import sample_n
    return sample_n(stops, n)


def reverse_gradient(stops) -> list[list]:
    from .color.gradients import reverse
    return reverse(stops)


def split_cuts(cuts, parts: int, spacing: str = "even") -> list[float]:
    """Cut points (0-100) of a `splits` param for `parts` parts: `cuts` when it
    has parts-1 points, else the default split (what the effect renders with);
    `spacing` is the param's schema "spacing"."""
    from .core.params import Splits
    return Splits.cuts_for(list(cuts), parts, spacing)


def save_palette(name: str, colors: list[str]) -> str:
    """Save to the user's library; returns the new palette id ("user.<name>")."""
    from .color.palettes import save_user_palette
    pid = save_user_palette(name, colors)
    refresh_libraries()
    return pid


def save_gradient(name: str, stops) -> str:
    from .color.gradients import save_user_gradient
    gid = save_user_gradient(name, stops)
    refresh_libraries()
    return gid


def extract_palette(img, n: int = 8, method: str = "median_cut", seed: int = 0) -> list[str]:
    """`n` colors from an image (uint8 or float RGB(A)), by median cut,
    k-means or Wu."""
    import numpy as np
    from .color.extract import extract_palette as _x
    arr = np.asarray(img)[..., :3]
    if arr.dtype == np.uint8:
        arr = arr.astype(np.float32) / 255.0
    return _x(arr, n, method, seed=seed)


def refresh_libraries() -> None:
    from .core.registry import discover
    discover()
    from .dither.common import refresh_color_choices
    refresh_color_choices()


def preview_colors(params: dict, thumbnail=None, seed: int = 1) -> list[str]:
    """Swatches a dither method's Color group resolves to (empty for bit depth,
    or for an image source without a thumbnail). `thumbnail`: small RGB, uint8
    or float 0-1 (it should be the layer's input for an image source)."""
    import numpy as np
    from .dither.common import preview_colors as _p
    if thumbnail is not None:
        thumbnail = np.asarray(thumbnail)[..., :3]
        if thumbnail.dtype == np.uint8:
            thumbnail = thumbnail.astype(np.float32) / 255.0
    return _p(params, thumbnail, seed)


# -- palette files ------------------------------------------------------------------
from .color.palette_io import (PaletteFileError, read_palette,  # noqa: F401,E402
                               write_palette)

# -- presets, randomize and variations (Phase 12) -------------------------------------
from .presets import (PresetError, delete_user_preset as delete_preset,  # noqa: F401,E402
                      export_preset, get_preset, import_preset, list_presets,
                      preset_settings, save_user_preset as save_preset)
from .presets.randomize import (random_method, random_palette,  # noqa: F401,E402
                                shuffle_params, variations)

from .io.image_io import ImageLoadError, ImageSaveError, load_image, save_image  # noqa: F401

# -- export options, SVG and batch (Phase 13) ------------------------------------------
from .io.image_io import (EXPORT_FORMATS, ExportOptions, background_color,  # noqa: F401,E402
                          count_colors, export_image, is_flat, upscale)
from .io.svg_export import SvgError, SvgTooComplex, svg_element_count, to_svg  # noqa: F401,E402
from .batch import BatchResult, batch, collect_inputs  # noqa: F401,E402

from .core.jit import warm_up  # noqa: F401,E402

from .version import __version__  # noqa: F401,E402

# -- animation: GIFs, image sequences, moving stills (Phase 17) --------------------------
from .animate import animatable, default_animate, frame_settings  # noqa: F401,E402
from .frames import (Cancelled, FrameSource, StillFrames, VideoFrames,  # noqa: F401,E402
                     export_animation, is_multi_frame, open_frames, render_frame)
from .io.video_io import VIDEO_EXTS, is_video, video_info  # noqa: F401,E402
