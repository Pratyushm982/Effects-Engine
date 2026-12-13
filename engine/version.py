"""The app version: one place, read by the engine, the About dialog and the
Windows build (file version info and the zip name)."""
__version__ = "1.1.0"
VERSION_TUPLE = tuple(int(p) for p in __version__.split("."))

__all__ = ["__version__", "VERSION_TUPLE"]
