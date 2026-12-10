"""Windows: opt this process out of power throttling ("EcoQoS"). The code
lives in the engine (`engine.core.power`) so the CLI's bench can use it too;
this module keeps the UI's import path."""
from engine.core.power import disable_power_throttling  # noqa: F401

__all__ = ["disable_power_throttling"]
