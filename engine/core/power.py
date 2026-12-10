"""Windows: opt this process out of power throttling ("EcoQoS").

Windows 11 runs processes whose window is not in front on efficiency cores at
low clock speeds, which made renders about 1.8x slower (an export left running
in the background, or the test suite started from a background shell). The
app, the test run and the CLI's bench call this once at start. No Qt here, and a no-op off
Windows or if the call is not available."""
from __future__ import annotations

import sys

_PROCESS_POWER_THROTTLING = 4          # PROCESS_INFORMATION_CLASS
_EXECUTION_SPEED = 0x1                 # PROCESS_POWER_THROTTLING_EXECUTION_SPEED


def disable_power_throttling() -> bool:
    if sys.platform != "win32":
        return False
    try:
        import ctypes
        from ctypes import wintypes

        class _State(ctypes.Structure):
            _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG),
                        ("StateMask", wintypes.ULONG)]

        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = wintypes.HANDLE
        k.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p,
                                            wintypes.DWORD]
        k.SetProcessInformation.restype = wintypes.BOOL
        st = _State(1, _EXECUTION_SPEED, 0)     # control speed throttling, state = off
        return bool(k.SetProcessInformation(k.GetCurrentProcess(), _PROCESS_POWER_THROTTLING,
                                            ctypes.byref(st), ctypes.sizeof(st)))
    except Exception:
        return False
