"""Keep the control loop fast on a laptop: Windows power throttling, priorities and battery state.

On battery, Windows moves the background server process to slow cores at a low clock (EcoQoS): the
same vision code then takes 35-80 ms instead of 5 ms and camera frames are skipped. The process
opts out of that explicitly; everything here is a no-op (returns False / None) on other systems.
"""

from __future__ import annotations

import sys
from typing import Any, Optional

_WINDOWS = sys.platform == "win32"
_ABOVE_NORMAL = 0x8000
_THREAD_HIGHEST = 2
_POWER_THROTTLING = 4            # ProcessPowerThrottling
_EXECUTION_SPEED, _IGNORE_TIMER = 0x1, 0x4
# Every OpenCV call hands the interpreter over; a drawing thread may then keep it this long, many
# times per frame (Python's default is 5 ms).
SWITCH_INTERVAL_S = 0.0002


def _kernel32() -> Any:
    import ctypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    k32.GetCurrentThread.restype = ctypes.c_void_p
    k32.SetProcessInformation.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong]
    k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
    k32.SetThreadPriority.argtypes = [ctypes.c_void_p, ctypes.c_int]
    return k32


def boost_process() -> bool:
    """Full CPU speed for this process whatever the power source; short interpreter switch interval."""
    sys.setswitchinterval(SWITCH_INTERVAL_S)
    return _boost()


def full_speed() -> bool:
    """Only the opt-out, at normal priority: worker processes of the benchmark, the tuner and the car check."""
    return _boost(priority=False)


def boost_child(proc: Any) -> bool:
    """Same for a child process (the camera decoder): a ``subprocess.Popen``."""
    handle = getattr(proc, "_handle", None)
    return handle is not None and _boost(int(handle))


def _boost(handle: Optional[int] = None, priority: bool = True) -> bool:
    if not _WINDOWS:
        return False
    import ctypes

    class State(ctypes.Structure):
        _fields_ = [("Version", ctypes.c_ulong), ("ControlMask", ctypes.c_ulong), ("StateMask", ctypes.c_ulong)]

    try:
        k32 = _kernel32()
        me = handle if handle is not None else k32.GetCurrentProcess()
        ok = False
        for mask in (_EXECUTION_SPEED | _IGNORE_TIMER, _EXECUTION_SPEED):  # Windows 10 knows only the first bit
            state = State(1, mask, 0)
            if k32.SetProcessInformation(me, _POWER_THROTTLING, ctypes.byref(state), ctypes.sizeof(state)):
                ok = True
                break
        return ok and (not priority or bool(k32.SetPriorityClass(me, _ABOVE_NORMAL)))
    except (OSError, AttributeError):
        return False


def boost_thread() -> bool:
    """The calling thread runs before the other threads of this process (control loop, camera reader)."""
    if not _WINDOWS:
        return False
    try:
        k32 = _kernel32()
        return bool(k32.SetThreadPriority(k32.GetCurrentThread(), _THREAD_HIGHEST))
    except (OSError, AttributeError):
        return False


def power_status() -> Optional[dict[str, Any]]:
    """``{"on_battery": bool, "charge_pct": int | None}`` or None where unknown."""
    if not _WINDOWS:
        return None
    import ctypes

    class Status(ctypes.Structure):
        _fields_ = [("ac", ctypes.c_ubyte), ("flag", ctypes.c_ubyte), ("pct", ctypes.c_ubyte),
                    ("saver", ctypes.c_ubyte), ("left", ctypes.c_ulong), ("full", ctypes.c_ulong)]

    s = Status()
    try:
        if not ctypes.WinDLL("kernel32").GetSystemPowerStatus(ctypes.byref(s)):
            return None
    except (OSError, AttributeError):
        return None
    if s.ac not in (0, 1):
        return None
    return {"on_battery": s.ac == 0, "charge_pct": int(s.pct) if s.pct <= 100 else None}
