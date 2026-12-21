"""Prevent accidental console selection from blocking training output on Windows."""

import ctypes
import sys
from contextlib import contextmanager
from ctypes import wintypes

STD_INPUT_HANDLE = 0xFFFFFFF6
ENABLE_QUICK_EDIT_MODE = 0x0040
ENABLE_EXTENDED_FLAGS = 0x0080


@contextmanager
def quickedit_disabled():
    """Disable QuickEdit on the attached console for the duration of the application."""
    if sys.platform != "win32":
        yield
        return

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetStdHandle.argtypes = [wintypes.DWORD]
    kernel32.GetStdHandle.restype = wintypes.HANDLE
    kernel32.GetConsoleMode.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    kernel32.GetConsoleMode.restype = wintypes.BOOL
    kernel32.SetConsoleMode.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.SetConsoleMode.restype = wintypes.BOOL

    handle = kernel32.GetStdHandle(STD_INPUT_HANDLE)
    original = wintypes.DWORD()
    if (
        not handle
        or handle == ctypes.c_void_p(-1).value
        or not kernel32.GetConsoleMode(handle, ctypes.byref(original))
        or not original.value & ENABLE_QUICK_EDIT_MODE
    ):
        yield
        return

    disabled = (original.value | ENABLE_EXTENDED_FLAGS) & ~ENABLE_QUICK_EDIT_MODE
    if not kernel32.SetConsoleMode(handle, disabled):
        yield
        return

    try:
        yield
    finally:
        current = wintypes.DWORD()
        if kernel32.GetConsoleMode(handle, ctypes.byref(current)):
            restored = current.value | ENABLE_EXTENDED_FLAGS | ENABLE_QUICK_EDIT_MODE
            kernel32.SetConsoleMode(handle, restored)
