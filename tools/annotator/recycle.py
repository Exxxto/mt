"""Move source files to the Windows Recycle Bin."""

from __future__ import annotations

import ctypes
import sys
from ctypes import wintypes
from pathlib import Path


class _SHFILEOPSTRUCTW(ctypes.Structure):
    _fields_ = [("hwnd", wintypes.HWND), ("wFunc", wintypes.UINT),
                ("pFrom", wintypes.LPCWSTR), ("pTo", wintypes.LPCWSTR),
                ("fFlags", wintypes.WORD), ("fAnyOperationsAborted", wintypes.BOOL),
                ("hNameMappings", wintypes.LPVOID), ("lpszProgressTitle", wintypes.LPCWSTR)]


def move_to_recycle_bin(path: str | Path) -> None:
    if sys.platform != "win32":
        raise OSError("Moving frames to the Recycle Bin is supported on Windows only")
    source = Path(path).resolve()
    if not source.is_file():
        raise FileNotFoundError(source)

    operation = _SHFILEOPSTRUCTW()
    operation.wFunc = 3  # FO_DELETE
    operation.pFrom = f"{source}\0\0"
    operation.fFlags = 0x0040 | 0x0010 | 0x0400 | 0x0004  # Allow undo; suppress duplicate prompts and errors.
    shell = ctypes.WinDLL("shell32", use_last_error=True)
    shell.SHFileOperationW.argtypes = [ctypes.POINTER(_SHFILEOPSTRUCTW)]
    shell.SHFileOperationW.restype = ctypes.c_int
    result = shell.SHFileOperationW(ctypes.byref(operation))
    if result or operation.fAnyOperationsAborted:
        raise OSError(result or 1, f"Windows could not move {source} to the Recycle Bin")
