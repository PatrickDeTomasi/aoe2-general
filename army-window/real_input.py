"""Tells the player's own mouse and keyboard from the agent's, and catches the hotkey.

Windows' raw input names the device each event came from; input made by a program has
none. It is delivered after the fact, so it can't slow the mouse down as a hook would.
Known gap: some laptops' touchpads name no device either, so only a mouse is felt there.
"""
from __future__ import annotations

import ctypes
import threading
import time
from collections.abc import Callable
from ctypes import wintypes

_u32 = ctypes.WinDLL("user32", use_last_error=True)
_k32 = ctypes.WinDLL("kernel32", use_last_error=True)
_LRESULT = ctypes.c_ssize_t
_PROC = ctypes.WINFUNCTYPE(_LRESULT, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)
_WM_INPUT, _WM_HOTKEY, _WM_QUIT = 0x00FF, 0x0312, 0x0012
_MOUSE, _KEYBOARD = 0, 1
MOVE = 40  # counts of movement within half a second: less is a knocked table
VK_F9 = 0x78


class _Class(ctypes.Structure):
    _fields_ = [("style", wintypes.UINT), ("proc", _PROC), ("a", ctypes.c_int), ("b", ctypes.c_int),
                ("instance", wintypes.HINSTANCE), ("icon", wintypes.HANDLE), ("cursor", wintypes.HANDLE),
                ("brush", wintypes.HANDLE), ("menu", wintypes.LPCWSTR), ("name", wintypes.LPCWSTR)]


class _Device(ctypes.Structure):
    _fields_ = [("page", wintypes.USHORT), ("usage", wintypes.USHORT), ("flags", wintypes.DWORD),
                ("target", wintypes.HWND)]


class _Header(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("size", wintypes.DWORD), ("device", wintypes.HANDLE),
                ("wparam", wintypes.WPARAM)]


class _MouseData(ctypes.Structure):
    _fields_ = [("flags", wintypes.USHORT), ("buttons", wintypes.ULONG), ("raw", wintypes.ULONG),
                ("x", wintypes.LONG), ("y", wintypes.LONG), ("extra", wintypes.ULONG)]


class _Input(ctypes.Structure):
    _fields_ = [("header", _Header), ("mouse", _MouseData), ("room", ctypes.c_byte * 64)]


_u32.DefWindowProcW.argtypes = (wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)
_u32.DefWindowProcW.restype = _LRESULT
_u32.CreateWindowExW.argtypes = (
    wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD, *(ctypes.c_int,) * 4,
    wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID)
_u32.CreateWindowExW.restype = wintypes.HWND
_u32.GetRawInputData.argtypes = (
    wintypes.LPARAM, wintypes.UINT, wintypes.LPVOID, ctypes.POINTER(wintypes.UINT), wintypes.UINT)
_u32.GetForegroundWindow.restype = wintypes.HWND
_u32.GetWindowTextW.argtypes = (wintypes.HWND, wintypes.LPWSTR, ctypes.c_int)
_k32.GetModuleHandleW.restype = wintypes.HINSTANCE


def game_in_front() -> bool:
    title = ctypes.create_unicode_buffer(200)
    _u32.GetWindowTextW(_u32.GetForegroundWindow(), title, 200)
    return title.value.startswith("Age of Empires II")


class Hands(threading.Thread):
    """Calls `touched` (at most 5 times a second) and `hotkey` from its own thread."""

    def __init__(self, touched: Callable[[], None], hotkey: Callable[[], None]) -> None:
        super().__init__(name="hands", daemon=True)
        self._touched, self._hotkey = touched, hotkey
        self._moved = 0
        self._moving_from = self._told_at = 0.0
        self._thread_id = 0
        self.real = self.made = 0  # events seen, for tests
        self.hotkey_works = False
        self.ready = threading.Event()

    def run(self) -> None:
        self._thread_id = _k32.GetCurrentThreadId()
        proc = _PROC(self._message)
        instance = _k32.GetModuleHandleW(None)
        name = f"ArmyHands{self._thread_id}"
        _u32.RegisterClassW(ctypes.byref(_Class(proc=proc, instance=instance, name=name)))
        # -3: a window that only gets messages.
        window = _u32.CreateWindowExW(0, name, name, 0, 0, 0, 0, 0, wintypes.HWND(-3), None, instance, None)
        devices = (_Device * 2)(*(_Device(1, usage, 0x100, window) for usage in (2, 6)))
        _u32.RegisterRawInputDevices(devices, 2, ctypes.sizeof(_Device))
        self.hotkey_works = bool(_u32.RegisterHotKey(None, 1, 0x4000, VK_F9))  # no repeats
        self.ready.set()
        message = wintypes.MSG()
        while _u32.GetMessageW(ctypes.byref(message), None, 0, 0) > 0:
            if message.message == _WM_HOTKEY:
                self._hotkey()
            _u32.DispatchMessageW(ctypes.byref(message))
        _u32.UnregisterHotKey(None, 1)

    def stop(self) -> None:
        _u32.PostThreadMessageW(self._thread_id, _WM_QUIT, 0, 0)

    def _message(self, window: int, kind: int, wparam: int, lparam: int) -> int:
        if kind == _WM_INPUT:
            data, size = _Input(), wintypes.UINT(ctypes.sizeof(_Input))
            got = _u32.GetRawInputData(
                lparam, 0x10000003, ctypes.byref(data), ctypes.byref(size), ctypes.sizeof(_Header))
            if 0 < got <= ctypes.sizeof(_Input):
                self.event(data.header.type, bool(data.header.device), data.mouse)
        return _u32.DefWindowProcW(window, kind, wparam, lparam)

    def event(self, kind: int, real: bool, mouse: _MouseData, now: float | None = None) -> None:
        if not real:
            self.made += 1
            return
        self.real += 1
        now = time.monotonic() if now is None else now
        if kind == _MOUSE and not mouse.buttons & 0xFFFF:
            if now - self._moving_from > 0.5:
                self._moving_from, self._moved = now, 0
            self._moved += abs(mouse.x) + abs(mouse.y)
            if self._moved < MOVE:
                return
        elif kind not in (_MOUSE, _KEYBOARD):
            return
        if now - self._told_at >= 0.2:
            self._told_at = now
            self._touched()
