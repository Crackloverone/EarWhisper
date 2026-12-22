"""耳机媒体键监听（Windows）。

蓝牙 / 有线耳机的播放暂停键在系统里通常表现为 VK_MEDIA_PLAY_PAUSE。
这里按「优先级从高到低」叠三层接收，只在提词 / 背诵会话进行中启用，
会话结束后立刻放行，避免影响平时听音乐 / 看视频：

1. 全局低级键盘钩子 WH_KEYBOARD_LL：在按键到达任何前台/后台窗口前先看到事件，
   命中媒体键时同时吞掉 keydown 与 keyup（返回 1），不再传给音乐软件；
2. 系统级 RegisterHotKey：尝试把媒体键注册为当前进程的全局热键（若被系统或
   其他常驻应用占用会失败，不阻塞主链路）；
3. 主窗口的 Qt 按键事件与 WM_APPCOMMAND 兜底。

说明：用户态程序无法做到内核驱动级“绝对最高”，部分蓝牙耳机由厂商驱动直接
走系统 SMTC / APPCOMMAND 时可能绕过键盘钩子；本实现已覆盖 Windows 标准
媒体键事件路径，并在会话期间尽量独占。
"""
from __future__ import annotations

import ctypes
import os
import sys
import time
from typing import Optional

from PyQt5.QtCore import QAbstractNativeEventFilter, QCoreApplication, QObject, pyqtSignal

IS_WINDOWS = os.name == "nt" or sys.platform == "win32"

WH_KEYBOARD_LL = 13
HC_ACTION = 0
WM_KEYDOWN = 0x0100
WM_KEYUP = 0x0101
WM_SYSKEYDOWN = 0x0104
WM_SYSKEYUP = 0x0105
WM_HOTKEY = 0x0312
WM_APPCOMMAND = 0x0319
VK_MEDIA_PLAY_PAUSE = 0xB3
VK_MEDIA_STOP = 0xB2
VK_MEDIA_PLAY = 0xB0
VK_MEDIA_PAUSE = 0xB1
APPCOMMAND_MEDIA_STOP = 13
APPCOMMAND_MEDIA_PLAY_PAUSE = 14
APPCOMMAND_MEDIA_PLAY = 46
APPCOMMAND_MEDIA_PAUSE = 47
FAPPCOMMAND_MASK = 0x1000
MOD_NOREPEAT = 0x4000

# 本进程注册的系统热键 ID（避开 0x0000-0xBFFF 常规区间）
HOTKEY_DEFS = {
    0xE4A1: ("toggle", VK_MEDIA_PLAY_PAUSE),
    0xE4A2: ("pause", VK_MEDIA_STOP),
    0xE4A3: ("play", VK_MEDIA_PLAY),
    0xE4A4: ("pause", VK_MEDIA_PAUSE),
}

# Windows 低级钩子回调保持全局引用，防止被 Python 回收
_HOOK_PROC = None

if IS_WINDOWS:
    from ctypes import wintypes

    USER32 = ctypes.windll.user32
    KERNEL32 = ctypes.windll.kernel32

    LRESULT = ctypes.c_ssize_t
    WPARAM = ctypes.c_size_t
    LPARAM = ctypes.c_ssize_t
    HOOKPROC = ctypes.WINFUNCTYPE(LRESULT, ctypes.c_int, WPARAM, LPARAM)

    class KBDLLHOOKSTRUCT(ctypes.Structure):
        _fields_ = [
            ("vkCode", wintypes.DWORD),
            ("scanCode", wintypes.DWORD),
            ("flags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ctypes.c_size_t),
        ]

    USER32.SetWindowsHookExW.argtypes = [ctypes.c_int, HOOKPROC, ctypes.c_void_p, wintypes.DWORD]
    USER32.SetWindowsHookExW.restype = ctypes.c_void_p
    USER32.CallNextHookEx.argtypes = [ctypes.c_void_p, ctypes.c_int, WPARAM, LPARAM]
    USER32.CallNextHookEx.restype = LRESULT
    USER32.UnhookWindowsHookEx.argtypes = [ctypes.c_void_p]
    USER32.UnhookWindowsHookEx.restype = wintypes.BOOL
    USER32.RegisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int, wintypes.UINT, wintypes.UINT]
    USER32.RegisterHotKey.restype = wintypes.BOOL
    USER32.UnregisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int]
    USER32.UnregisterHotKey.restype = wintypes.BOOL
    KERNEL32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
    KERNEL32.GetModuleHandleW.restype = ctypes.c_void_p


def action_for_vk(vk_code: int) -> Optional[str]:
    """把 Windows 虚拟键映射为媒体动作。"""
    if vk_code == VK_MEDIA_PLAY_PAUSE:
        return "toggle"
    if vk_code in (VK_MEDIA_STOP, VK_MEDIA_PAUSE):
        return "pause"
    if vk_code == VK_MEDIA_PLAY:
        return "play"
    return None


def action_for_appcommand(command: int) -> Optional[str]:
    """把 WM_APPCOMMAND 应用命令映射为媒体动作。"""
    if command == APPCOMMAND_MEDIA_PLAY_PAUSE:
        return "toggle"
    if command == APPCOMMAND_MEDIA_PLAY:
        return "play"
    if command in (APPCOMMAND_MEDIA_PAUSE, APPCOMMAND_MEDIA_STOP):
        return "pause"
    return None


if IS_WINDOWS:
    class _HotkeyFilter(QAbstractNativeEventFilter):
        """接收 RegisterHotKey 投递的 WM_HOTKEY（若系统允许注册媒体键）。"""

        def __init__(self, owner: "MediaKeyListener"):
            super().__init__()
            self._owner = owner

        def nativeEventFilter(self, event_type, message):  # noqa: N802
            if self._owner.hotkeys_registered and event_type in (
                b"windows_generic_MSG", b"windows_dispatcher_MSG"
            ):
                try:
                    from ctypes import wintypes

                    msg = wintypes.MSG.from_address(int(message))
                    if msg.message == WM_HOTKEY:
                        info = HOTKEY_DEFS.get(int(msg.wParam))
                        if info is not None:
                            self._owner._emit_throttled(info[0])
                            return True, 0
                except Exception:
                    pass
            return False, 0
else:
    class _HotkeyFilter(QAbstractNativeEventFilter):  # type: ignore[no-redef]
        def __init__(self, owner: "MediaKeyListener"):
            super().__init__()
            self._owner = owner

        def nativeEventFilter(self, event_type, message):  # noqa: N802
            return False, 0


class MediaKeyListener(QObject):
    """接收耳机播放 / 暂停键，并在会话激活时发出 triggered 信号。"""

    triggered = pyqtSignal(str)

    def __init__(self, parent: Optional[QObject] = None):
        super().__init__(parent)
        self._enabled = False
        self._hook: Optional[int] = None
        self._last_emit = 0.0
        self._hotkey_ids: list[int] = []
        self._hotkey_hwnd = None
        self._filter: Optional[_HotkeyFilter] = None
        self._filter_installed = False

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def hook_installed(self) -> bool:
        return bool(self._hook)

    @property
    def hotkeys_registered(self) -> bool:
        return bool(self._hotkey_ids)

    @property
    def exclusive_mode(self) -> bool:
        """会话期间全局独占（钩子已装且已启用）。"""
        return bool(self._enabled and self._hook)

    def _emit_throttled(self, action: str) -> None:
        now = time.monotonic()
        if now - self._last_emit < 0.30:
            return
        self._last_emit = now
        self.triggered.emit(action)

    def _register_hotkeys(self) -> bool:
        """尽力注册系统热键；被其他应用占用（常见 1409）时静默退回低级钩子。"""
        if not IS_WINDOWS or self._hotkey_ids:
            return bool(self._hotkey_ids)
        from ctypes import wintypes

        hwnd = wintypes.HWND(0)
        parent = self.parent()
        if parent is not None and hasattr(parent, "winId"):
            try:
                hwnd = wintypes.HWND(int(parent.winId()))
            except Exception:
                hwnd = wintypes.HWND(0)
        self._hotkey_hwnd = hwnd
        for hk_id, (_action, vk) in HOTKEY_DEFS.items():
            try:
                if USER32.RegisterHotKey(hwnd, hk_id, MOD_NOREPEAT, vk):
                    self._hotkey_ids.append(hk_id)
            except Exception:
                pass
        return bool(self._hotkey_ids)

    def _unregister_hotkeys(self) -> None:
        if not IS_WINDOWS or not self._hotkey_ids:
            return
        hwnd = self._hotkey_hwnd if self._hotkey_hwnd is not None else ctypes.c_void_p(0)
        for hk_id in list(self._hotkey_ids):
            try:
                USER32.UnregisterHotKey(hwnd, hk_id)
            except Exception:
                pass
        self._hotkey_ids.clear()

    def set_enabled(self, enabled: bool) -> None:
        """只在会话进行中独占媒体键，空闲时交还给系统。"""
        want = bool(enabled)
        if want == self._enabled:
            return
        self._enabled = want
        if want:
            self._register_hotkeys()
        else:
            self._unregister_hotkeys()

    def start(self) -> bool:
        """安装全局低级钩子与热键过滤器；失败时返回 False，仍保留 Qt 兜底。"""
        app = QCoreApplication.instance()
        if app is not None and self._filter is None:
            try:
                self._filter = _HotkeyFilter(self)
                app.installNativeEventFilter(self._filter)
                self._filter_installed = True
            except Exception:
                self._filter = None
                self._filter_installed = False
        if not IS_WINDOWS or self._hook:
            return bool(self._hook)
        global _HOOK_PROC

        def _callback(n_code: int, w_param: int, l_param: int) -> int:
            if n_code == HC_ACTION and self._enabled and w_param in (
                WM_KEYDOWN, WM_KEYUP, WM_SYSKEYDOWN, WM_SYSKEYUP
            ):
                try:
                    info = ctypes.cast(l_param, ctypes.POINTER(KBDLLHOOKSTRUCT)).contents
                    action = action_for_vk(int(info.vkCode))
                    if action:
                        if w_param in (WM_KEYDOWN, WM_SYSKEYDOWN):
                            self._emit_throttled(action)
                        # 同时吞掉 keydown 和 keyup，避免后台音乐软件收到任何一半
                        return 1
                except Exception:
                    pass
            return USER32.CallNextHookEx(self._hook, n_code, w_param, l_param)

        try:
            proc = HOOKPROC(_callback)
            handle = USER32.SetWindowsHookExW(
                WH_KEYBOARD_LL, proc, KERNEL32.GetModuleHandleW(None), 0
            )
            if not handle:
                return False
            _HOOK_PROC = proc
            self._hook = int(handle)
            return True
        except Exception:
            self._hook = None
            return False

    def stop(self) -> None:
        self.set_enabled(False)
        if self._filter_installed and self._filter is not None:
            app = QCoreApplication.instance()
            if app is not None:
                try:
                    app.removeNativeEventFilter(self._filter)
                except Exception:
                    pass
        self._filter_installed = False
        self._filter = None
        if self._hook and IS_WINDOWS:
            try:
                USER32.UnhookWindowsHookEx(ctypes.c_void_p(self._hook))
            except Exception:
                pass
        self._hook = None