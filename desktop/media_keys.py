"""耳机媒体键监听（Windows）。

蓝牙 / 有线耳机的播放暂停键在系统里通常表现为 VK_MEDIA_PLAY_PAUSE。
这里同时用两种方式接收：
1. 全局低级键盘钩子 WH_KEYBOARD_LL，窗口不在前台时也能收到媒体键；
2. 主窗口的 Qt 按键事件与 WM_APPCOMMAND，作为钩子不可用时的兜底。

仅在会话进行中（enabled=True）才拦截媒体键，其余时间放行给系统，
避免影响用户平时听音乐 / 看视频。
"""
from __future__ import annotations

import ctypes
import os
import sys
import time
from typing import Optional

from PyQt5.QtCore import QObject, pyqtSignal

IS_WINDOWS = os.name == "nt" or sys.platform == "win32"

WH_KEYBOARD_LL = 13
HC_ACTION = 0
WM_KEYDOWN = 0x0100
WM_SYSKEYDOWN = 0x0104
WM_APPCOMMAND = 0x0319
VK_MEDIA_PLAY_PAUSE = 0xB3
VK_MEDIA_STOP = 0xB2
APPCOMMAND_MEDIA_PLAY_PAUSE = 14
FAPPCOMMAND_MASK = 0x1000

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
    KERNEL32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
    KERNEL32.GetModuleHandleW.restype = ctypes.c_void_p


def action_for_vk(vk_code: int) -> Optional[str]:
    """把 Windows 虚拟键映射为媒体动作。"""
    if vk_code == VK_MEDIA_PLAY_PAUSE:
        return "toggle"
    if vk_code == VK_MEDIA_STOP:
        return "pause"
    return None


def action_for_appcommand(command: int) -> Optional[str]:
    """把 WM_APPCOMMAND 应用命令映射为媒体动作。"""
    if command == APPCOMMAND_MEDIA_PLAY_PAUSE:
        return "toggle"
    return None


class MediaKeyListener(QObject):
    """接收耳机播放 / 暂停键，并在会话激活时发出 triggered 信号。"""

    triggered = pyqtSignal(str)

    def __init__(self, parent: Optional[QObject] = None):
        super().__init__(parent)
        self._enabled = False
        self._hook: Optional[int] = None
        self._last_emit = 0.0

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def hook_installed(self) -> bool:
        return bool(self._hook)

    def set_enabled(self, enabled: bool) -> None:
        """只在会话进行中拦截媒体键，空闲时交还给系统。"""
        self._enabled = bool(enabled)

    def start(self) -> bool:
        """安装全局低级键盘钩子；失败时返回 False，仍保留 Qt 兜底。"""
        if not IS_WINDOWS or self._hook:
            return bool(self._hook)
        global _HOOK_PROC

        def _callback(n_code: int, w_param: int, l_param: int) -> int:
            if n_code == HC_ACTION and self._enabled and w_param in (WM_KEYDOWN, WM_SYSKEYDOWN):
                try:
                    info = ctypes.cast(l_param, ctypes.POINTER(KBDLLHOOKSTRUCT)).contents
                    action = action_for_vk(int(info.vkCode))
                    if action:
                        now = time.monotonic()
                        if now - self._last_emit >= 0.30:
                            self._last_emit = now
                            self.triggered.emit(action)
                        return 1  # 吞掉本次媒体键，避免同时触发音乐播放器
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
        if self._hook and IS_WINDOWS:
            try:
                USER32.UnhookWindowsHookEx(ctypes.c_void_p(self._hook))
            except Exception:
                pass
        self._hook = None