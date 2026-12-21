# -*- coding: utf-8 -*-
"""Round 5 离线转写模块公开入口（thin re-export）。"""
from __future__ import annotations

import threading

from .offline_core import (  # noqa: F401
    ROLES, SAMPLE_RATE, DEFAULT_MODELS_ROOT, DEFAULT_WORKER_PYTHON, OfflineError,
    TimelineMap, build_offline_config, config_digest, model_revision_for, validate_recording,
)
from .offline_manager import OfflineManager  # noqa: F401

_MANAGER_LOCK = threading.Lock()
_MANAGERS: dict[int, OfflineManager] = {}


def get_offline_manager(defense_mgr=None, **kwargs) -> OfflineManager:
    """应用内单例（按 defense_mgr 实例区分，便于测试隔离）。"""
    if defense_mgr is None:
        from .defense import get_defense_manager
        defense_mgr = get_defense_manager()
    key = id(defense_mgr)
    with _MANAGER_LOCK:
        mgr = _MANAGERS.get(key)
        if mgr is None:
            mgr = OfflineManager(defense_mgr, **kwargs)
            _MANAGERS[key] = mgr
        return mgr


def reset_offline_managers_for_tests() -> None:
    for m in list(_MANAGERS.values()):
        try:
            m.stop(timeout=1.0)
        except Exception:
            pass
    _MANAGERS.clear()