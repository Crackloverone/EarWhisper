"""稿本持久化：data/scripts.json，原子写入，进程内线程锁。"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Optional

from .config import settings
from .script_model import ScriptModel, SAMPLE_SCRIPTS, build_script, script_from_dict


class ScriptStore:
    def __init__(self, path: Optional[Path] = None):
        self.path = path or (settings.data_dir / "scripts.json")
        self._lock = threading.RLock()
        self._scripts: dict[str, dict] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                for item in data:
                    if isinstance(item, dict) and item.get("id"):
                        self._scripts[item["id"]] = item
            elif isinstance(data, dict):
                self._scripts = {k: v for k, v in data.items() if isinstance(v, dict)}
        except Exception:
            # 损坏时备份，避免直接覆盖用户数据
            try:
                backup = self.path.with_suffix(f".broken-{int(time.time())}.json")
                self.path.replace(backup)
            except Exception:
                pass
            self._scripts = {}

    def _flush(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(list(self._scripts.values()), ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)

    def list_meta(self) -> list[dict]:
        with self._lock:
            models = [script_from_dict(d) for d in self._scripts.values()]
            models.sort(key=lambda s: s.updated_at, reverse=True)
            return [m.meta_dict() for m in models]

    def get(self, script_id: str) -> Optional[ScriptModel]:
        with self._lock:
            data = self._scripts.get(script_id)
            return script_from_dict(data) if data else None

    def save(self, script: ScriptModel) -> ScriptModel:
        with self._lock:
            script.updated_at = time.time()
            existing = self._scripts.get(script.id)
            if existing:
                script.created_at = existing.get("created_at", script.created_at)
            self._scripts[script.id] = script.to_dict()
            self._flush()
            return script

    def delete(self, script_id: str) -> bool:
        with self._lock:
            if script_id not in self._scripts:
                return False
            del self._scripts[script_id]
            self._flush()
            return True


def sample_list() -> list[dict]:
    result = []
    for s in SAMPLE_SCRIPTS:
        model = build_script(s["text"], title=s["title"], scene=s["scene"], source="sample", script_id=s["id"])
        result.append({
            "id": s["id"],
            "title": s["title"],
            "scene": s["scene"],
            "accent": s.get("accent", "ink"),
            "text": s["text"],
            "cue_count": len(model.cues),
            "total_chars": model.total_chars,
            "estimated_seconds": model.estimated_seconds,
            "language": model.language,
        })
    return result