"""本地语义召回兜底：BAAI/bge-small-zh-v1.5（ONNX/PyTorch 本地权重，离线 CPU 推理）。

只在字面/拼音对齐完全找不到候选时启用：把最近听到的话编码成向量，
在当前稿子未来句子的向量里找最相似的一段，作为候选位置交给编辑距离对齐确认。
模型懒加载（后台线程），不阻塞启动；稿本向量按会话预计算并缓存。
"""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np

from .config import settings
from .script_model import ScriptModel


class SemanticMatcher:
    def __init__(self, model_dir: Optional[Path] = None):
        self.model_dir = Path(model_dir or settings.semantic_model_dir)
        self.available = False
        self.error: str = ""
        self._loaded = False
        self._loading = False
        self._load_lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._tokenizer = None
        self._model = None
        self._torch = None
        self._script_cache: dict[tuple, np.ndarray] = {}
        self.load_ms: int = 0

    def status(self) -> dict:
        return {
            "available": self.available,
            "model": "bge-small-zh-v1.5",
            "loaded": self._loaded,
            "loading": self._loading,
            "error": self.error,
        }

    def ensure_loaded(self) -> bool:
        if self._loaded:
            return self.available
        with self._load_lock:
            if self._loaded:
                return self.available
            self._loading = True
            t0 = time.perf_counter()
            try:
                import torch
                from transformers import AutoModel, AutoTokenizer
                if not self.model_dir.exists():
                    raise FileNotFoundError(f"语义模型目录不存在：{self.model_dir}")
                try:
                    torch.set_num_threads(max(1, min(4, (os.cpu_count() or 4) // 2)))
                except Exception:
                    pass
                tok = AutoTokenizer.from_pretrained(str(self.model_dir))
                model = AutoModel.from_pretrained(str(self.model_dir))
                model.eval()
                self._torch = torch
                self._tokenizer = tok
                self._model = model
                self.available = True
                self.error = ""
            except Exception as exc:
                self.available = False
                self._model = None
                self._tokenizer = None
                self.error = f"语义模型加载失败：{exc}"
            finally:
                self._loaded = True
                self._loading = False
                self.load_ms = int((time.perf_counter() - t0) * 1000)
            return self.available

    def start_loading(self) -> None:
        if self._loaded or self._loading:
            return
        threading.Thread(target=self.ensure_loaded, daemon=True, name="semantic-loader").start()

    def _encode(self, texts: list[str]) -> Optional[np.ndarray]:
        if not texts or not self.ensure_loaded():
            return None
        torch = self._torch
        tok = self._tokenizer
        model = self._model
        try:
            with self._infer_lock:
                batch = tok(texts, padding=True, truncation=True, max_length=128, return_tensors="pt")
                with torch.no_grad():
                    out = model(**batch)
                vec = out.last_hidden_state[:, 0]
                vec = torch.nn.functional.normalize(vec, dim=1)
                return vec.cpu().numpy().astype(np.float32)
        except Exception as exc:
            self.error = f"语义向量计算失败：{exc}"
            return None

    def prepare(self, script: ScriptModel) -> bool:
        key = (script.id, round(float(script.updated_at or 0), 1), script.total_chars)
        if key in self._script_cache:
            return True
        if not self.ensure_loaded():
            return False
        texts = [c.text for c in script.cues]
        if not texts:
            return False
        vecs = self._encode(texts)
        if vecs is None:
            return False
        # 只保留最近 4 篇稿本的向量缓存
        if len(self._script_cache) >= 4:
            self._script_cache.pop(next(iter(self._script_cache)))
        self._script_cache[key] = vecs
        return True

    def match(self, text: str, script: ScriptModel, top_k: int = 3) -> list[tuple[int, float]]:
        query = (text or "").strip()
        if len(query) < 4:
            return []
        if not self.prepare(script):
            return []
        key = (script.id, round(float(script.updated_at or 0), 1), script.total_chars)
        vecs = self._script_cache.get(key)
        q = self._encode([query])
        if vecs is None or q is None or len(vecs) == 0:
            return []
        sims = (vecs @ q[0])
        k = min(top_k, len(sims))
        idx = np.argpartition(-sims, k - 1)[:k]
        idx = idx[np.argsort(-sims[idx])]
        return [(int(i), float(sims[i])) for i in idx]

    def score_cues(self, text: str, script: ScriptModel, cue_indices: list[int]) -> list[tuple[int, float]]:
        """Score selected cues directly, even when they are outside the global top-k."""
        query = (text or "").strip()
        if len(query) < 4 or not self.prepare(script):
            return []
        key = (script.id, round(float(script.updated_at or 0), 1), script.total_chars)
        vecs = self._script_cache.get(key)
        query_vec = self._encode([query])
        if vecs is None or query_vec is None:
            return []
        q = query_vec[0]
        scored = []
        for idx in dict.fromkeys(int(i) for i in cue_indices):
            if 0 <= idx < len(vecs):
                scored.append((idx, float(vecs[idx] @ q)))
        return scored

    def score_texts(self, query: str, candidates: list[str]) -> list[float]:
        """Score arbitrary candidate texts against one query using the loaded embedding model."""
        query = (query or "").strip()
        candidates = [(text or "").strip() for text in candidates]
        if len(query) < 2 or not candidates or any(len(text) < 2 for text in candidates):
            return []
        vectors = self._encode([query, *candidates])
        if vectors is None:
            return []
        return [float(vectors[index + 1] @ vectors[0]) for index in range(len(candidates))]


_semantic_singleton: Optional[SemanticMatcher] = None
_semantic_lock = threading.Lock()


def get_semantic() -> SemanticMatcher:
    global _semantic_singleton
    with _semantic_lock:
        if _semantic_singleton is None:
            _semantic_singleton = SemanticMatcher()
        return _semantic_singleton
