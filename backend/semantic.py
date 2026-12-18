"""本地语义召回兜底：中文用 BAAI/bge-small-zh-v1.5（本地 PyTorch 权重），
英文/双语稿用本地 Ollama 的 bge-m3 多语言向量（HTTP，离线本机）。

只在字面/拼音/音素对齐都找不到候选（低置信度）时异步启用：把最近听到的话编码成向量，
在稿件“当前位置附近未来几句”的向量里找最相似的一段，作为候选位置交给会话层做保守确认。
字面证据永远优先；英文侧只做局部前向召回，绝不跨大段瞬移，模型不可用时安全跳过。
"""
from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional

import numpy as np

from .config import settings
from .script_model import ScriptModel

_OLLAMA_RETRY_SECONDS = 30.0


class SemanticMatcher:
    def __init__(
        self,
        model_dir: Optional[Path] = None,
        ollama_base_url: Optional[str] = None,
        multilingual_model: Optional[str] = None,
    ):
        self.model_dir = Path(model_dir or settings.semantic_model_dir)
        base_url = ollama_base_url or settings.ollama_base_url
        self.ollama_base_url = str(base_url).rstrip("/")
        self.multilingual_model = str(multilingual_model or getattr(settings, "semantic_multilingual_model", "bge-m3"))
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
        # Ollama 多语言向量（bge-m3）状态
        self._ollama_available: Optional[bool] = None
        self._ollama_failed_at: float = 0.0
        self._ollama_error: str = ""
        self._ollama_lock = threading.Lock()

    def status(self) -> dict:
        return {
            "available": self.available,
            "model": "bge-small-zh-v1.5",
            "loaded": self._loaded,
            "loading": self._loading,
            "error": self.error,
            "multilingual_model": self.multilingual_model,
            "multilingual_available": self._ollama_available is True,
            "multilingual_error": self._ollama_error,
        }

    # ------------------------------------------------------------------ 中文本地模型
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

    def _encode_zh(self, texts: list[str]) -> Optional[np.ndarray]:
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

    # ------------------------------------------------------------------ 英文/多语言（Ollama bge-m3）
    def _ollama_ready(self) -> bool:
        if self._ollama_available is True:
            return True
        if self._ollama_available is False and (time.monotonic() - self._ollama_failed_at) < _OLLAMA_RETRY_SECONDS:
            return False
        return True  # 未检测/已过退避期：尝试一次

    def _ollama_request(self, path: str, payload: dict, timeout: float) -> Optional[dict]:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"{self.ollama_base_url}{path}",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
            obj = json.loads(raw.decode("utf-8", errors="ignore"))
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None

    def _encode_ollama(self, texts: list[str], timeout_override: Optional[float] = None) -> Optional[np.ndarray]:
        if not texts:
            return None
        with self._ollama_lock:
            if not self._ollama_ready():
                return None
            timeout = timeout_override if timeout_override else max(0.4, float(getattr(settings, "semantic_ollama_timeout_ms", 1800)) / 1000.0)
            vecs: Optional[list[list[float]]] = None
            # 新接口 /api/embed 支持批量；旧接口 /api/embeddings 逐条
            obj = self._ollama_request(
                "/api/embed",
                {"model": self.multilingual_model, "input": texts},
                timeout=timeout,
            )
            if isinstance(obj, dict) and isinstance(obj.get("embeddings"), list) and len(obj["embeddings"]) == len(texts):
                vecs = obj["embeddings"]
            else:
                single = self._ollama_request(
                    "/api/embeddings",
                    {"model": self.multilingual_model, "prompt": texts[0]},
                    timeout=timeout,
                )
                if not isinstance(single, dict) or not isinstance(single.get("embedding"), list):
                    self._ollama_available = False
                    self._ollama_failed_at = time.monotonic()
                    self._ollama_error = (
                        f"Ollama 多语言向量模型 {self.multilingual_model} 不可用"
                        f"（{self.ollama_base_url}），英文语义兜底已安全跳过"
                    )
                    return None
                if len(texts) == 1:
                    vecs = [single["embedding"]]
                else:
                    vecs = [single["embedding"]]
                    for extra in texts[1:]:
                        one = self._ollama_request(
                            "/api/embeddings",
                            {"model": self.multilingual_model, "prompt": extra},
                            timeout=timeout,
                        )
                        if not isinstance(one, dict) or not isinstance(one.get("embedding"), list):
                            self._ollama_available = False
                            self._ollama_failed_at = time.monotonic()
                            self._ollama_error = "Ollama 多语言向量批量编码失败"
                            return None
                        vecs.append(one["embedding"])
            try:
                arr = np.asarray(vecs, dtype=np.float32)
                if arr.ndim != 2 or arr.shape[0] != len(texts):
                    return None
                norms = np.linalg.norm(arr, axis=1, keepdims=True)
                norms[norms <= 1e-8] = 1.0
                self._ollama_available = True
                self._ollama_error = ""
                return (arr / norms).astype(np.float32)
            except Exception as exc:
                self._ollama_available = False
                self._ollama_failed_at = time.monotonic()
                self._ollama_error = f"多语言向量解析失败：{exc}"
                return None

    # ------------------------------------------------------------------ 统一入口
    @staticmethod
    def _encoder_for(script: ScriptModel, lang: Optional[str] = None) -> str:
        script_lang = lang or getattr(script, "language", "zh") or "zh"
        return "ollama" if script_lang in ("en", "mixed") else "zh"

    def _encode(self, texts: list[str], encoder: str = "zh") -> Optional[np.ndarray]:
        if encoder == "ollama":
            return self._encode_ollama(texts)
        return self._encode_zh(texts)

    def warm_multilingual(self) -> bool:
        """后台预热 Ollama bge-m3（编码一个短探针），失败只记录状态不抛错。

        模型首次加载到显存/内存需要数秒（实测冷启动约 4–6s），远超实时兜底的 1.8s 超时，
        所以预热使用更长的冷启动超时；预热完成后实时编码通常只需几十毫秒。
        """
        cold_timeout = max(15.0, float(getattr(settings, "semantic_ollama_timeout_ms", 1800)) / 1000.0)
        vec = self._encode_ollama(["warmup"], timeout_override=cold_timeout)
        return vec is not None

    def _cache_key(self, script: ScriptModel, encoder: str) -> tuple:
        return (script.id, round(float(script.updated_at or 0), 1), script.total_chars, encoder)

    def prepare(self, script: ScriptModel, lang: Optional[str] = None) -> bool:
        encoder = self._encoder_for(script, lang)
        key = self._cache_key(script, encoder)
        if key in self._script_cache:
            return True
        texts = [c.text for c in script.cues]
        if not texts:
            return False
        vecs = self._encode(texts, encoder)
        if vecs is None:
            return False
        # 只保留最近 6 篇稿本的向量缓存
        if len(self._script_cache) >= 6:
            self._script_cache.pop(next(iter(self._script_cache)))
        self._script_cache[key] = vecs
        return True

    def match(self, text: str, script: ScriptModel, top_k: int = 3, lang: Optional[str] = None) -> list[tuple[int, float]]:
        query = (text or "").strip()
        min_len = 4 if self._encoder_for(script, lang) == "zh" else 8
        if len(query) < min_len:
            return []
        encoder = self._encoder_for(script, lang)
        if not self.prepare(script, lang):
            return []
        key = self._cache_key(script, encoder)
        vecs = self._script_cache.get(key)
        q = self._encode([query], encoder)
        if vecs is None or q is None or len(vecs) == 0:
            return []
        sims = (vecs @ q[0])
        k = min(top_k, len(sims))
        idx = np.argpartition(-sims, k - 1)[:k]
        idx = idx[np.argsort(-sims[idx])]
        return [(int(i), float(sims[i])) for i in idx]


_semantic_singleton: Optional[SemanticMatcher] = None
_semantic_lock = threading.Lock()


def get_semantic() -> SemanticMatcher:
    global _semantic_singleton
    with _semantic_lock:
        if _semantic_singleton is None:
            _semantic_singleton = SemanticMatcher()
        return _semantic_singleton