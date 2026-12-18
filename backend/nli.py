"""Local Chinese natural-language-inference model for semantic-lab experiments."""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Optional

from .config import settings


class NliMatcher:
    def __init__(self, model_dir: Optional[Path] = None):
        self.model_dir = Path(model_dir or settings.models_dir / "Erlangshen-Roberta-110M-NLI")
        self.available = False
        self.error = ""
        self._loaded = False
        self._loading = False
        self._load_lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._tokenizer = None
        self._model = None
        self._torch = None
        self.load_ms = 0

    def status(self) -> dict:
        return {
            "available": self.available,
            "loaded": self._loaded,
            "loading": self._loading,
            "model": "Erlangshen-Roberta-110M-NLI",
            "model_dir": str(self.model_dir),
            "error": self.error,
            "load_ms": self.load_ms,
        }

    def ensure_loaded(self) -> bool:
        if self._loaded:
            return self.available
        with self._load_lock:
            if self._loaded:
                return self.available
            self._loading = True
            started = time.perf_counter()
            try:
                if not (self.model_dir / "config.json").is_file() or not (self.model_dir / "pytorch_model.bin").is_file():
                    raise FileNotFoundError(f"NLI 模型文件不完整：{self.model_dir}")
                import torch
                from transformers import AutoModelForSequenceClassification, AutoTokenizer

                torch.set_num_threads(max(1, min(4, (torch.get_num_threads() or 4))))
                self._tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), local_files_only=True)
                self._model = AutoModelForSequenceClassification.from_pretrained(
                    str(self.model_dir), local_files_only=True
                )
                self._model.eval()
                self._torch = torch
                self.available = True
                self.error = ""
            except Exception as exc:
                self.available = False
                self._tokenizer = None
                self._model = None
                self.error = f"NLI 模型加载失败：{exc}"
            finally:
                self._loaded = True
                self._loading = False
                self.load_ms = int((time.perf_counter() - started) * 1000)
            return self.available

    def score_pair(self, premise: str, hypothesis: str) -> dict:
        premise = (premise or "").strip()
        hypothesis = (hypothesis or "").strip()
        if len(premise) < 2 or len(hypothesis) < 2:
            raise ValueError("实际说法和当前句都至少需要 2 个字符")
        if not self.ensure_loaded():
            raise RuntimeError(self.error or "NLI 模型不可用")

        started = time.perf_counter()
        try:
            with self._infer_lock, self._torch.no_grad():
                inputs = self._tokenizer(
                    premise,
                    hypothesis,
                    truncation=True,
                    max_length=256,
                    return_tensors="pt",
                )
                logits = self._model(**inputs).logits[0]
                probs = self._torch.softmax(logits, dim=-1).cpu().tolist()
            id2label = self._model.config.id2label
            labels = {str(name).upper(): int(index) for index, name in id2label.items()}
            result = {}
            for key, aliases in {
                "contradiction": ("CONTRADICTION",),
                "neutral": ("NEUTRAL",),
                "entailment": ("ENTAILMENT",),
            }.items():
                index = next((labels[name] for name in aliases if name in labels), None)
                if index is None:
                    raise RuntimeError(f"NLI 模型标签缺失：{key}")
                result[key] = round(float(probs[index]), 4)
            label = max(result, key=result.get)
            return {
                "label": label,
                "probabilities": result,
                "latency_ms": int((time.perf_counter() - started) * 1000),
                "model": "Erlangshen-Roberta-110M-NLI",
                "direction": "前提蕴含假设",
            }
        except Exception as exc:
            self.error = f"NLI 推理失败：{exc}"
            raise


_nli_singleton: Optional[NliMatcher] = None
_nli_lock = threading.Lock()


def get_nli() -> NliMatcher:
    global _nli_singleton
    with _nli_lock:
        if _nli_singleton is None:
            _nli_singleton = NliMatcher()
        return _nli_singleton
