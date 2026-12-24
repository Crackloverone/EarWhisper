"""开放词表 KWS 独立关键词检测快通道（不依赖流式 ASR 转写文本）。

设计要点：
1. 使用 sherpa-onnx `KeywordSpotter`（Zipformer 流式声学模型）在独立后台线程中解码，
   与主 ASR 完全并行、互不阻塞；卡壳播报或长句未端点时也能直接触发声学关键词。
2. 支持中文开放词表：通过 pypinyin（带声调）把任意中文短语编码为模型词表 token 序列，
   生成独立的 keywords 文件（只放我们的命令词，避免模型自带无关唤醒词误触发）。
3. 防误触与去重：
   - 默认只启用长收束短语（>=6 字）与唤醒词「小爱同学」，短词如「重来/跳过」仅在用户显式
     配置自定义关键词后才加入；
   - 同一关键词按 cooldown 去重；与 ASR 文本指令之间由 session 层做 1.6s 动作级去重。
4. 任何模型缺失、依赖不可用或运行时异常都安全降级（available=False），绝不影响主 ASR 会话。
"""
from __future__ import annotations

import queue
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from .config import settings

DEFAULT_END_PHRASES = (
    "我的演讲到此结束",
    "我的汇报到此结束",
    "我的答辩到此结束",
    "演讲到此结束",
    "汇报到此结束",
)

# 常见短语多音字校正（带声调拼音），保证与词表 token 精确匹配
_PHRASE_PINYIN_OVERRIDE: dict[str, list[str]] = {
    "重来": ["chóng", "lái"],
    "重讲": ["chóng", "jiǎng"],
}

# 自定义关键词文本 -> 可安全执行的 session 动作（仅显式自定义时才开放短词）
# 实测 3.3M KWS 对 4 字及以上短语检出稳定；2 字极短词（如“跳过”）声学证据不足，界面与文档推荐 4 字以上
CUSTOM_ACTION_MAP: dict[str, str] = {
    "重来": "restart_cue",
    "重来一次": "restart_cue",
    "重来这句": "restart_cue",
    "跳过": "skip",
    "跳过这句": "skip",
    "下一句吧": "skip",
    "上一句吧": "prev",
    "暂停一下": "pause",
    "继续背诵": "resume",
    "继续讲吧": "resume",
    "提醒一下": "hint",
    "提示一下": "hint",
}

DEFAULT_KEYWORD_ACTIONS: dict[str, dict[str, str]] = {
    **{p: {"kind": "end_phrase", "action": "end_phrase"} for p in DEFAULT_END_PHRASES},
    "小爱同学": {"kind": "wake", "action": "wake"},
}


def resolve_kws_model_dir() -> Optional[Path]:
    """定位完整可用的 KWS 模型目录（自动兼容新 3M 目录与已下载的 wenetspeech 3.3M 目录）。"""
    candidates = [
        Path(settings.kws_model_dir),
        Path(settings.models_dir) / "sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01",
        Path(settings.models_dir) / "kws-zh-en-3M",
    ]
    for d in candidates:
        try:
            if _pick_model_files(d) is not None:
                return d
        except Exception:
            continue
    return None


def _pick_model_files(d: Path) -> Optional[tuple[Path, Path, Path, Path]]:
    tokens = d / "tokens.txt"
    if not tokens.is_file():
        return None

    def pick(prefix: str) -> Optional[Path]:
        files = sorted(d.glob(f"{prefix}*.onnx"), key=lambda p: (0 if ".int8." in p.name else 1, len(p.name)))
        return files[0] if files else None

    enc, dec, joi = pick("encoder"), pick("decoder"), pick("joiner")
    if not (enc and dec and joi):
        return None
    return tokens, enc, dec, joi


class KeywordEncoder:
    """把中文短语编码成 KWS 的带声调拼音 token 行（`w ǒ ... @短语`）。"""

    def __init__(self, tokens_path: Path):
        self.tokens_path = Path(tokens_path)
        self.vocab: set[str] = set()
        with open(self.tokens_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.vocab.add(line.split()[0])

    def encode_phrase(self, phrase: str) -> Optional[str]:
        phrase = (phrase or "").strip()
        if not phrase:
            return None
        try:
            from pypinyin import Style, pinyin
        except Exception:
            return None
        # 支持覆盖词表作为短语子串（如「重来」→「重来一次」内嵌读 chóng 而非 zhòng）
        keys = sorted((k for k in _PHRASE_PINYIN_OVERRIDE if k), key=len, reverse=True)
        syls: list[str] = []
        i = 0
        while i < len(phrase):
            hit_key = next((k for k in keys if phrase.startswith(k, i)), None)
            if hit_key is not None:
                syls.extend(_PHRASE_PINYIN_OVERRIDE[hit_key])
                i += len(hit_key)
            else:
                j = i + 1
                while j < len(phrase) and not any(phrase.startswith(k, j) for k in keys):
                    j += 1
                seg = phrase[i:j]
                syls.extend(x[0] for x in pinyin(seg, style=Style.TONE, errors="ignore"))
                i = j
        parts: list[str] = []
        for syl in syls:
            rem = str(syl)
            while rem:
                found = None
                for L in range(min(len(rem), 8), 0, -1):
                    cand = rem[:L]
                    if cand in self.vocab:
                        found = cand
                        break
                if not found:
                    return None
                parts.append(found)
                rem = rem[len(found):]
        return f"{' '.join(parts)} @{phrase}"


class KeywordDetector:
    """后台独立线程运行的 KWS 检测器；`feed` 非阻塞投递 PCM，`drain` 由主协程消费命中结果。"""

    def __init__(
        self,
        *,
        model_dir: Optional[Path] = None,
        custom_keywords: str = "",
        num_threads: int = 1,
        keywords_threshold: float = 0.25,
        keywords_score: float = 1.0,
        num_trailing_blanks: int = 1,
        cooldown_s: float = 1.6,
        auto_start: bool = True,
    ):
        self.model_dir = Path(model_dir) if model_dir is not None else resolve_kws_model_dir()
        self.keywords_threshold = float(keywords_threshold)
        self.keywords_score = float(keywords_score)
        self.num_trailing_blanks = max(1, int(num_trailing_blanks))
        self.cooldown_s = float(cooldown_s)
        self.num_threads = max(1, int(num_threads))
        self.custom_keywords = custom_keywords or ""
        self.available = False
        self.error: Optional[str] = None
        self.load_ms = 0
        self.decode_calls = 0
        self.hit_count = 0
        self.dropped_chunks = 0
        self.last_decode_ms = 0.0
        self.decode_ms_list: list[float] = []
        self._sp = None
        self._action_map: dict[str, dict[str, str]] = {}
        self._keywords_file: Optional[Path] = None
        self._q: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=200)
        self._out: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._last_hit_at: dict[str, float] = {}
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._build_keyword_table()
        if auto_start:
            self.start()

    def _build_keyword_table(self) -> None:
        table: dict[str, dict[str, str]] = {k: dict(v) for k, v in DEFAULT_KEYWORD_ACTIONS.items()}
        for raw in str(self.custom_keywords or "").replace("，", ",").split(","):
            kw = raw.strip()
            if not kw or kw in table:
                continue
            action = CUSTOM_ACTION_MAP.get(kw, "custom_event")
            table[kw] = {"kind": "custom", "action": action}
        self._action_map = table

    def _init_spotter(self) -> None:
        t0 = time.perf_counter()
        model_dir = Path(self.model_dir) if self.model_dir is not None else None
        if model_dir is None:
            self.error = "未找到完整 KWS 模型文件（encoder/decoder/joiner/tokens）"
            self.available = False
            return
        picked = _pick_model_files(model_dir)
        if picked is None:
            self.error = f"KWS 模型目录不完整：{model_dir}"
            self.available = False
            return
        tokens, enc, dec, joi = picked
        encoder = KeywordEncoder(tokens)
        lines: list[str] = []
        valid_actions: dict[str, dict[str, str]] = {}
        for phrase, meta in self._action_map.items():
            encoded = encoder.encode_phrase(phrase)
            if encoded:
                lines.append(encoded)
                valid_actions[phrase] = meta
        if not lines:
            self.error = "无可用关键词（拼音编码失败）"
            self.available = False
            return
        cache_dir = Path(settings.data_dir) / "cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        kw_path = cache_dir / f"kws_keywords_{self.model_dir.name}.txt"
        kw_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        self._keywords_file = kw_path
        self._action_map = valid_actions

        from sherpa_onnx.keyword_spotter import KeywordSpotter

        self._sp = KeywordSpotter(
            tokens=str(tokens),
            encoder=str(enc),
            decoder=str(dec),
            joiner=str(joi),
            keywords_file=str(kw_path),
            num_threads=self.num_threads,
            max_active_paths=4,
            keywords_score=self.keywords_score,
            keywords_threshold=self.keywords_threshold,
            num_trailing_blanks=self.num_trailing_blanks,
        )
        self.model_dir = model_dir
        self.keywords_list = list(valid_actions.keys())
        self.load_ms = int((time.perf_counter() - t0) * 1000)
        self.available = True
        self.error = None

    def start(self) -> bool:
        """启动后台解码线程（同步完成模型加载，失败返回 False）。"""
        if self.available and self._thread is not None and self._thread.is_alive():
            return True
        try:
            self._init_spotter()
        except Exception as exc:
            self.available = False
            self.error = f"KWS 初始化失败：{exc}"
            return False
        self._stop.clear()
        self._thread = threading.Thread(target=self._run_loop, daemon=True, name="kws-spotter")
        self._thread.start()
        return True

    def keywords_info(self) -> list[str]:
        return list(getattr(self, "keywords_list", []))

    def feed(self, samples: np.ndarray) -> None:
        if not self.available:
            return
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return
        try:
            self._q.put_nowait(arr.copy())
        except queue.Full:
            # 丢弃最老的一帧，避免积压导致指令延迟越来越大
            try:
                self._q.get_nowait()
            except queue.Empty:
                pass
            self.dropped_chunks += 1
            try:
                self._q.put_nowait(arr.copy())
            except queue.Full:
                pass

    def _run_loop(self) -> None:
        stream = self._sp.create_stream()
        while not self._stop.is_set():
            try:
                chunk = self._q.get(timeout=0.1)
            except queue.Empty:
                continue
            t0 = time.perf_counter()
            try:
                stream.accept_waveform(16000, chunk)
                while self._sp.is_ready(stream):
                    self._sp.decode_stream(stream)
                    kw = self._sp.get_result(stream)
                    if kw:
                        self._sp.reset_stream(stream)
                        self._record_hit(kw, time.perf_counter() - t0)
                self.decode_calls += 1
                ms = (time.perf_counter() - t0) * 1000.0
                self.last_decode_ms = ms
                self.decode_ms_list.append(ms)
                if len(self.decode_ms_list) > 200:
                    self.decode_ms_list = self.decode_ms_list[-200:]
            except Exception as exc:
                self.error = f"KWS 解码异常：{exc}"
                # 流异常时重建流，继续运行
                try:
                    stream = self._sp.create_stream()
                except Exception:
                    break

    def _record_hit(self, keyword: str, decode_s: float) -> None:
        key = keyword.strip()
        meta = self._action_map.get(key, {"kind": "custom", "action": "custom_event"})
        now = time.monotonic()
        with self._lock:
            prev = self._last_hit_at.get(key, -100.0)
            if now - prev < self.cooldown_s:
                return
            self._last_hit_at[key] = now
            self.hit_count += 1
            item = {
                "keyword": key,
                "kind": meta.get("kind", "custom"),
                "action": meta.get("action", "custom_event"),
                "at": time.time(),
                "decode_ms": round(decode_s * 1000.0, 1),
            }
            self._out.append(item)
            if len(self._out) > 64:
                self._out = self._out[-64:]

    def drain(self) -> list[dict[str, Any]]:
        with self._lock:
            out, self._out = self._out, []
        return out

    def detect_offline(self, samples: np.ndarray, sample_rate: int = 16000, tail_s: float = 0.66) -> list[str]:
        """同步一次性识别一段音频中的关键词序列（用于单元测试与离线评测）。"""
        if not self.available:
            self._init_spotter()
        if not self.available or self._sp is None:
            return []
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        stream = self._sp.create_stream()
        found: list[str] = []
        step = max(160, int(sample_rate * 0.02))
        for i in range(0, arr.size, step):
            stream.accept_waveform(sample_rate, arr[i:i + step])
            while self._sp.is_ready(stream):
                self._sp.decode_stream(stream)
                kw = self._sp.get_result(stream)
                if kw:
                    found.append(kw)
                    self._sp.reset_stream(stream)
        tail = np.zeros(int(sample_rate * tail_s), dtype=np.float32)
        stream.accept_waveform(sample_rate, tail)
        try:
            stream.input_finished()
        except Exception:
            pass
        while self._sp.is_ready(stream):
            self._sp.decode_stream(stream)
            kw = self._sp.get_result(stream)
            if kw:
                found.append(kw)
                self._sp.reset_stream(stream)
        return found

    def status(self) -> dict[str, Any]:
        avg_ms = float(np.mean(self.decode_ms_list)) if self.decode_ms_list else 0.0
        return {
            "available": bool(self.available),
            "enabled": bool(self.available),
            "model_dir": str(self.model_dir) if self.model_dir else None,
            "keywords": self.keywords_info() if self.available else [],
            "keyword_count": len(self.keywords_info()) if self.available else 0,
            "hit_count": self.hit_count,
            "avg_decode_ms": round(avg_ms, 1),
            "last_decode_ms": round(self.last_decode_ms, 1),
            "dropped_chunks": self.dropped_chunks,
            "load_ms": self.load_ms,
            "error": self.error,
        }

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)


def run_keyword_selftest(samples: np.ndarray, sample_rate: int = 16000, custom_keywords: str = "") -> dict[str, Any]:
    """离线自检辅助：返回是否检出及关键词列表。"""
    det = KeywordDetector(custom_keywords=custom_keywords, auto_start=False)
    try:
        found = det.detect_offline(samples, sample_rate)
        return {"available": det.available, "found": found, "error": det.error}
    finally:
        det.close()
