"""v2.0 四大极简场景 API 与实时自由听写网关。

通过 ``register_coach_routes(app)`` 在 ``app.py`` 的 SPA 兜底路由之前挂载：
- 实时自由听写 WebSocket ``/ws/coach-dictate``（独立于 CoachSession，不受提词稿对齐影响）：
  - 流式 partial 实时回显；
  - 点「答完了」``end`` 或连续模式下自动静音切句时，用 Paraformer 离线模型复核高质量终稿；
  - ASR 解码与离线复核全部放到 ``asyncio.to_thread``，不阻塞主事件循环。
- 合书考官：题库生成/模板一键导入、防剧透判分、艾宾浩斯错题本与记忆债组卷。
- 汇报急救室：确定性成绩单分析与 Qwen 一键压稿（带规则兜底）。
- 60 秒挑战：口才体检卡指标、锐评标签与分享文案。
- 模拟考官面试：开场题 → 针对性 Qwen 追问与点评 → 体检报告与问答资产沉淀。
"""
from __future__ import annotations

import asyncio
import json
import time
import uuid
from typing import Any, Optional

import numpy as np
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field

from . import coach_templates, exam_coach, speech_clinic
from .coach_store import CoachStore


# ------------------------------------------------------------------ 请求模型
class DeckRequest(BaseModel):
    text: str = ""
    title: str = ""
    template_id: str = ""
    use_llm: bool = True


class QuizEvaluateRequest(BaseModel):
    deck_id: str = ""
    item_index: int = -1
    item_id: str = ""
    answer_text: str = ""
    attempt: int = 1
    hint_used: bool = False
    give_up: bool = False


class ClinicAnalyzeRequest(BaseModel):
    script_text: str = ""
    segments: list[dict[str, Any]] = Field(default_factory=list)
    duration_s: float = 0.0
    target_s: float = 300.0
    full_transcript: str = ""


class ClinicCompressRequest(BaseModel):
    script_text: str = ""
    target_s: float = 300.0
    actual_s: float = 0.0
    use_llm: bool = True


class ChallengeRequest(BaseModel):
    topic: str = ""
    transcript: str = ""
    duration_s: float = 0.0
    max_pause_s: float = 0.0
    pause_count: int = 0
    ref_text: str = ""


class InterviewStartRequest(BaseModel):
    material: str = ""
    persona: str = "gentle"
    total_turns: int = 5


class InterviewTurnRequest(BaseModel):
    session_id: str = ""
    answer_text: str = ""
    duration_s: float = 0.0
    filler_count: int = 0


class InterviewFinishRequest(BaseModel):
    session_id: str = ""


# ------------------------------------------------------------------ 辅助函数
def _get_coach_store(app: FastAPI) -> CoachStore:
    store = getattr(app.state, "coach_store", None)
    tdb = getattr(app.state, "training_db", None)
    if store is None:
        if tdb is None:
            raise HTTPException(status_code=503, detail="本地训练数据库尚未就绪，请稍后再试")
        store = CoachStore(tdb)
        app.state.coach_store = store
    return store


def _get_interview_engine(app: FastAPI) -> exam_coach.InterviewEngine:
    eng = getattr(app.state, "interview_engine", None)
    if eng is None:
        eng = exam_coach.InterviewEngine()
        app.state.interview_engine = eng
    return eng


def _llm_for(app: FastAPI, use_llm: bool = True) -> Any:
    if not use_llm:
        return None
    return getattr(app.state, "llm", None)


def _count_fillers_in_text(text: str) -> int:
    return int(speech_clinic.find_fillers(text)["total"])


def _row_to_item(d: dict[str, Any]) -> dict[str, Any]:
    return {
        "index": d.get("row_index", 0),
        "item_id": d["item_id"],
        "deck_id": d["deck_id"],
        "question": d["question"],
        "points": d["points"],
        "skeleton": d["skeleton"],
        "ref_answer": d["ref_answer"],
        "lang": d["lang"],
        "mastery": d.get("mastery", 0),
        "status": d.get("status", "new"),
    }


def _list_deck_rows(store: CoachStore, deck_id: str) -> list[dict[str, Any]]:
    with store._lock:
        rows = store._conn.execute(
            "SELECT rowid AS _rid, * FROM coach_quiz_items WHERE deck_id = ? ORDER BY rowid ASC",
            (deck_id,),
        ).fetchall()
    out = []
    for i, r in enumerate(rows):
        d = dict(r)
        try:
            d["points"] = json.loads(d.get("points_json") or "[]")
        except Exception:
            d["points"] = []
        d["row_index"] = i
        out.append(d)
    return out


# ------------------------------------------------------------------ 实时自由听写 WS 会话状态
class _DictateStream:
    """单连接听写状态机（支持 push 手动作答段与 continuous 自动切句两种模式）。"""

    def __init__(self, engine: Any) -> None:
        self.engine = engine
        self.lock = asyncio.Lock()
        self.lang = "zh"
        self.mode = "push"
        self.listening = False
        self.stream = None
        self.pcm_chunks: list[np.ndarray] = []
        self.partial = ""
        self._silence_s = 0.0
        self._speech_s = 0.0
        self._has_voice = False
        self._utter_start_rel = 0.0
        self._elapsed_audio_s = 0.0
        self.background_tasks: set[asyncio.Task] = set()

    def _ensure_stream(self) -> None:
        if self.stream is None and self.engine is not None and hasattr(self.engine, "new_stream"):
            try:
                self.stream = self.engine.new_stream(lang="zh")
            except Exception:
                try:
                    self.stream = self.engine.new_stream()
                except Exception:
                    self.stream = None

    async def begin(self, lang: str = "zh", mode: str = "push") -> None:
        async with self.lock:
            self.lang = "en" if lang == "en" else "zh"
            self.mode = mode if mode in ("push", "continuous") else "push"
            self.listening = True
            self._elapsed_audio_s = 0.0
            self._utter_start_rel = 0.0
            self._reset_state()

    def _reset_state(self) -> None:
        self.pcm_chunks = []
        self.partial = ""
        self._silence_s = 0.0
        self._speech_s = 0.0
        self._has_voice = False
        self.stream = None
        self._ensure_stream()

    def _pcm_float(self) -> np.ndarray:
        if not self.pcm_chunks:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(self.pcm_chunks)

    async def _refine_long_audio(self, pcm: np.ndarray, stream_fallback: str) -> str:
        """Paraformer 离线复核：refine 单次只处理最近 20 秒，故 >19 秒按 18 秒切块复核后拼接。

        安全策略：只有当所有分块都拿到非空文本时才采用分块拼接结果；任意块失败立即整体回退到
        完整流式转写 stream_fallback，保证绝不多字、绝不少字。
        """
        if self.engine is None or pcm.size < 3200:
            return stream_fallback
        n = pcm.size
        dur = n / 16000.0
        try:
            if dur <= 19.0:
                txt = await asyncio.to_thread(self.engine.refine, pcm, stream_fallback, self.lang)
                return (txt or "").strip() or stream_fallback
            block_len = 18 * 16000
            parts: list[str] = []
            idx = 0
            while idx < n:
                block = pcm[idx: idx + block_len]
                # 尾块过短（<1 秒）时并入前一块处理或直接跳过（前面块已覆盖前部，仅避免重复读 1 秒碎片）
                if n - idx < 16000 and parts:
                    break
                idx += block_len
                t = await asyncio.to_thread(self.engine.refine, block, "", self.lang)
                t = (t or "").strip()
                if not t:
                    return stream_fallback
                parts.append(t)
            merged = "".join(parts).strip()
            return merged or stream_fallback
        except Exception:
            return stream_fallback

    def _track_voice_and_maybe_cut(self, samples: np.ndarray) -> Optional[tuple[np.ndarray, float, float, str]]:
        """continuous 模式下按能量 RMS 自动切分静音停顿句；返回 (音频, start_s, end_s, 流式partial)。"""
        dur = samples.size / 16000.0
        self._elapsed_audio_s += dur
        rms = float(np.sqrt(np.mean(samples * samples))) if samples.size else 0.0
        self.pcm_chunks.append(samples)

        if rms >= 0.010:
            self._silence_s = 0.0
            self._speech_s += dur
            self._has_voice = True
            if self._speech_s <= dur * 1.5:
                self._utter_start_rel = max(0.0, self._elapsed_audio_s - self._speech_s)
        else:
            self._silence_s += dur

        # 单句最长 22 秒强制切一次，防止 20 秒复核窗口截断与内存膨胀
        cur_audio = self._pcm_float()
        cur_dur = cur_audio.size / 16000.0
        cut_by_silence = self._has_voice and self._speech_s >= 0.45 and self._silence_s >= 1.25
        cut_by_len = self._speech_s >= 0.6 and cur_dur >= 22.0
        if self.mode == "continuous" and (cut_by_silence or cut_by_len):
            start_s = self._utter_start_rel
            end_s = self._elapsed_audio_s - (self._silence_s if cut_by_silence else 0.0)
            utt_pcm = cur_audio.copy()
            partial = self.partial
            self._reset_state()
            self._utter_start_rel = self._elapsed_audio_s
            return utt_pcm, start_s, max(start_s + 0.3, end_s), partial
        return None

    async def feed(self, pcm_bytes: bytes) -> list[dict[str, Any]]:
        if len(pcm_bytes) < 2:
            return []
        pcm_bytes = pcm_bytes[: 256 * 1024]
        try:
            samples = np.frombuffer(pcm_bytes, dtype="<i2").astype(np.float32) / 32768.0
        except Exception:
            return []
        if samples.size == 0:
            return []

        out_msgs: list[dict[str, Any]] = []
        cut_info: Optional[tuple[np.ndarray, float, float, str]] = None
        async with self.lock:
            if not self.listening:
                return []
            cut_info = self._track_voice_and_maybe_cut(samples)
            if cut_info is None:
                # 流式解码（静音也送以推进 VAD/端点检测，但避免把纯静音长段送去 refine）
                self._ensure_stream()
                if self.stream is not None and self.engine is not None:
                    try:
                        lang = "zh" if self.lang == "zh" else "bilingual"
                        text, _ep = await asyncio.to_thread(self.engine.accept_and_decode, self.stream, samples, lang)
                        if text:
                            self.partial = text
                    except Exception:
                        pass
                if self.mode == "continuous" and not self._has_voice:
                    return []
                out_msgs.append({"type": "partial", "text": self.partial})

        if cut_info is not None:
            utt_pcm, start_s, end_s, partial = cut_info
            task = asyncio.create_task(self._emit_cut_segment(utt_pcm, start_s, end_s, partial))
            self.background_tasks.add(task)
            task.add_done_callback(self.background_tasks.discard)
        return out_msgs

    async def _emit_cut_segment(self, pcm: np.ndarray, start_s: float, end_s: float, partial: str) -> str:
        text = await self._refine_long_audio(pcm, partial)
        return text

    async def end_utterance(self) -> dict[str, Any]:
        async with self.lock:
            self.listening = False if self.mode == "push" else True
            pcm = self._pcm_float()
            partial = self.partial
            lang = self.lang
            mode = self.mode
            dur = pcm.size / 16000.0
            # 重置为下一段干净状态
            self._reset_state()
        if dur < 0.15:
            return {"type": "final", "text": "", "duration_s": round(dur, 2), "segments": []}
        text = await self._refine_long_audio(pcm, partial)
        return {
            "type": "final",
            "text": text,
            "duration_s": round(dur, 2),
            "lang": lang,
            "mode": mode,
            "segments": [{"text": text, "start_s": 0.0, "end_s": round(dur, 2)}] if text else [],
        }

    async def cancel(self) -> None:
        async with self.lock:
            self._reset_state()

    async def close(self) -> None:
        self.listening = False
        for t in list(self.background_tasks):
            t.cancel()
        self.pcm_chunks = []
        self.stream = None


def register_coach_routes(app: FastAPI) -> None:
    """挂载所有 v2.0 路由。必须在 SPA ``/{full_path:path}`` 兜底之前调用。"""

    # ------------------------------------------------------------ 实时自由听写 WebSocket
    @app.websocket("/ws/coach-dictate")
    async def ws_coach_dictate(websocket: WebSocket) -> None:
        await websocket.accept()
        engine = getattr(app.state, "engine", None)
        st = _DictateStream(engine)
        send_lock = asyncio.Lock()
        closed = {"v": False}

        async def send_safe(obj: dict[str, Any]) -> None:
            if closed["v"]:
                return
            try:
                payload = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
                async with send_lock:
                    await websocket.send_text(payload)
            except Exception:
                closed["v"] = True

        # 自动切句的 final 结果通过后台包装器回传（把 task 改成包装发送）
        orig_emit = st._emit_cut_segment

        async def emit_and_send(pcm: np.ndarray, start_s: float, end_s: float, partial: str) -> str:
            txt = await orig_emit(pcm, start_s, end_s, partial)
            if txt:
                await send_safe({"type": "segment", "text": txt, "start_s": round(start_s, 2), "end_s": round(end_s, 2)})
            return txt

        st._emit_cut_segment = emit_and_send  # type: ignore[method-assign]

        try:
            await send_safe({"type": "ready", "engine_ready": engine is not None})
            while True:
                msg = await websocket.receive()
                mtype = msg.get("type")
                if mtype == "websocket.disconnect":
                    break
                if mtype != "websocket.receive":
                    continue
                bdata = msg.get("bytes")
                if bdata is not None:
                    for out in await st.feed(bdata):
                        await send_safe(out)
                    continue
                raw = msg.get("text")
                if not raw or len(raw) > 16384:
                    continue
                try:
                    data = json.loads(raw)
                except Exception:
                    continue
                if not isinstance(data, dict):
                    continue
                m = data.get("type")
                if m == "begin":
                    await st.begin(str(data.get("lang") or "zh"), str(data.get("mode") or "push"))
                    await send_safe({"type": "begun", "mode": st.mode})
                elif m == "end":
                    res = await st.end_utterance()
                    await send_safe(res)
                elif m == "cancel":
                    await st.cancel()
                    await send_safe({"type": "cancelled"})
                elif m == "ping":
                    await send_safe({"type": "pong", "t": time.time()})
        except WebSocketDisconnect:
            pass
        except Exception as exc:
            await send_safe({"type": "error", "message": f"听写通道异常：{str(exc)[:120]}"})
        finally:
            closed["v"] = True
            await st.close()

    # ------------------------------------------------------------ 模板与题库
    @app.get("/api/coach/templates")
    async def coach_templates_api() -> dict[str, Any]:
        items = coach_templates.get_templates()
        # 列表页默认不一次返回超长 items 全文浪费带宽；详情用 template_id 在 deck 接口取
        summary = [
            {
                "id": t["id"], "scene": t["scene"], "title": t["title"], "subtitle": t["subtitle"],
                "badge": t["badge"], "accent": t["accent"], "count": t["count"],
                "text": t.get("text", "") if t["scene"] == "clinic" else "",
            }
            for t in items
        ]
        return {"templates": summary}

    @app.get("/api/coach/templates/{template_id}")
    async def coach_template_detail(template_id: str) -> dict[str, Any]:
        for t in coach_templates.get_templates():
            if t["id"] == template_id:
                return {"template": t}
        raise HTTPException(status_code=404, detail="模板不存在")

    @app.post("/api/coach/quiz/deck")
    async def create_quiz_deck(req: DeckRequest, request: Request) -> dict[str, Any]:
        store = _get_coach_store(request.app)
        semantic = getattr(request.app.state, "semantic", None) if req.use_llm else None
        if req.template_id:
            tpl = next((t for t in coach_templates.get_templates() if t["id"] == req.template_id), None)
            if tpl is None:
                raise HTTPException(status_code=404, detail="内置题库模板不存在")
            raw_items = tpl.get("items") or []
            items = [
                {
                    "index": i,
                    "question": x["question"],
                    "ref_answer": x["ref_answer"],
                    "points": x["points"],
                    "skeleton": x["skeleton"],
                    "lang": "en" if exam_coach._is_english(x["question"] + " " + x["ref_answer"]) else "zh",
                }
                for i, x in enumerate(raw_items)
            ]
            title = req.title or tpl["title"]
            provider = "preset"
            deck_id = f"tpl_{tpl['id']}"
        else:
            if len((req.text or "").strip()) < 15:
                raise HTTPException(status_code=400, detail="请至少粘贴 15 个字以上的复习重点或题目清单")
            deck = await exam_coach.build_quiz_deck(
                _llm_for(request.app, req.use_llm), req.text, req.title, use_llm=req.use_llm, semantic=semantic,
            )
            items = deck["items"]
            title = deck["title"]
            provider = deck["provider"]
            # 自定义题库以首题+题数为哈希做稳定 deck_id（同一套资料重复粘贴不重复建库）
            deck_id = "deck_" + uuid.uuid5(uuid.NAMESPACE_URL, f"{title}|{len(items)}|{items[0]['question'] if items else ''}").hex[:12]

        if not items:
            raise HTTPException(status_code=400, detail="没能从这段文字里识别出可练习的题目，建议按「1. 题目 + 换行答案」格式粘贴")

        ids = store.register_deck_items(deck_id, title, items)
        rows = _list_deck_rows(store, deck_id)
        return {
            "deck_id": deck_id,
            "title": title,
            "provider": provider,
            "items": [_row_to_item(r) for r in rows],
            "progress": store.deck_progress(deck_id, len(ids)),
        }

    @app.get("/api/coach/quiz/items")
    async def quiz_items_by_ids(request: Request, ids: str = "", deck_id: str = "") -> dict[str, Any]:
        store = _get_coach_store(request.app)
        id_list = [x for x in str(ids or "").split(",") if x.strip()][:40]
        found: list[dict[str, Any]] = []
        if id_list:
            with store._lock:
                for iid in id_list:
                    row = store._conn.execute("SELECT * FROM coach_quiz_items WHERE item_id=?", (iid.strip(),)).fetchone()
                    if row:
                        d = dict(row)
                        try:
                            d["points"] = json.loads(d.get("points_json") or "[]")
                        except Exception:
                            d["points"] = []
                        d["row_index"] = len(found)
                        found.append(d)
            return {"items": [_row_to_item(r) for r in found], "count": len(found)}
        if deck_id:
            rows = _list_deck_rows(store, deck_id)
            return {"items": [_row_to_item(r) for r in rows], "count": len(rows)}
        return {"items": [], "count": 0}

    @app.post("/api/coach/quiz/preview")
    async def quiz_preview(req: QuizEvaluateRequest, request: Request) -> dict[str, Any]:
        """作答过程中的轻量实时反馈：只告诉已命中的点，不泄露未命中点和钩子。"""
        store = _get_coach_store(request.app)
        row = store.get_item(req.item_id) if req.item_id else None
        if row is None:
            return {"hit_points": [], "hit_count": 0}
        judged = exam_coach.judge_points(row["points"], req.answer_text, semantic=None)
        hits = [r["text"] for r in judged if r["hit"]]
        return {"hit_points": hits, "hit_count": len(hits), "total_points": len(row["points"])}

    @app.post("/api/coach/quiz/evaluate")
    async def evaluate_quiz(req: QuizEvaluateRequest, request: Request) -> dict[str, Any]:
        store = _get_coach_store(request.app)
        row: Optional[dict[str, Any]] = None
        if req.item_id:
            row = store.get_item(req.item_id)
        if row is None and req.deck_id and req.item_index >= 0:
            rows = _list_deck_rows(store, req.deck_id)
            if 0 <= req.item_index < len(rows):
                row = rows[req.item_index]
        if row is None:
            raise HTTPException(status_code=404, detail="题目不存在，请重新导入题库")

        semantic = getattr(request.app.state, "semantic", None) if not exam_coach._is_english(row["question"]) else None

        def _do_eval(sem):
            return exam_coach.evaluate_quiz_attempt(
                row, req.answer_text,
                attempt=max(1, int(req.attempt or 1)),
                hint_used=bool(req.hint_used),
                give_up=bool(req.give_up),
                semantic=sem,
            )

        # 语义向量编码放到线程池执行并设 6 秒熔断：编码模型冷启动或繁忙时立即回退纯文本判分，
        # 绝不阻塞 FastAPI 主事件循环（判分为纯函数，落库只在下方主流程执行一次，绝不重复写库）。
        res = None
        if semantic is not None:
            try:
                res = await asyncio.wait_for(asyncio.to_thread(_do_eval, semantic), timeout=6.0)
            except Exception:
                res = None
        if res is None:
            res = await asyncio.to_thread(_do_eval, None)
        # 关键防剧透防线：retry 状态下强制清空 skeleton（双保险，哪怕上游逻辑改动也不漏骨架）
        if res["status"] == "retry":
            res["skeleton"] = ""

        memory = None
        if res["status"] in ("passed", "wrong"):
            outcome = "passed" if res["status"] == "passed" else "wrong"
            memory = store.record_attempt(row["item_id"], outcome, res["score"], hint_used=bool(req.hint_used))
            # 反复错的硬骨头自动写进 training.db 的问答资产表，供答辩复盘问答库一起复盘
            if outcome == "wrong":
                store.record_qa_asset(row["question"], row["points"], source="quiz_wrong")

        deck_prog = store.deck_progress(row["deck_id"]) if row.get("deck_id") else {}
        return {
            **res,
            "item_id": row["item_id"],
            "memory": memory,
            "progress": deck_prog,
        }

    # ------------------------------------------------------------ 记忆债与错题本
    @app.get("/api/coach/memory/debt")
    async def memory_debt(request: Request) -> dict[str, Any]:
        store = _get_coach_store(request.app)
        return store.memory_debt_summary()

    @app.get("/api/coach/wrong-book")
    async def wrong_book(request: Request, deck_id: str = "") -> dict[str, Any]:
        store = _get_coach_store(request.app)
        items = store.wrong_items_for_deck(deck_id)
        return {"items": items, "count": len(items)}

    # ------------------------------------------------------------ 汇报急救室
    @app.post("/api/coach/clinic/analyze")
    async def clinic_analyze(req: ClinicAnalyzeRequest, request: Request) -> dict[str, Any]:
        return speech_clinic.analyze_clinic(
            req.script_text, req.segments, req.duration_s, req.target_s, req.full_transcript,
        )

    @app.post("/api/coach/clinic/compress")
    async def clinic_compress(req: ClinicCompressRequest, request: Request) -> dict[str, Any]:
        if len((req.script_text or "").strip()) < 10:
            raise HTTPException(status_code=400, detail="请先粘贴需要压缩的讲稿")
        return await speech_clinic.compress_script(
            _llm_for(request.app, req.use_llm), req.script_text, req.target_s, req.actual_s, use_llm=req.use_llm,
        )

    # ------------------------------------------------------------ 60 秒挑战
    @app.get("/api/coach/challenge/topics")
    async def challenge_topics() -> dict[str, Any]:
        return {"topics": speech_clinic.TOPICS_POOL, "ref_text": coach_templates.REPORT_TEMPLATE_TEXT}

    @app.post("/api/coach/challenge/evaluate")
    async def challenge_evaluate(req: ChallengeRequest) -> dict[str, Any]:
        return speech_clinic.evaluate_challenge(
            req.topic, req.transcript, req.duration_s, req.max_pause_s, req.pause_count, req.ref_text,
        )

    # ------------------------------------------------------------ 模拟考官面试
    @app.post("/api/coach/interview/start")
    async def interview_start(req: InterviewStartRequest, request: Request) -> dict[str, Any]:
        engine = _get_interview_engine(request.app)
        return engine.start(req.material, req.persona, req.total_turns)

    @app.post("/api/coach/interview/turn")
    async def interview_turn(req: InterviewTurnRequest, request: Request) -> dict[str, Any]:
        engine = _get_interview_engine(request.app)
        store = _get_coach_store(request.app)
        try:
            res = await engine.submit_turn(
                _llm_for(request.app, True), req.session_id, req.answer_text, req.duration_s, req.filler_count,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        # 表现不稳的题目与被问倒的题自动写入问答资产库（training.db qa_items），方便答辩复盘统一查看
        if res.get("is_weak"):
            sess = engine.get(req.session_id)
            last_turn = sess["turns"][-1] if sess and sess["turns"] else None
            if last_turn:
                store.record_qa_asset(last_turn["question"], [s[:20] for s in last_turn.get("risks", [])], source="interview_weak")

        # 结束时报告也落库并沉淀最危险 3 题进问答资产
        if res.get("done") and isinstance(res.get("report"), dict):
            rep = res["report"]
            iid = store.save_interview(rep, res.get("provider", "qwen"))
            for dq in rep.get("dangerous_questions", []):
                store.record_qa_asset(dq.get("question", ""), [dq.get("reference_answer", "")[:30]], source="interview_dangerous")
            rep["saved_id"] = iid
        return res

    @app.post("/api/coach/interview/finish")
    async def interview_finish(req: InterviewFinishRequest, request: Request) -> dict[str, Any]:
        engine = _get_interview_engine(request.app)
        store = _get_coach_store(request.app)
        try:
            rep = engine.finish_early(req.session_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if not rep:
            raise HTTPException(status_code=400, detail="本轮面试还没有任何作答记录，无法生成体检报告")
        iid = store.save_interview(rep, str(rep.get("provider", "rule")))
        for dq in rep.get("dangerous_questions", []):
            store.record_qa_asset(dq.get("question", ""), [dq.get("reference_answer", "")[:30]], source="interview_dangerous")
        rep["saved_id"] = iid
        return rep
