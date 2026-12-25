"""演讲实训场景 API 与实时自由听写网关。

通过 ``register_coach_routes(app)`` 在 ``app.py`` 的 SPA 兜底路由之前挂载：
- 实时自由听写 WebSocket ``/ws/coach-dictate``（独立于 CoachSession，不受提词稿对齐影响）：
  - 流式 partial 实时回显；
  - 点「答完了」``end`` 或连续模式下自动静音切句时，用 Paraformer 离线模型复核高质量终稿；
  - ASR 解码与离线复核全部放到 ``asyncio.to_thread``，不阻塞主事件循环。
- 模拟考官面试：开场题 → 针对性 Qwen 追问与点评 → 体检报告与问答资产沉淀（内嵌演讲台「面试」标签）。
- 汇报急救室：确定性成绩单分析与 Qwen 一键压稿（带规则兜底，内嵌演讲台「急救」标签）。
- 60 秒挑战：口才体检卡指标、锐评标签与分享文案（首页免传稿挑战弹窗）。
"""
from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Optional

import numpy as np
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field

from . import coach_templates, exam_coach, speech_clinic
from .coach_store import CoachStore
from .user_store import get_user_store, user_from_request


# ------------------------------------------------------------------ 请求模型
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
    mode: str = "interview"
    qa_item_ids: list[int] = Field(default_factory=list)


class InterviewTurnRequest(BaseModel):
    session_id: str = ""
    answer_text: str = ""
    duration_s: float = 0.0
    filler_count: int = 0


class InterviewFinishRequest(BaseModel):
    session_id: str = ""


class ChallengeSaveBody(BaseModel):
    topic: str = ""
    result: dict[str, Any] = Field(default_factory=dict)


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

    def _save_user_sim_history(request: Request, rep: dict[str, Any]) -> None:
        """登录用户完成模拟（面试或答辩）后，把终局报告写入其个人历史数据看板；匿名不写个人表。"""
        u = user_from_request(request)
        if not u:
            return
        try:
            mode = str(rep.get("mode") or "interview")
            kind = "defense_sim" if mode == "defense" else "interview"
            turns_n = int(rep.get("total_turns") or 0)
            dur = float(rep.get("avg_turn_s") or 0) * max(1, turns_n)
            title = f"{rep.get('persona_label') or ''} · {turns_n}题问答"
            get_user_store(request.app).add_history(
                u["id"], kind, title, score=rep.get("score"), grade=str(rep.get("grade") or ""),
                duration_s=dur, summary=str(rep.get("summary") or ""), detail=rep,
            )
        except Exception:
            pass

    # ------------------------------------------------------------ 汇报急救室
    @app.post("/api/coach/clinic/analyze")
    async def clinic_analyze(req: ClinicAnalyzeRequest, request: Request) -> dict[str, Any]:
        res = speech_clinic.analyze_clinic(
            req.script_text, req.segments, req.duration_s, req.target_s, req.full_transcript,
        )
        u = user_from_request(request)
        if u:
            try:
                fillers = res.get("fillers") or {}
                summ = f"{res.get('time_verdict') or ''} 口水词共 {fillers.get('total', 0)} 次，语速约 {res.get('cpm', 0)} 字/分。"
                get_user_store(request.app).add_history(
                    u["id"], "clinic", "5 分钟汇报急救试讲", score=res.get("score"), grade=str(res.get("grade") or ""),
                    duration_s=req.duration_s, summary=summ, detail=res,
                )
            except Exception:
                pass
        return res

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
    async def challenge_evaluate(req: ChallengeRequest, request: Request) -> dict[str, Any]:
        res = speech_clinic.evaluate_challenge(
            req.topic, req.transcript, req.duration_s, req.max_pause_s, req.pause_count, req.ref_text,
        )
        u = user_from_request(request)
        if u:
            try:
                get_user_store(request.app).add_history(
                    u["id"], "challenge", str(req.topic or "60 秒口才挑战")[:60], score=res.get("score"),
                    grade=str(res.get("grade") or "") or ("A" if (res.get("score") or 0) >= 85 else ("B" if (res.get("score") or 0) >= 70 else "C")),
                    duration_s=req.duration_s,
                    summary=f"{res.get('tag') or ''} · {res.get('roast') or ''}", detail=res,
                )
            except Exception:
                pass
        return res

    @app.post("/api/coach/challenge/save")
    async def challenge_save(req: ChallengeSaveBody, request: Request) -> dict[str, Any]:
        """未登录测完后再登录的用户，把本次体检结果显式补存到本人看板（需本人已登录）。"""
        u = user_from_request(request)
        if not u:
            raise HTTPException(status_code=401, detail="请先登录后再保存挑战成绩")
        res = req.result or {}
        if not res or res.get("score") is None:
            raise HTTPException(status_code=400, detail="缺少有效的体检结果数据")
        sc = res.get("score")
        grade = str(res.get("grade") or "") or ("A" if (sc or 0) >= 85 else ("B" if (sc or 0) >= 70 else "C"))
        get_user_store(request.app).add_history(
            u["id"], "challenge", str(req.topic or "60 秒口才挑战")[:60], score=sc,
            grade=grade, duration_s=float(res.get("duration_s") or 60),
            summary=f"{res.get('tag') or ''} · {res.get('roast') or ''}", detail=res,
        )
        return {"ok": True}

    # ------------------------------------------------------------ 模拟（面试 + 答辩）
    @app.post("/api/coach/interview/start")
    async def interview_start(req: InterviewStartRequest, request: Request) -> dict[str, Any]:
        engine = _get_interview_engine(request.app)
        preset_qa: Optional[list[dict[str, Any]]] = None
        if req.qa_item_ids:
            tdb = getattr(request.app.state, "training_db", None)
            if tdb is None:
                raise HTTPException(status_code=503, detail="本地训练数据库尚未就绪")
            u = user_from_request(request)
            uid = str(u["id"]) if u else ""
            owned = {int(it["id"]): it for it in tdb.list_qa_items(limit=500, user_id=uid)}
            preset_qa = []
            from .self_test import build_cue_outline
            for qid in req.qa_item_ids[:10]:
                row = owned.get(int(qid))
                if row is None:
                    continue
                ref = str(row.get("reference_answer") or "").strip()
                kps: list[str] = []
                if ref:
                    try:
                        kps = build_cue_outline(ref, max_slots=4).get("slots", [])[:4]
                    except Exception:
                        kps = []
                if not kps:
                    kps = list(row.get("linked_keywords") or [])[:4]
                preset_qa.append({
                    "qa_id": int(row["id"]),
                    "question": row["question_text"],
                    "key_points": kps,
                    "reference_answer": ref,
                })
            if not preset_qa:
                raise HTTPException(status_code=404, detail="所选错题不存在或不属于当前账号")
        return engine.start(req.material, req.persona, req.total_turns, mode=req.mode, preset_qa=preset_qa)

    def _sync_qa_book_on_turn(tdb: Any, store: CoachStore, uid: str, res: dict[str, Any],
                              sess: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
        """补考/普通模拟作答后同步错题本：补考题自动销号或保留累加次数；答崩普通题入库并保留完整参考答法。"""
        last_turn = sess["turns"][-1] if sess and sess.get("turns") else None
        if last_turn is None or tdb is None:
            return None
        risks = [str(s)[:30] for s in (last_turn.get("risks") or [])]
        ref = str(last_turn.get("reference_answer") or "").strip()[:800]
        qa_id = res.get("qa_item_id")
        if qa_id:
            upd = tdb.mark_qa_result(int(qa_id), uid, passed=not bool(res.get("is_weak")))
            # 无论补考是否通过，都把本轮最新参考骨架与风险点刷新到该错题（reset_to_pending=False 不改状态与计数）
            store.record_qa_asset(
                last_turn["question"], risks, source=("qa_retry_weak" if res.get("is_weak") else "qa_retry_pass"),
                user_id=uid, reference_answer=ref, reset_to_pending=False,
            )
            if upd:
                return {"qa_id": upd["id"], "status": upd["status"], "passed": upd["status"] == "passed",
                        "review_count": upd.get("review_count", 0)}
            return None
        if res.get("is_weak"):
            store.record_qa_asset(
                last_turn["question"], risks, source="interview_weak",
                user_id=uid, reference_answer=ref, reset_to_pending=True,
            )
        return None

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

        u = user_from_request(request)
        uid = str(u["id"]) if u else ""
        tdb = getattr(request.app.state, "training_db", None)
        sess = engine.get(req.session_id)
        qr = _sync_qa_book_on_turn(tdb, store, uid, res, sess)
        if qr:
            res["qa_result"] = qr

        # 结束时报告落库；仅把真实未稳过（<58 分）的危险题沉淀进错题本，参考答法不截断
        if res.get("done") and isinstance(res.get("report"), dict):
            rep = res["report"]
            iid = store.save_interview(rep, res.get("provider", "qwen"))
            for dq in rep.get("dangerous_questions", []):
                if int(dq.get("score") or 0) < 58:
                    store.record_qa_asset(
                        dq.get("question", ""), [dq.get("reason", "")[:30]],
                        source="interview_dangerous", user_id=uid,
                        reference_answer=str(dq.get("reference_answer") or "")[:800],
                        reset_to_pending=True,
                    )
            rep["saved_id"] = iid
            if not sess.get("preset_qa"):
                _save_user_sim_history(request, rep)
            else:
                _save_user_sim_history(request, {
                    **rep,
                    "mode_label": f"错题补考（{len(rep.get('turns', []))} 题）",
                    "summary": "错题补考完成：" + str(rep.get("summary") or ""),
                })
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
            raise HTTPException(status_code=400, detail="本轮还没有任何作答记录，无法生成体检报告")
        iid = store.save_interview(rep, str(rep.get("provider", "rule")))
        u = user_from_request(request)
        uid = str(u["id"]) if u else ""
        tdb = getattr(request.app.state, "training_db", None)
        sess = engine.get(req.session_id)
        sess_turns = (sess or {}).get("turns", []) or []
        for tr in sess_turns:
            if tdb is None:
                break
            if tr.get("qa_item_id"):
                tdb.mark_qa_result(int(tr["qa_item_id"]), uid, passed=not bool(tr.get("is_weak")))
            elif tr.get("is_weak"):
                store.record_qa_asset(
                    tr.get("question", ""), tr.get("risks") or [], source="interview_finish",
                    user_id=uid, reference_answer=str(tr.get("reference_answer") or "")[:800],
                    reset_to_pending=True,
                )
        for dq in rep.get("dangerous_questions", []):
            if int(dq.get("score") or 0) < 58:
                store.record_qa_asset(
                    dq.get("question", ""), [dq.get("reason", "")[:30]],
                    source="interview_dangerous", user_id=uid,
                    reference_answer=str(dq.get("reference_answer") or "")[:800],
                    reset_to_pending=True,
                )
        rep["saved_id"] = iid
        _save_user_sim_history(request, rep)
        return rep
