"""逐字/得分点双层评测与整篇结束大模型综合评分测试。"""
import asyncio
import json
import math
from backend.script_model import normalize_text
import zlib
from types import SimpleNamespace

import numpy as np
import pytest

from backend.recite_scoring import (
    ReciteScoreService,
    ReciteScoreStore,
    build_objective_report,
    lcs_ratio,
    parse_llm_score_response,
)
from backend.script_model import build_script
from conftest import DummyLLM, cue_norm, make_harness, run, sample_script


class FakeSemantic:
    """确定性假语义编码器：包含同一组同义关键词的文本映射到同一个基向量（余弦=1），
    其余文本映射到确定性伪随机方向（互不正交重叠概率极低），用于精确测试语义匹配分支。"""

    def __init__(self, groups: list[tuple[int, list[str]]], dim: int = 64):
        self.groups = groups
        self.dim = dim

    def _encode(self, texts, encoder="zh"):
        out = []
        for t in texts:
            v = None
            for gi, kws in self.groups:
                if any(kw in t for kw in kws):
                    e = np.zeros(self.dim, dtype=np.float32)
                    e[gi % self.dim] = 1.0
                    v = e
                    break
            if v is None:
                seed = zlib.crc32(str(t).encode("utf-8"))
                rng = np.random.RandomState(seed)
                raw = rng.randn(self.dim).astype(np.float32)
                v = raw / (np.linalg.norm(raw) + 1e-9)
            out.append(v)
        return np.stack(out, axis=0)


def _multi_script():
    text = (
        "青年一代要有坚定的理想信念，把个人追求融入国家发展。\n"
        "担当精神体现在面对困难时不退缩，主动承担起应尽的责任。\n"
        "奉献不是一句口号，而是落实在日常学习和工作的每一件小事里。\n"
    )
    return build_script(text, title="青春与担当", scene="背诵", source="test", script_id="recite-coach-test")


# ------------------------------------------------------------------ 纯函数层
def test_lcs_ratio_for_missing_and_extra():
    assert lcs_ratio("今天天气很好", "今天天气很好") == 1.0
    assert 0.4 < lcs_ratio("今天天气很好", "今天很好") < 0.7
    # 多背了下一句不应拉低本句还原率
    assert lcs_ratio("今天天气很好", "今天天气很好明天我们去公园") == 1.0
    assert lcs_ratio("任意原句", "") == 0.0


def test_key_points_vs_strict_double_layer():
    script = _multi_script()
    # 用户对第 0 句换了说法，第 1 句没讲到
    spoken = {0: ["年轻人要有坚定的信念，把个人理想融入国家发展"]}
    # 同义词组：理想信念 ↔ 信念理想；融入 ↔ 融入（FakeSemantic 按组给向量）
    sem = FakeSemantic([
        (0, ["理想信念", "信念"]),
        (1, ["国家发展", "国家"]),
        (2, ["退缩", "担当"]),
        (3, ["责任", "应尽"]),
        (4, ["奉献", "口号"]),
        (5, ["日常", "小事"]),
    ])
    # 语义向量编码器：把同义要点通过 groups 对齐（此处构造要点语义指纹更直接——给 custom 要点）
    cue_stats = {0: {"whisper_count": 0, "max_dep_level": 0, "max_stage_label": ""}}
    obj_kp = build_objective_report(
        script, spoken, cue_stats, {0}, eval_mode="key_points", semantic=sem
    )
    obj_strict = build_objective_report(
        script, spoken, cue_stats, {0}, eval_mode="strict", semantic=sem
    )
    # key_points 模式下覆盖率取要点得分，strict 模式覆盖率严格等于逐字还原度
    assert obj_strict["coverage"] == obj_strict["verbatim"]
    assert obj_kp["coverage"] >= obj_kp["verbatim"] - 0.15
    # 未尝试的句不进入 attempted_count
    assert obj_kp["attempted_count"] == 1 and obj_kp["completion_ratio"] < 1.0

    # 语义向量不可用时回退纯文本方法且不报错
    obj_offline = build_objective_report(script, spoken, cue_stats, {0}, eval_mode="key_points", semantic=None)
    assert obj_offline["semantic_used"] is False
    assert obj_offline["cue_details" if "cue_details" in obj_offline else "cue_rows"][0]["points"][0]["method"] == "lexical"


def test_semantic_synonym_hit_with_controlled_vectors():
    from backend.recite_scoring import score_points_against_spoken

    pt = "创新是发展的第一动力"
    spoken = "科技进步是推动发展的首要引擎"
    # 把两个文本放入同一语义组 → 向量完全相同（余弦 1.0），但字面重合少
    sem = FakeSemantic([(0, ["创新", "科技进步"])])
    vecs = {}
    mat = sem._encode([pt, "科技进步是推动发展的首要引擎"])
    vecs[pt] = mat[0]
    vecs["科技进步是推动发展的首要引擎"] = mat[1]
    # 直接构造 vectors 字典包含 chunk 规范化文本
    from backend.script_model import normalize_text
    vectors = {pt: mat[0], normalize_text(spoken): mat[1]}
    scored = score_points_against_spoken([pt], spoken, vectors=vectors)
    assert scored[0]["semantic"] is not None and scored[0]["semantic"] > 0.9
    assert scored[0]["hit"] is True and scored[0]["method"] == "semantic+lexical"
    # 不给向量则纯文本判定不应命中（字面差异大）
    scored_lex = score_points_against_spoken([pt], spoken, vectors=None)
    assert scored_lex[0]["hit"] is False


def test_no_self_dot_vector_bug_and_partial_semantic():
    """防止把要点自身放进向量候选导致余弦恒为 1；同时验证同义/沾边/无关三档区分度。"""
    from backend.recite_scoring import score_points_against_spoken, _batch_vectors

    pt = "山河破碎仁人志士"
    spoken = "今天天气很好我们去公园散步"
    vectors = {
        pt: np.array([1.0, 0.0]),
        normalize_text(spoken): np.array([0.0, 1.0]),
    }
    r_unrelated = score_points_against_spoken([pt], spoken, vectors=vectors)[0]
    assert r_unrelated["semantic"] is not None and r_unrelated["semantic"] < 0.05
    assert r_unrelated["score"] < 0.1 and r_unrelated["hit"] is False

    # 模拟真实 bge 分布：同义换说法余弦 0.69 → 应判命中；只沾边 0.598 → 给部分分但不判完全命中
    sim_syn = 0.69
    syn_vec = np.array([sim_syn, math.sqrt(1 - sim_syn ** 2)])
    r_syn = score_points_against_spoken([pt], spoken, vectors={pt: np.array([1.0, 0.0]), normalize_text(spoken): syn_vec})[0]
    assert r_syn["hit"] is True and 0.6 < r_syn["score"] < 0.8

    sim_part = 0.598
    part_vec = np.array([sim_part, math.sqrt(1 - sim_part ** 2)])
    r_part = score_points_against_spoken([pt], spoken, vectors={pt: np.array([1.0, 0.0]), normalize_text(spoken): part_vec})[0]
    assert r_part["hit"] is False and 0.25 < r_part["score"] < 0.45

    # _batch_vectors 对带标点原文与规范化文本两种 key 都能查到同一向量
    class _Enc:
        def _encode(self, texts, encoder="zh"):
            return np.array([[1.0, 0.5] for _ in texts], dtype=float)

    vm = _batch_vectors(["国家破碎，的时候"], _Enc(), "zh")
    assert "国家破碎，的时候" in vm and normalize_text("国家破碎，的时候") in vm


def test_parse_llm_score_clamps_hallucination():
    script = _multi_script()
    obj = {
        "baseline_score": 60.0, "coverage": 0.62, "verbatim": 0.58, "fluency": 0.7, "independence": 0.6,
        "attempted_count": 2, "total_cues": len(script.cues), "total_whispers": 2, "manual_hints": 0,
        "eval_mode": "key_points", "cue_rows": [],
    }
    raw = json.dumps({
        "score": 999,
        "summary": "整体不错",
        "dimensions": {"coverage": 500, "accuracy": -10, "fluency": 75, "independence": 70},
        "strengths": ["第一句完整"],
        "problems": [
            {"cue_index": 999, "issue": "根本不存在的句子"},
            {"cue_index": 1, "issue": "漏了责任要点", "suggestion": "重背第2句"},
        ],
        "priority_cues": [1, 888, -3],
    }, ensure_ascii=False)
    parsed = parse_llm_score_response(raw, obj)
    # 与基线 60 的偏差限制在 ±22 以内
    assert 38.0 <= parsed["score"] <= 82.0
    assert all(0 <= v <= 100 for v in parsed["dimensions"].values())
    indices = [p["cue_index"] for p in parsed["problems"]]
    assert 999 not in indices and 1 in indices
    assert 888 not in parsed["priority_cues"] and -3 not in parsed["priority_cues"]
    assert parsed["fallback"] is False

    with pytest.raises(Exception):
        parse_llm_score_response("完全不是JSON的内容", obj)


def test_store_persistence(tmp_path):
    store = ReciteScoreStore(tmp_path / "scores.json")
    report = {"report_id": "r1", "session_id": "s1", "script_id": "sc", "score": 88, "created_at": 1}
    store.save(report)
    store2 = ReciteScoreStore(tmp_path / "scores.json")  # 重新打开读盘
    assert store2.get(report_id="r1")["score"] == 88
    assert store2.get(session_id="s1")["report_id"] == "r1"
    assert store2.recent_history("sc")[0]["score"] == 88


# ------------------------------------------------------------------ 会话端到端集成
def _fake_llm_with_score(score_value=84):
    """构造带 complete 的假 LLM：区分语义线索、得分要点和最终评分三类请求并记录入参。"""
    captured = {"prompts": [], "score_calls": 0}
    state = {"fail_score": False, "bad_json": False}

    class _FakeLLM(DummyLLM):
        ollama_model = "qwen2.5-test"

        def __init__(self):
            super().__init__(delay=0.0)

        async def complete(self, system_prompt, user_prompt, **kwargs):
            captured["prompts"].append(user_prompt)
            if "背诵考评官" in system_prompt:
                captured["score_calls"] += 1
                if state["fail_score"]:
                    raise RuntimeError("ollama 服务不可用")
                if state["bad_json"]:
                    return "这不是合法的JSON", "qwen2.5-test", "ollama"
                # 检查模型确实收到了用户所讲文本，而不是收到空内容
                payload = {
                    "score": score_value,
                    "summary": "整篇结构清楚，第二句的责任要点讲得不够充分，建议重点加固。",
                    "dimensions": {"coverage": 85, "accuracy": 80, "fluency": 84, "independence": 82},
                    "strengths": ["开场独立、表达自然"],
                    "problems": [{"cue_index": 1, "issue": "担当后面的责任阐述略简", "suggestion": "把责任与不退缩连起来记"}],
                    "priority_cues": [1],
                }
                return json.dumps(payload, ensure_ascii=False), "qwen2.5-test", "ollama"
            if "得分要点" in user_prompt:
                return '{"0": ["理想信念"], "1": ["责任担当"], "2": ["日常奉献"]}', "qwen2.5-test", "ollama"
            return '{"0": "先想青年人该有什么追求", "1": "遇到困难时的态度与责任", "2": "把大道理落到每天的小事"}', "qwen2.5-test", "ollama"

    return _FakeLLM(), captured, state


def test_manual_stop_triggers_llm_score_with_full_transcript(harness_factory, tmp_path):
    async def scene():
        script = _multi_script()
        fake_llm, captured, _state = _fake_llm_with_score(84)
        h = harness_factory(
            config={"scene_mode": "recite", "recite_strategy": "coach", "threshold": 3.0, "repeat_limit": 3},
            llm=fake_llm, script=script,
        )
        # harness_factory 负责会话收尾清理；手动接入 service 与 store
        store = ReciteScoreStore(tmp_path / "scores.json")
        service = ReciteScoreService(llm=fake_llm, semantic=None, store=store)
        s = h.session
        s.recite_scorer = service
        s.start_ticker()

        await s.start()
        # 用户背了前两句（第2句略简化），第3句没背就手动结束
        await s.sim_text(script.cues[0].text)
        partial_second = "担当精神体现在面对困难时不退缩"
        await s.sim_text(partial_second)
        await s.stop(reset=False)

        done = None
        for _ in range(200):
            for m in h.of("recite_score"):
                if m.get("status") == "done":
                    done = m
                    break
            if done:
                break
            await asyncio.sleep(0.03)

        assert done is not None, "手动结束后必须收到大模型评分完成推送"
        report = done["report"]
        assert report["provider"] == "ollama" and report["model"] == "qwen2.5-test"
        assert report["fallback"] is False
        assert report["grade"] and isinstance(report["score"], int)
        assert report["dimensions"] and set(report["dimensions"]) == {"coverage", "accuracy", "fluency", "independence"}
        assert report["priority_items"] and report["priority_items"][0]["cue_index"] == 1
        assert report["priority_items"][0]["text"] == script.cues[1].text

        # 核心验证：大模型收到的 user_prompt 里包含用户整篇真实讲过的内容
        score_prompts = [p for p in captured["prompts"] if "【用户整篇连续转写" in p]
        assert len(score_prompts) == 1
        assert partial_second in score_prompts[0]

        # 持久化与状态查询（REST 底层复用 session_status）
        st = service.session_status(s.id)
        assert st["status"] == "done" and st["report"]["report_id"] == report["report_id"]
        assert ReciteScoreStore(tmp_path / "scores.json").get(session_id=s.id) is not None

        # 幂等：同一次结束再次触发不会重复调用大模型
        s._maybe_trigger_recite_score()
        await asyncio.sleep(0.1)
        assert captured["score_calls"] == 1
        s.close()

    run(scene())


def test_auto_finish_at_script_end_also_scores(harness_factory, tmp_path):
    """顺背自动跟到稿末（不经过 stop()）同样触发整篇评分。"""
    async def scene():
        script = _multi_script()
        fake_llm, captured, _state = _fake_llm_with_score(90)
        h = harness_factory(
            config={"scene_mode": "recite", "recite_strategy": "coach", "threshold": 3.0},
            llm=fake_llm, script=script,
        )
        service = ReciteScoreService(llm=fake_llm, store=ReciteScoreStore(tmp_path / "auto.json"))
        s = h.session
        s.recite_scorer = service
        await s.start()
        for c in script.cues:
            await s.sim_text(cue_norm(script, c.index))
        assert s.finished is True  # 自动到稿末结束

        done = None
        for _ in range(200):
            done = next((m for m in h.of("recite_score") if m.get("status") == "done"), None)
            if done:
                break
            await asyncio.sleep(0.03)
        assert done is not None and done["report"]["fallback"] is False
        s.close()

    run(scene())


def test_llm_failure_falls_back_to_rule_score(harness_factory, tmp_path):
    async def scene():
        script = _multi_script()
        fake_llm, _c, state = _fake_llm_with_score(88)
        state["fail_score"] = True
        h = harness_factory(
            config={"scene_mode": "recite", "recite_strategy": "coach", "threshold": 3.0},
            llm=fake_llm, script=script,
        )
        service = ReciteScoreService(llm=fake_llm, store=ReciteScoreStore(tmp_path / "fb.json"))
        s = h.session
        s.recite_scorer = service
        await s.start()
        await s.sim_text(script.cues[0].text)
        await s.stop()
        done = None
        for _ in range(200):
            done = next((m for m in h.of("recite_score") if m.get("status") == "done"), None)
            if done:
                break
            await asyncio.sleep(0.03)
        assert done is not None
        report = done["report"]
        assert report["fallback"] is True and report["provider"] == "rule-fallback"
        assert report["fallback_reason"] and report["score"] == int(round(report["objective"]["baseline_score"]))
        s.close()

    run(scene())


def test_long_recitation_transcript_not_truncated_at_30(harness_factory, tmp_path):
    """长稿讲超过 30 段后，self.heard 会截断，但评分快照保留全篇文本。"""
    async def scene():
        long_text = "\n".join(f"这是第{i + 1}句背诵材料，讲的是独特编号标记{i + 100}。" for i in range(35))
        script = build_script(long_text, title="长稿测试", scene="背诵")
        assert len(script.cues) >= 35
        h = harness_factory(config={"scene_mode": "recite", "threshold": 3.0}, script=script)
        s = h.session
        await s.start()
        for c in script.cues[:32]:
            await s.sim_text(c.text)
        assert len(s.heard) <= 30
        snap = s.build_recite_snapshot()
        assert "标记100" in snap["full_transcript"]
        assert "标记131" in snap["full_transcript"]
        s.close()

    run(scene())


def test_rest_score_endpoints(harness_factory, tmp_path):
    async def scene():
        import backend.app as app_module

        script = _multi_script()
        fake_llm, _c, _s = _fake_llm_with_score(86)
        h = harness_factory(config={"scene_mode": "recite", "threshold": 3.0}, llm=fake_llm, script=script)
        service = ReciteScoreService(llm=fake_llm, store=ReciteScoreStore(tmp_path / "rest.json"))
        s = h.session
        s.recite_scorer = service

        old_scorer = getattr(app_module.app.state, "recite_scorer", None)
        old_active = getattr(app_module.app.state, "active_sessions", None)
        app_module.app.state.recite_scorer = service
        app_module.app.state.active_sessions = {s.id: s}
        try:
            # 尚未开始：返回 none
            r0 = await app_module.recite_session_score_get(s.id)
            assert r0["status"] == "none"
            # 开始后说一句并 POST 补触发（即便某路径漏触发也能兜底）
            await s.start()
            await s.sim_text(script.cues[0].text)
            r_post = await app_module.recite_session_score_trigger(s.id)
            assert r_post["status"] in ("pending", "done")
            r_list = await app_module.recite_scores_list(script_id=script.id, limit=10)
            # 等后台写完
            for _ in range(200):
                if service.session_status(s.id)["status"] == "done":
                    break
                await asyncio.sleep(0.03)
            r_done = await app_module.recite_session_score_get(s.id)
            assert r_done["status"] == "done" and r_done["report"]["score"] > 0
            r_list2 = await app_module.recite_scores_list(script_id=script.id, limit=10)
            assert len(r_list2["reports"]) >= 1
            assert r_list is not None
            s.close()
        finally:
            app_module.app.state.recite_scorer = old_scorer
            if old_active is None:
                delattr(app_module.app.state, "active_sessions")
            else:
                app_module.app.state.active_sessions = old_active

    run(scene())


def test_same_ws_session_two_rounds_get_distinct_scores(harness_factory, tmp_path):
    """同一 WS 连接（session.id 不变）点“再来一遍”后，第二轮必须独立重新出分，不能拿上一轮缓存。"""
    async def scene():
        script = _multi_script()
        fake_llm, captured, _state = _fake_llm_with_score(85)
        h = harness_factory(config={"scene_mode": "recite", "recite_strategy": "coach", "threshold": 3.0},
                            llm=fake_llm, script=script)
        service = ReciteScoreService(llm=fake_llm, store=ReciteScoreStore(tmp_path / "two.json"))
        s = h.session
        s.recite_scorer = service

        await s.start()
        r1_round = s.started_at
        await s.sim_text(script.cues[0].text)
        await s.stop()
        done1 = None
        for _ in range(200):
            done1 = next((m for m in h.of("recite_score")
                          if m.get("status") == "done" and m.get("started_at") == r1_round), None)
            if done1:
                break
            await asyncio.sleep(0.03)
        assert done1 is not None

        await s.start()
        r2_round = s.started_at
        assert r2_round != r1_round and s.id == h.session.id
        for c in script.cues[:2]:
            await s.sim_text(c.text)
        await s.stop()
        done2 = None
        for _ in range(200):
            done2 = next((m for m in h.of("recite_score")
                          if m.get("status") == "done" and m.get("started_at") == r2_round), None)
            if done2:
                break
            await asyncio.sleep(0.03)
        assert done2 is not None
        assert done2["report_id"] != done1["report_id"]
        assert done2["report"]["score"] != done1["report"]["score"]
        assert captured["score_calls"] == 2

        st1 = service.session_status(s.id, started_at=r1_round)
        st2 = service.session_status(s.id, started_at=r2_round)
        assert st1["status"] == "done" and st1["report_id"] == done1["report_id"]
        assert st2["status"] == "done" and st2["report_id"] == done2["report_id"]
        s.close()

    run(scene())


def test_key_points_anti_shift_guard():
    """当 3B 模型把相邻句要点对调或合并时，解析器按原句锚定拒绝错配要点，绝不张冠李戴。"""
    from backend.recite_scoring import parse_key_points_json

    batch = [
        (0, "先天下之忧而忧，后天下之乐而乐"),
        (1, "居庙堂之高则忧其民，处江湖之远则忧其君"),
    ]
    shifted = json.dumps({"0": ["居庙堂之高忧其民", "处江湖之远忧其君"], "1": ["先天下之忧而忧，后天下之乐而乐"]}, ensure_ascii=False)
    parsed = parse_key_points_json(shifted, batch)
    # 属于句 1 的“居庙堂”绝不能作为句 0 的要点被接受；反之亦然
    for pt in parsed.get(0, []):
        assert "庙堂" not in pt and "江湖" not in pt
    for pt in parsed.get(1, []):
        assert "先天下" not in pt

    # 支持新的 points_by_cue 数组结构且正常要点不受影响
    good = json.dumps({"points_by_cue": [
        {"index": 0, "points": ["先忧后乐", "天下为公"]},
        {"index": 1, "points": ["居庙堂忧民", "处江湖忧君"]},
    ]}, ensure_ascii=False)
    parsed_good = parse_key_points_json(good, batch)
    assert parsed_good.get(0) and parsed_good.get(1)
    assert any("先忧后乐" in p for p in parsed_good[0])


def test_hallucination_filter_removes_said_quotes_and_bad_priority():
    from backend.recite_scoring import parse_llm_score_response

    obj = {
        "baseline_score": 52.0, "coverage": 0.45, "verbatim": 0.5, "fluency": 0.7, "independence": 0.8,
        "attempted_count": 2, "total_cues": 3, "total_whispers": 1, "manual_hints": 0,
        "eval_mode": "key_points", "completion_ratio": 0.67,
        "cue_rows": [
            {"cue_index": 0, "text": "爱国藏在历史长河里，先辈们挺身而出的担当", "spoken": "爱国藏在历史长河里先辈们挺身而出的担当",
             "attempted": True, "coverage": 1.0, "verbatim": 0.95, "max_dep_level": 0, "max_stage_label": "", "whisper_count": 0, "missed_points": []},
            {"cue_index": 1, "text": "以血肉之躯撑起民族的脊梁", "spoken": "有志之士站了出来",
             "attempted": True, "coverage": 0.35, "verbatim": 0.2, "max_dep_level": 1, "max_stage_label": "语义线索", "whisper_count": 1, "missed_points": ["血肉之躯", "民族脊梁"]},
            {"cue_index": 2, "text": "爱国也写在今天的奋斗里", "spoken": "",
             "attempted": False, "coverage": 0.0, "verbatim": 0.0, "max_dep_level": 0, "max_stage_label": "", "whisper_count": 0, "missed_points": ["奋斗"]},
        ],
    }
    raw = json.dumps({
        "score": 60, "summary": "前半部分不错，后半部分还需要再背熟一些",
        "problems": [
            {"cue_index": 0, "issue": "漏掉了“先辈们挺身而出的担当”这一句", "suggestion": "重背"},
            {"cue_index": 2, "issue": "漏掉了“血肉之躯”和“民族脊梁”", "suggestion": ""},
            {"cue_index": 1, "issue": "只说了有志之士站出来，没讲出血肉之躯的意象", "suggestion": "记住血肉之躯是核心比喻"},
        ],
        "priority_cues": [0, 2, 1],
    }, ensure_ascii=False)
    parsed = parse_llm_score_response(raw, obj)
    indices = [p["cue_index"] for p in parsed["problems"]]
    assert 0 not in indices  # 用户明明说了的句子被误判为漏 → 幻觉剔除
    assert 1 in indices and 2 in indices
    assert 0 not in parsed["priority_cues"]  # 优先重背里也绝不能出现幻觉句
    p2 = next(p for p in parsed["problems"] if p["cue_index"] == 2)
    assert p2["issue"] == "本句没有背出来（整句未完成）"  # 未尝试句不贴别句内容
    assert all(p["suggestion"] for p in parsed["problems"])  # 建议非空
