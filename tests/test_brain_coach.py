"""提词大脑「灵魂搭档」模式：搭档提词卡生成护栏、跨句归属度防错位、现场选择器与会话接入。"""
import asyncio
import json
import time

from backend.brain_coach import (
    BrainCard,
    compose_brain_card,
    facts_safe,
    infer_cue_role,
    lookahead_candidates,
    parse_brain_response,
    rule_brain_card,
    select_brain_hint,
    validate_brain_field,
)
from backend.llm import LLMService
from backend.script_model import build_script
from conftest import DummyLLM, make_harness, run


SOURCE = "是山河破碎之时，无数仁人志士义无反顾，以血肉之躯撑起民族的脊梁。"
VALID_CARD = {
    "role": "climax",
    "img": "风雨飘摇的年代里，有人用单薄肩膀挡在国人身前",
    "say": "顺着历史的苦难，落到普通人扛起国家",
    "alt": "在国家最破碎的时候，是无数有志之士豁出性命撑起了民族的脊梁",
    "res": "其实讲到这里，最让人动容的就是危难时刻谁肯站出来",
}


def _make_card(**kw) -> BrainCard:
    base = dict(
        cue_index=0, source=SOURCE, role="climax",
        core_idea="重点是：山河破碎、仁人志士",
        image_cue="想想国难当头时有人豁出命站出来",
        bridge="顺着刚才的风雨，讲到有人用命扛起国家",
        paraphrase="国家到了最危险的时候，是有志之士豁出性命撑起了脊梁",
        rescue="其实爱国最动人的地方，就看国家最难的时候谁来扛",
        llm_fields=frozenset({"image_cue", "bridge", "paraphrase", "rescue"}),
    )
    base.update(kw)
    return BrainCard(**base)


# ---------------------------------------------------------------------------
# 1. 护栏与清洗
# ---------------------------------------------------------------------------
def test_validate_strips_meta_prefix_and_ellipsis():
    out = validate_brain_field("bridge", "提示：“顺着风雨，继续往下……说担当。”", SOURCE, "zh")
    assert out is not None
    assert out.startswith("顺着")
    assert "提示" not in out and "你可以" not in out
    assert "…" not in out and "……" not in out


def test_validate_rejects_questions_meta_and_exact_copy():
    assert validate_brain_field("bridge", "", SOURCE, "zh") is None
    assert validate_brain_field("bridge", "太", SOURCE, "zh") is None
    assert validate_brain_field("bridge", "你接下来准备怎么践行誓言呢？", SOURCE, "zh") is None
    assert validate_brain_field("rescue", "让听众更直观感受这段历史", SOURCE, "zh") is None
    assert validate_brain_field("paraphrase", SOURCE, SOURCE, "zh") is None
    # 大段照搬原句后半截，不算换说法
    assert validate_brain_field("paraphrase", "无数仁人志士义无反顾以血肉之躯撑起民族的脊梁", SOURCE, "zh") is None


def test_validate_en_and_lengths():
    en_src = "When the nation was broken, countless people stood up and held up the backbone of the country."
    ok = validate_brain_field("paraphrase", "In hard times many ordinary people stood together to carry the country", en_src, "en")
    assert ok is not None
    assert validate_brain_field("paraphrase", "a short", en_src, "en") is None


def test_facts_guard_rejects_invented_numbers_and_allows_mentioned():
    src_num = "经过三十年的奋斗，研发转化率提升了百分之七十五。"
    assert facts_safe("历经30年奋斗，转化率涨到75%", src_num) is True
    assert facts_safe("历经50年奋斗才成功", src_num) is False
    assert facts_safe("研发投入占营收200亿元", "我们要加大研发投入。") is False
    # 带量词的时间在上下文或相邻句出现过也可通过（context）
    assert facts_safe("这支队伍坚持了整整十年", "先辈们咬牙坚持。", "这支队伍已经坚持了十年。") is True


def test_cue_role_inference():
    assert infer_cue_role("各位老师好，今天我演讲的题目是青春", 0, 5) == "opening"
    assert infer_cue_role("我至今记得那年冬天，在实验室里的经历", 1, 5) == "story"
    assert infer_cue_role("让我们携手共进，共同开创美好的明天", 4, 5) == "closing"
    assert infer_cue_role("国之脊梁，山河破碎，生死存亡之际", 2, 5) == "climax"


# ---------------------------------------------------------------------------
# 2. 解析器与跨句防错位
# ---------------------------------------------------------------------------
def test_parse_handles_wrapper_list_and_single_dict():
    cues = {0: SOURCE, 1: "爱国，藏在历史长河里，是风雨来时，先辈们挺身而出的担当。"}
    raw = "```json\n" + json.dumps({"cards": [{"i": "0", **VALID_CARD}]}, ensure_ascii=False) + "\n```"
    out = parse_brain_response(raw, cues, "zh")
    assert 0 in out and out[0]["bridge"] == VALID_CARD["say"]
    assert out[0]["role"] == "climax"

    single = json.dumps({"i": 1, "bridge": "顺着爱国的主题，回望先辈的选择", "role": "story"}, ensure_ascii=False)
    out2 = parse_brain_response(single, cues, "zh")
    assert out2[1]["bridge"] == "顺着爱国的主题，回望先辈的选择"
    assert out2[1]["role"] == "story"


def test_parse_redirects_cross_cue_mislabel_and_protects_direct():
    cues = {
        0: "爱国藏在历史长河里先辈们挺身而出",
        1: "回望近代百年从虎门销烟到五四运动一代代青年用行动回答时代",
        2: "今天科技自立自强是必须跨越的关口",
    }
    nearby = dict(cues)
    # 模型把第 1 句的内容错标到 i=0，同时 i=1 本身也给了自己的画面线索
    raw = json.dumps([
        {
            "i": 0,
            "img": "虎门销烟和五四运动中青年奔走呼号的历史画面",
            "say": "顺着爱国主题讲先辈担当",
        },
        {
            "i": 1,
            "img": "近代青年在街上高举旗帜振臂高呼",
        },
    ], ensure_ascii=False)
    out = parse_brain_response(raw, cues, "zh", nearby_cues=nearby)
    # i=0 的原生 bridge 保留，错标的 img 绝不能污染 i=0
    assert out[0]["bridge"] == "顺着爱国主题讲先辈担当"
    assert "image_cue" not in out[0]
    # i=1 自己的原生 img 优先保留
    assert out[1]["image_cue"] == "近代青年在街上高举旗帜振臂高呼"


def test_parse_redirects_into_empty_target_slot():
    cues = {
        0: "爱国藏在历史长河里先辈们挺身而出",
        1: "回望近代百年从虎门销烟到五四运动一代代青年用行动回答时代",
    }
    raw = json.dumps([{"i": 0, "bridge": "顺着近代百年讲到虎门销烟的历史"}], ensure_ascii=False)
    out = parse_brain_response(raw, cues, "zh", nearby_cues=cues)
    assert 0 not in out
    assert out[1]["bridge"] == "顺着近代百年讲到虎门销烟的历史"


# ---------------------------------------------------------------------------
# 3. 规则兜底卡与现场选择器
# ---------------------------------------------------------------------------
def test_rule_card_never_breaks_words_mid_token():
    c = rule_brain_card(0, "去守护这片我们深爱的土地", role="closing", lang="zh")
    assert c.bridge and "先点" not in c.bridge[:1]  # 单分句直接顺接
    c2 = rule_brain_card(0, SOURCE, role="climax", lang="zh")
    # 句尾按词取，不应切出“肉之躯”这种半截词
    assert "肉之躯" not in c2.bridge or "血肉之躯" in c2.bridge
    assert "守护" in rule_brain_card(0, "同学们让我们去守护这片我们深爱的土地。", role="closing", lang="zh").bridge


def test_select_routes_by_persona_attempt_and_options():
    card = _make_card()
    warm = select_brain_hint(card, persona="warm", attempt=0, partial="")
    assert warm.kind in ("image", "image_cue")
    coach = select_brain_hint(card, persona="coach", attempt=0)
    assert coach.kind == "bridge"
    elo = select_brain_hint(card, persona="eloquent", attempt=0)
    assert elo.kind == "inspire" and elo.label == "表达灵感"

    # 第二次提醒：口语接话；第三次以上：冷场救场
    a1 = select_brain_hint(card, attempt=1)
    assert a1.kind == "paraphrase" and a1.label == "口语接话"
    a3 = select_brain_hint(card, attempt=3)
    assert a3.kind == "rescue" and a3.label == "冷场救场"
    # 手动触发优先用救场过渡句
    man = select_brain_hint(card, manual=True, attempt=0)
    assert man.kind == "rescue"

    # 关掉换说法开关后绝不返回 paraphrase
    no_para = select_brain_hint(card, attempt=1, paraphrase_ok=False)
    assert no_para.kind != "paraphrase"
    # 关掉换说法与救场后，多次卡壳退回原稿片段并标记 fallback
    both_off = select_brain_hint(card, attempt=4, paraphrase_ok=False, rescue_ok=False)
    assert both_off.fallback is True and both_off.text


def test_select_rule_only_card_labels_honestly():
    rule = rule_brain_card(0, SOURCE, role="climax", lang="zh")
    assert not rule.enriched
    a1 = select_brain_hint(rule, attempt=1)
    assert a1.label == "要点串联"
    elo = select_brain_hint(rule, persona="eloquent", attempt=0)
    assert elo.kind == "bridge"  # 规则关键词词串不冒充“表达灵感”


def test_select_landing_catchup_and_lookahead():
    # 用多句完整稿本测试“讲了半截”与“跳句”
    texts = [
        "各位老师好，今天想和大家聊聊青春与选择。",
        "爱国，藏在历史长河里，是风雨来时，先辈们挺身而出的担当。",
        "回望过去的路，无数人为了理想默默付出青春。",
        "一代代人在自己的岗位上咬牙坚持从未退缩。",
        "时代在变迁，但那份责任与热忱始终没有改变。",
        "在实验室里熬过的一千多个日夜让我明白坚持的意义。",
    ]
    script = build_script("".join(texts), scene="speech")
    cards = {c.index: rule_brain_card(c.index, c.text, role=infer_cue_role(c.text, c.index, len(script.cues)), lang="zh") for c in script.cues}

    # 讲了句 1 一半：应只接后半句
    c1 = script.cues[1]
    half_pos = c1.char_start + int(c1.char_count * 0.55)
    partial = "爱国，藏在历史长河里，是风雨"
    land = select_brain_hint(cards[1], script=script, pos=half_pos, partial=partial, heard_tail=partial, attempt=0)
    assert land.kind == "landing"
    assert land.text.startswith("接着往下：") and len(land.text) >= 9

    # 人已经讲到后面句 5：应顺接当前位置（catch_up），不拉回头
    jump_partial = "在实验室里熬过的一千多个日夜让我明白"
    cu = select_brain_hint(cards[1], script=script, brain_card_fn=lambda ci: cards.get(ci) or rule_brain_card(ci, script.cues[ci].text), pos=c1.char_end, partial=jump_partial, heard_tail=jump_partial, attempt=0)
    assert cu.kind == "catch_up" and cu.target_cue == script.cues[5].index

    # 前瞻候选至少包含首选与备选，且互不重复
    cands = lookahead_candidates(cards[1], persona="coach")
    assert cands and len(cands) == len(set(cands))


def test_compose_brain_card_keeps_valid_fields_only():
    rc = rule_brain_card(3, SOURCE, role="climax", lang="zh")
    merged = compose_brain_card(rc, {"bridge": VALID_CARD["say"], "paraphrase": "太"})
    assert merged.bridge == VALID_CARD["say"]
    assert merged.paraphrase == rc.paraphrase  # 非法字段保留规则基线
    assert "bridge" in merged.llm_fields and "paraphrase" not in merged.llm_fields


# ---------------------------------------------------------------------------
# 4. LLMService 备课缓存与离线规则兜底
# ---------------------------------------------------------------------------
def test_llm_service_brain_prepare_cache_and_offline_fallback():
    async def scene():
        script = build_script("".join([
            "爱国，藏在历史长河里，是风雨来时，先辈们挺身而出的担当。",
            "是山河破碎之时，无数仁人志士义无反顾，以血肉之躯撑起民族的脊梁。",
            "回望近代百年，一代代青年用行动回答时代的叩问。",
            "让我们把青春热血化作守护这片土地的力量。",
        ]), scene="speech")
        svc = LLMService()
        svc.ollama_ok = True
        svc.ollama_model = "qwen2.5:3b"
        calls = []

        async def fake_complete(system_prompt, user_prompt, **kwargs):
            calls.append(user_prompt)
            import re
            cards = []
            for m in re.finditer(r"^(\d+): (.+)$", user_prompt, flags=re.M):
                idx = int(m.group(1))
                src = script.cues[idx].text
                cards.append({
                    "i": idx, "role": "story",
                    "img": f"眼前浮现与这句内容相关的第{idx}个画面意象",
                    "say": "顺着上一句的情绪，往下点出这句的核心意思",
                    "alt": "换种说法把这层意思讲得更自然更口语化一些",
                    "res": "其实讲到这儿，有一句话一直在我心里盘旋",
                })
            return json.dumps({"cards": cards}, ensure_ascii=False), "qwen2.5:3b", "ollama"

        svc.complete = fake_complete  # type: ignore[method-assign]
        await svc.prepare_brain_cards(script)
        st = svc.brain_status(script)
        assert st["total"] == 4 and st["finished"] is True
        assert svc.brain_model_for(script) == "qwen2.5:3b"
        first_calls = len(calls)
        # 缓存命中不重复请求
        await svc.prepare_brain_cards(script)
        assert len(calls) == first_calls

        # 离线时规则基线立即可用
        svc.ollama_ok = False
        svc.api_ok = False
        svc2 = LLMService()
        svc2.ollama_ok = False
        svc2.api_ok = False
        rc = svc2.brain_card(script, 0)
        assert rc.bridge and rc.paraphrase and rc.image_cue
        out = await svc2.prepare_brain_cards(script)
        assert isinstance(out, dict) and all(not c.enriched for c in out.values())
        assert svc2.brain_status(script)["ready"] == 0

    run(scene())


# ---------------------------------------------------------------------------
# 5. 会话接入（brain 模式端到端，不走卡顿同步 LLM）
# ---------------------------------------------------------------------------
class FakeBrainLLM(DummyLLM):
    def __init__(self):
        super().__init__(delay=0.0)
        self.prepared = 0
        self.complete_calls = 0
        self._cards = {}

    async def prepare_brain_cards(self, script, progress_cb=None):
        self.prepared += 1
        for c in script.cues:
            rc = rule_brain_card(c.index, c.text, role=infer_cue_role(c.text, c.index, len(script.cues), script.language), lang=script.language)
            self._cards[c.index] = BrainCard(
                c.index, rc.source, rc.role, rc.core_idea, rc.image_cue,
                VALID_CARD["say"], VALID_CARD["alt"], VALID_CARD["res"],
                llm_fields=frozenset({"bridge", "paraphrase", "rescue"}),
            )
        if progress_cb:
            progress_cb(len(script.cues), len(script.cues))
        return {}

    def brain_card(self, script, cue_index):
        if cue_index in self._cards:
            return self._cards[cue_index]
        c = script.cue_by_index(cue_index)
        return rule_brain_card(cue_index, c.text if c else "", role="plain", lang=script.language)

    def brain_status(self, script):
        return {"ready": len(self._cards), "total": len(script.cues), "finished": True,
                "running": False, "model": "qwen2.5:3b"}

    def brain_model_for(self, script):
        return "qwen2.5:3b"


def test_session_brain_mode_uses_partner_card_and_metadata():
    async def scene():
        script = build_script(
            "爱国，藏在历史长河里，是风雨来时，先辈们挺身而出的担当。"
            "是山河破碎之时，无数仁人志士义无反顾，以血肉之躯撑起民族的脊梁。",
            scene="speech",
        )
        fake = FakeBrainLLM()
        h = make_harness(
            config={"threshold": 1.2, "llm_mode": "brain", "repeat_limit": 2, "tts_enabled": False,
                    "brain_persona": "coach"},
            llm=fake, script=script,
        )
        try:
            s = h.session
            await s.start()
            await asyncio.sleep(0.05)
            assert fake.prepared >= 1
            st = s._brain_status_snapshot()
            assert st["ready"] >= 2
            pos = script.cues[0].char_end - 1
            before = len(h.of("whisper"))
            # 现场卡顿生成搭档提示：即便 brain_card 已备课，也不应同步调用 LLM complete
            await s._generate_whisper(s.whisper_generation, pos, s.last_progress_at, 1.2, 0, time.monotonic(), 0)
            ws = h.of("whisper")[before:]
            assert ws
            w = ws[-1]
            assert w["provider"] == "brain"
            assert w["text"] == VALID_CARD["say"]
            assert w["brain_llm"] is True
            assert w["brain_kind"] in ("bridge", "image_cue", "paraphrase", "catch_up", "next_bridge", "landing")
            assert w["source_label"].startswith("提词大脑")
            assert w["brain_note"]
            assert fake.complete_calls == 0
        finally:
            h.session.close()

    run(scene())


def test_session_brain_mode_with_plain_dummy_llm_fallback():
    async def scene():
        script = build_script(
            "爱国，藏在历史长河里，是风雨来时，先辈们挺身而出的担当。"
            "是山河破碎之时，无数仁人志士义无反顾，以血肉之躯撑起民族的脊梁。",
            scene="speech",
        )
        # DummyLLM 没有 brain_card/prepare_brain_cards：session 应安全退回规则卡而不报错
        h = make_harness(
            config={"threshold": 1.2, "llm_mode": "brain", "repeat_limit": 2, "tts_enabled": False},
            llm=DummyLLM(delay=0.0), script=script,
        )
        try:
            s = h.session
            await s.start()
            await asyncio.sleep(0.05)
            pos = script.cues[0].char_end - 1
            before = len(h.of("whisper"))
            await s._generate_whisper(s.whisper_generation, pos, s.last_progress_at, 1.2, 0, time.monotonic(), 0)
            ws = h.of("whisper")[before:]
            assert ws and ws[-1]["provider"] == "brain" and ws[-1]["text"]
        finally:
            h.session.close()

    run(scene())


def test_session_brain_config_validation():
    async def scene():
        h = make_harness(config={"llm_mode": "brain", "brain_persona": "weird",
                                 "brain_paraphrase_ok": "false", "brain_rescue_ok": False})
        try:
            cfg = h.session.config
            assert cfg["llm_mode"] == "brain"
            assert cfg["brain_persona"] == "warm"  # 非法人设回退默认
            assert cfg["brain_paraphrase_ok"] is False
            assert cfg["brain_rescue_ok"] is False
        finally:
            h.session.close()

    run(scene())


def test_brain_takes_over_recite_and_self_test_without_3char_script_prefix():
    """显式选「灵魂搭档」后，背诵模式与脱稿自测开关都不得静默退回原句直提。"""
    async def scene():
        text = "庆历四年春，滕子京谪守巴陵郡。越明年，政通人和，百废具兴。"
        script = build_script(text, scene="recite")
        fake = FakeBrainLLM()
        h = make_harness(
            config={"scene_mode": "recite", "llm_mode": "brain", "repeat_limit": 1,
                    "hint_mode": "fixed", "hint_chars": 3, "brain_persona": "warm",
                    "tts_enabled": False, "threshold": 1.2},
            llm=fake, script=script,
        )
        try:
            s = h.session
            assert s._brain_enabled() is True
            await s.start()
            await asyncio.sleep(0.05)
            pos = script.cues[0].char_start
            for manual_flag in (True, False):
                s.whispered_in_excursion = False
                before = len(h.of("whisper"))
                await s._generate_whisper(s.whisper_generation, pos, s.last_progress_at, 1.2, 0, time.monotonic(), 0, manual=manual_flag)
                ws = h.of("whisper")[before:]
                assert ws, "背诵模式选灵魂搭档后应产生搭档耳语"
                w = ws[-1]
                assert w["provider"] == "brain", f"不应退回 script 原句提示：{w}"
                assert w["source_label"].startswith("提词大脑")
                assert not w["text"].startswith("庆历四") and w["text"] != "庆历四"
                assert int(w.get("recite_dep_level") or 0) >= 2
        finally:
            h.session.close()

        # 演讲模式同时打开脱稿自测：灵魂搭档也不被自测阶梯覆盖成 self-test 原句片段
        h2 = make_harness(
            config={"scene_mode": "speech", "self_test": True, "self_test_ladder": True,
                    "llm_mode": "brain", "tts_enabled": False, "threshold": 1.2},
            llm=FakeBrainLLM(), script=build_script(text, scene="speech"),
        )
        try:
            s2 = h2.session
            await s2.start()
            await asyncio.sleep(0.05)
            before = len(h2.of("whisper"))
            await s2._generate_whisper(s2.whisper_generation, 0, s2.last_progress_at, 1.2, 0, time.monotonic(), 0)
            ws2 = h2.of("whisper")[before:]
            assert ws2 and ws2[-1]["provider"] == "brain"
        finally:
            h2.session.close()

    run(scene())


def test_brain_prepare_partial_failure_resumes_missing_batches():
    """部分批次超时失败时不封存为 finished，重试只补未备全的批次。"""
    async def scene():
        import re
        script = build_script("".join([
            "庆历四年春，滕子京谪守巴陵郡，越明年政通人和。",
            "予观夫巴陵胜状，在洞庭一湖，衔远山吞长江。",
            "朝晖夕阴，气象万千，此则岳阳楼之大观也。",
            "不以物喜，不以己悲，居庙堂之高则忧其民。",
        ]), scene="speech")
        svc = LLMService()
        svc.ollama_ok = True
        svc.ollama_model = "qwen2.5:3b"
        allow_last = {"v": False}
        seen_indices = []

        async def fake_complete(system_prompt, user_prompt, **kwargs):
            idxs = [int(m.group(1)) for m in re.finditer(r"^(\d+): (.+)$", user_prompt, flags=re.M)]
            seen_indices.extend(idxs)
            if 3 in idxs and not allow_last["v"]:
                raise TimeoutError("simulated ollama timeout on tail batch")
            cards = []
            for idx in idxs:
                cards.append({
                    "i": idx, "role": "story",
                    "img": f"眼前浮现与这句内容相关的第{idx}个画面意象",
                    "say": "顺着上一句的情绪，往下点出这句的核心意思",
                    "alt": "换种说法把这层意思讲得更自然更口语化一些",
                    "res": "其实讲到这儿，有一句话一直在我心里盘旋",
                })
            return json.dumps({"cards": cards}, ensure_ascii=False), "qwen2.5:3b", "ollama"

        svc.complete = fake_complete  # type: ignore[method-assign]
        key = svc._brain_key(script)
        out1 = await svc.prepare_brain_cards(script)
        assert sum(1 for c in out1.values() if c.enriched) == 3
        assert key not in svc._brain_finished

        seen_indices.clear()
        allow_last["v"] = True
        out2 = await svc.prepare_brain_cards(script)
        assert sum(1 for c in out2.values() if c.enriched) == 4
        assert key in svc._brain_finished
        assert seen_indices == [3], f"断点续备应只请求未备全的尾批，实际请求索引：{seen_indices}"

    run(scene())
