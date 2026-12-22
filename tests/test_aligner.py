"""对齐器：精确、错字、改口、跳稿、重来、噪声与手动控制。"""
from backend.aligner import ScriptAligner
from backend.script_model import build_script
from conftest import sample_script


PARAPHRASE_SCRIPT = build_script(
    "各位老师好，我是今天的汇报人。今天我汇报的题目是智能耳返系统。\n\n"
    "第一个问题是动作没人管，代偿多、损伤风险高；第二个是没有客观记录，学生看不出进步、教师掌握不了课外锻炼；"
    "第三个是工具接不住，教练贵、覆盖有限。\n\n"
    "条件也已经具备：单目姿态估计成熟，普通摄像头可用；本地大模型可以私有化。\n\n"
    "下面介绍系统设计：系统分为采集、对齐、提示三个模块。\n\n"
    "最后介绍实验结果：准确率提升明显，延迟低于一秒。"
)


def new_aligner():
    return ScriptAligner(sample_script())


def test_exact_incremental_reaches_cue_boundaries():
    a = new_aligner()
    r = a.update("各位老师好")
    assert r.pos == 5 and r.cue_index == 0
    r = a.update("各位老师好我是今天的答辩人")
    assert r.pos == 13 and r.cue_index == 1
    r = a.update("各位老师好我是今天的答辩人今天我答辩的题目是基于深度学习的智能耳返提词系统")
    assert r.pos == 37 and r.cue_index == 2
    assert r.jump == "forward"
    assert r.confidence >= 0.9


def test_homophone_errors_still_align():
    a = new_aligner()
    a.update("各位老师好我是今天的答辩人")
    r = a.update("各位老师好我是今天的答辩人今天我答辩的题目是基于深度学习的智能而返题词系统")
    assert r.pos == 37
    assert r.cue_index == 2
    assert r.confidence >= 0.8


def test_paraphrase_keeps_progress():
    a = new_aligner()
    a.update("各位老师好我是今天的答辩人")
    r = a.update("各位老师好我是今天的答辩人今天我汇报的内容是深度学习驱动的智能耳返提词系统")
    assert r.pos == 37
    assert r.cue_index == 2


def test_skip_forward_to_cue4():
    a = new_aligner()
    a.update("各位老师好我是今天的答辩人")
    r = a.update("现有的屏幕提词器需要一直盯着屏幕眼神会飘")
    assert r.jump == "skip"
    assert r.cue_index == 3
    assert 95 <= r.pos <= 104
    r = a.update("现有的屏幕提词器需要一直盯着屏幕眼神会飘而通用语音助手又不知道你已经讲到了第几行")
    assert r.pos >= 117
    assert r.cue_index >= 4


def test_restart_when_speaker_backtracks_in_sentence():
    a = new_aligner()
    script = sample_script()
    a.seek_cue(3)
    a.update("现有的屏幕提词器需要一直盯着屏幕眼神会飘")
    mid = a.pos
    assert script.cue_index_at(mid) == 3 and mid < script.cues[3].char_end
    # 自动对齐只前进不回跳（partial 改写/旧句残留都不能把已读进度拉回去）
    r = a.update("现有的屏幕提词器需要一直盯着")
    assert r.delta == 0 and a.pos == mid
    # 用户明确要重来时，通过手动/语音重来控制回到当前句首
    r = a.restart_cue()
    assert r.cue_index == 3
    assert r.pos < mid


def test_noise_and_fillers_do_not_move_position():
    a = new_aligner()
    a.update("各位老师好我是今天的答辩人")
    for text in ["嗯嗯那个就是", "今天天气真不错", "我们开始吧"]:
        r = a.update(text)
        assert r.pos == 13
        assert r.jump is None


def test_paraphrase_inside_cue2():
    a = new_aligner()
    a.seek_cue(2)
    r = a.update("我先给大家还原一个画面汇报到一半突然大脑一片空白")
    assert r.cue_index >= 2
    assert r.pos >= 60


def test_seek_skip_restart_and_finish():
    a = new_aligner()
    r = a.seek_cue(2)
    assert a.pos == 37 and r.cue_index == 2
    r = a.skip_cue()
    assert a.pos == 77 and r.cue_index == 3
    r = a.restart_cue()
    assert a.pos == 77 and r.cue_index == 3
    a.seek_cue(len(a.script.cues) - 1)
    r = a.skip_cue()
    assert r.finished is True
    assert a.pos == 200


def test_full_script_coverage_and_finish_flag():
    a = new_aligner()
    script = sample_script()
    r = a.update(script.norm)
    assert r.pos == script.total_chars
    assert r.finished is True
    assert r.cue_index == len(script.cues) - 1


def test_reset_returns_to_start():
    a = new_aligner()
    a.update("各位老师好我是今天的答辩人今天我答辩的题目是基于深度学习的智能耳返提词系统")
    assert a.pos == 37
    a.reset()
    assert a.pos == 0
    r = a.update("各位老师好")
    assert r.pos == 5

def test_paraphrased_points_keep_tracking_without_stalling():
    """演讲者不完全按稿念：换词、漏字、加解释，光标也要跟着走到下一部分。"""
    a = ScriptAligner(PARAPHRASE_SCRIPT)
    a.update("各位老师好我是今天的汇报人")
    r1 = a.update("第一个痛点是动作没人管代偿多容易受伤")
    assert r1.pos > 20
    r2 = a.update("第二个痛点是缺少客观记录学生看不到自己的进步老师也掌握不了课外锻炼情况")
    assert r2.pos > r1.pos + 15
    assert r2.cue_index >= r1.cue_index
    assert r2.jump in ("forward", "skip")
    # 说到最后一个部分（高度概括、与原文只有少量词重合）也应跳到正确位置
    r3 = a.update("最后实验效果不错准确率明显提升而且延迟不到一秒钟")
    assert r3.cue_index >= len(PARAPHRASE_SCRIPT.cues) - 3


def test_far_jump_beyond_local_window_uses_full_script_anchors():
    fillers = "".join(f"这是第{i}段过渡说明，用来把演讲稿拉长到超过局部搜索窗口。" for i in range(1, 26))
    target = "系统主体已经跑通，训练页逐帧判定加双阈值滞回，教务建班记录达标即计作业。"
    tail = "以上是我的汇报，请老师批评指正，谢谢。"
    script = build_script("各位老师好，我是汇报人小明。\n\n" + fillers + "\n\n" + target + "\n\n" + tail)
    a = ScriptAligner(script)
    a.update("各位老师好我是汇报人小明")
    start_pos = a.pos
    assert script.total_chars - start_pos > 400
    r = a.update("系统主体其实已经跑通了训练页可以逐帧判定再配合双阈值滞回")
    assert r.jump == "skip"
    assert r.pos > start_pos + 400
    assert "双阈值滞回" in script.cues[r.cue_index].text or "系统主体" in script.cues[r.cue_index].text


def test_trailing_filler_does_not_spill_into_next_cue():
    a = new_aligner()
    r = a.update("各位老师好了")
    assert r.pos == 5
    assert r.cue_index == 0


def test_off_topic_noise_after_matching_does_not_move():
    a = ScriptAligner(PARAPHRASE_SCRIPT)
    base = a.update("各位老师好我是今天的汇报人")
    pos = a.pos
    for text in ["今天天气真不错", "我们开始吧", "我觉得这个东西还可以", "下面我们随便聊两句吧", "这个效果还是挺不错的"]:
        r = a.update(text)
        assert r.pos == pos
        assert r.jump is None

def test_similar_short_phrase_in_later_section_does_not_far_jump():
    """前文读到与后文相似的短句时，不能把中间整段误判为已读而远跳。"""
    filler = "".join(f"这是第{i}段独一无二的过渡说明，用不同措辞把前后两段隔开。" for i in range(1, 16))
    early = "从百年前的救亡图存，到如今国泰民安，我们脚下这片土地，承载着先辈的理想与牺牲。"
    late = "热爱这片土地，尊重我们的民族文化，认同我们的民族精神，努力成为有担当的人。"
    script = build_script(early + "\n\n" + filler + "\n\n" + late)
    a = ScriptAligner(script)
    a.seek_cue(0)
    r = a.update("我们热爱这片土地")
    assert r.cue_index == 0
    assert r.jump is None
    # 真正完整说出后文的独特长句时，仍应能跳到后文
    r2 = a.update("热爱这片土地尊重我们的民族文化认同我们的民族精神")
    assert r2.cue_index >= len(script.cues) - 3


def test_repeated_sentence_does_not_jump_to_later_duplicate():
    """稿子后文有同句时，重复刚说过的句子不能直接跳到后文副本，必须循序推进。"""
    filler = "这里是没有重复内容的过渡说明用来隔开前后两段避免锚点重合。" * 8
    script = build_script(
        "大家好今天我来汇报这个课题。\n\n"
        "接下来我们来看一下实验结果和结论分析。\n\n"
        + filler + "\n\n"
        "接下来我们来看一下实验结果和结论分析。\n\n"
        "最后是总结与展望。"
    )
    a = ScriptAligner(script)
    a.update("大家好今天我来汇报这个课题")
    a.update("大家好今天我来汇报这个课题接下来我们来看一下实验结果和结论分析")
    pos_before = a.pos
    assert 13 <= pos_before <= 31
    # 复述同一句（即使稿子后文存在一模一样的句子）不能远跳
    r = a.update(
        "大家好今天我来汇报这个课题接下来我们来看一下实验结果和结论分析"
        "接下来我们来看一下实验结果和结论分析"
    )
    assert r.pos == pos_before
    assert r.jump is None
    # 继续说出后文独有的新内容时，仍可正常跳到正确位置
    r2 = a.update(
        "大家好今天我来汇报这个课题接下来我们来看一下实验结果和结论分析"
        "接下来我们来看一下实验结果和结论分析最后是总结与展望"
    )
    assert r2.pos > pos_before
    assert r2.cue_index >= len(script.cues) - 2


def test_chinese_progress_never_backtracks_on_noise_and_old_phrase():
    a = new_aligner()
    script = sample_script()
    committed = ""
    for c in script.cues[:5]:
        words = [c.text[i:i + 2] for i in range(0, len(c.text), 2)]
        for k in range(1, len(words) + 1):
            a.update(committed + "".join(words[:k]))
        committed += c.text
    peak = a.pos
    assert peak > 60
    old = script.cues[3].text
    for probe in [
        committed + "我们继续往下讲",
        committed + "这里有些识别错误的内容",
        old,
        committed[:max(0, len(committed) - 20)],
        old + "嗯嗯那个就是",
    ]:
        r = a.update(probe)
        assert r.pos >= peak, f"中文进度回跳：{peak} -> {r.pos}"
        assert r.delta >= 0


def test_recite_strict_and_duplicate_phrase_never_skip_paragraphs():
    """稿子前后出现相同短语时，背诵模式绝不跨段跳到后文，同时保持逐句顺读流畅。"""
    text = (
        "从某种意义上说，人不是活在物质世界里，而是活在精神世界里，活在理想与信念之中。\n\n"
        "对于人的生命而言，要存活只要一碗饭一杯水就可以了；但是要想活得精彩就要有精神。\n\n"
        "理想信念使贫困的人变成富翁，使黑暗中的人看见光明，使绝境中的人看到希望。\n\n"
        "即使在最困难的时候，也不要熄灭心中信念的火把。\n\n"
        "同学们，不管你现在的成绩怎么样，只要活在理想与信念之中，坚定信念超越自我，你就有了成功的希望！"
    )
    script = build_script(text, title="重复词背诵测试", scene="背诵")
    assert len(script.cues) == 5

    # 1) 背诵模式（recite_strict=True）：读完第 1 句（含「活在理想与信念之中」）顺移到第 2 句开头，绝不跳到第 5 句
    a_recite = ScriptAligner(script)
    a_recite.set_recite_strict(True)
    r1 = a_recite.update("从某种意义上说人不是活在物质世界里而是活在理想与信念之中")
    assert r1.cue_index == 1 and r1.pos == script.cues[0].char_end
    # 即使复述或漏词后说了后文也有的「活在理想与信念之中坚定信念超越自我」，背诵模式也不会跨段跳到第 5 句
    r2 = a_recite.update("活在理想与信念之中坚定信念超越自我你就有了成功的希望")
    assert r2.cue_index <= 1, f"背诵模式不应跨段跳到第 {r2.cue_index + 1} 句"
    # 正常顺读第 2 句可以流畅推进到第 3 句开头
    r3 = a_recite.update("对于人的生命而言要存活只要一碗饭一杯水就可以了但是要想活得精彩就要有精神")
    assert r3.cue_index == 2 and r3.pos == script.cues[1].char_end

    # 2) 普通演讲模式：当前句本身就含「活在理想与信念之中」，读到这一短语时也不会误跳到第 5 句
    a_speech = ScriptAligner(script)
    r_sp = a_speech.update("活在理想与信念之中")
    assert r_sp.cue_index <= 1
