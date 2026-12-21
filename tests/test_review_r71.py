# -*- coding: utf-8 -*-
"""Round 7.1 任务A/C：连续修改意见拆解、复合问题归并、AI 与来源意见状态一致、撤销入口数据。"""
from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from backend import app as app_module
from backend.app import app
from backend.defense import DefenseSessionManager
from backend.offline import OfflineError, OfflineManager
from backend.review import make_review_items, validate_review_items
from backend.storage import ScriptStore
from conftest import DummyEngine, DummyLLM, DummyTTS


def _segs(specs, *, wav_ms_per_seg=2000):
    """specs: list of (role, text) or (role, text, flags/split parent dict)。"""
    out = []
    for i, sp in enumerate(specs):
        role, text = sp[0], sp[1]
        extra = sp[2] if len(sp) > 2 else {}
        st = i * wav_ms_per_seg
        en = st + wav_ms_per_seg - 200
        seg = {
            "segment_id": f"seg_{i}", "seg_index": i, "text": text, "raw_text": text,
            "speaker_cluster": "spk_t" if role == "teacher" else "spk_s",
            "role": role, "role_source": "manual",
            "speaker_label": "老师" if role == "teacher" else "学生",
            "start_ms": st, "end_ms": en, "wav_start_ms": st, "wav_end_ms": en,
            "quality_flags": extra.get("flags", []),
        }
        if extra.get("split_parent") is not None:
            seg["split_parent_vad_index"] = extra["split_parent"]
        out.append(seg)
    return out


def _review(specs):
    segs = _segs(specs)
    res = make_review_items(segs)
    val = validate_review_items(res["items"], segs, 200000, 200000)
    return segs, res, val


# ---------------------------------------------------------------- 规则测试集
RULE_SCENARIOS = [
    {"id": "numbered_multi_in_one_sentence",
     "specs": [("teacher", "第一，补充消融实验，第二，增加跨信噪比对比，第三，把摘要里的实时性能表述删掉。")],
     "expected": ["补充消融实验", "增加跨信噪比对比", "把摘要里的实时性能表述删掉"]},
    {"id": "unnumbered_continuous_sentences",
     "specs": [("teacher", "补充不同噪声类型的对比。增加失败案例章节。删掉无关的截图。给出必要的置信区间。")],
     "expected": ["补充不同噪声类型的对比", "增加失败案例章节", "删掉无关的截图", "给出必要的置信区间"]},
    {"id": "preview_and_polite_closing_filtered",
     "specs": [("teacher", "我的修改意见，我明确提三点。今天就到这里，修改后再发我。")],
     "expected": []},
    {"id": "ordinary_evaluation_filtered",
     "specs": [("teacher", "整体讲得比较清楚，结果还不错。"), ("teacher", "这个思路还可以，但还谈不上明显提升。")],
     "expected": []},
    {"id": "student_restatement_not_extracted_as_teacher",
     "specs": [("student", "我会补充消融实验并增加对比。"),
               ("teacher", "你刚才复述的会补充消融实验，不算修改意见。"),
               ("teacher", "好，那按计划继续。")],
     "expected": []},
    {"id": "negative_requirements_preserve_polarity",
     "specs": [("teacher", "摘要里不要把离线结果表述成实时性能。"),
               ("teacher", "不要删除失败案例章节。"),
               ("teacher", "不能把没有依据的结论当成已确认事实。")],
     "expected": ["不要把离线结果表述成实时性能", "不要删除失败案例章节", "不能把没有依据的结论当成已确认事实"],
     "negatives": 3},
    {"id": "cross_segment_continuation",
     "specs": [("teacher", "补充一百二十条样本的划分方式。"), ("teacher", "并给出必要的置信区间。")],
     "expected": ["补充一百二十条样本的划分方式"], "cross_segments": 2},
    {"id": "ambiguous_requirement_kept_pending",
     "specs": [("teacher", "摘要部分可以考虑再调整一下表述。"),
               ("teacher", "这部分是否需要再补充置信区间？")],
     "expected": ["摘要部分可以考虑再调整一下表述", "是否需要再补充置信区间"],
     "pending": 2},
    {"id": "mixed_evaluation_and_number_unit_directive",
     "specs": [("teacher", "这个结果还不错。另外，把准确率写成百分之九十八不太合适，应该保留至少三次重复实验的数字。")],
     # Round 7.2 口径统一：原子要求 = 可独立确认/拒绝的一条意见项。
     # 本句只含一条指令项，两个片段是其必要内容（must_include），不能拆成两条 TP 期望值。
     "expected_atomic": [["把准确率写成百分之九十八", "至少三次重复实验"]]},
    {"id": "ordinal_alternative_markers",
     "specs": [("teacher", "首先，补充基线模型对比。其次，增加统计显著性说明。最后，删除未使用的图表。还有一个点，摘要不要夸大结论。")],
     "expected": ["补充基线模型对比", "增加统计显著性说明", "删除未使用的图表", "不要夸大结论"]},
    {"id": "teacher_question_and_imperative_request",
     "specs": [("teacher", "你的创新点是什么？"), ("teacher", "请补充说明为什么选择这个阈值。")],
     "expected": ["请补充说明为什么选择这个阈值"]},
    {"id": "real_baseline_s014_four_requirements",
     "specs": [("teacher", "的修改意见，我明确提三点。第一，补充一百二十条样本的划分方式，并给出必要的置信区间。"
                           "第二，把明显提升改成具体数值对比。第三，增加失败案例章节，尤其要列出无停顿换人被错误合并的片段。"
                           "另外摘要里不要把离线结果表述成实时性能嗯。")],
     "expected": ["补充一百二十条样本的划分方式", "把明显提升改成具体数值对比", "增加失败案例章节",
                  "摘要里不要把离线结果表述成实时性能"]},
]


def atomic_expectations(sc):
    """统一原子要求口径（Round 7.2）。

    一个原子要求 = 一条可独立确认/拒绝的老师意见项。
    - 普通场景：sc["expected"] 每项是一个单片段原子要求；
    - 含多片段但同属一条意见项：sc["expected_atomic"] 的每一项是片段列表，
      所有片段命中同一条系统意见才计 1 个 TP。
    """
    if sc.get("expected_atomic"):
        return [list(x) for x in sc["expected_atomic"]]
    return [[x] for x in sc["expected"]]


def run_rule_scenarios():
    tp = fp = fn = 0
    per_case = []
    failures = []
    for sc in RULE_SCENARIOS:
        segs, res, val = _review(sc["specs"])
        ops = res["items"]
        extracted = [x["quote_text"] for x in ops if x["item_type"] == "teacher_opinion"]
        expectations = atomic_expectations(sc)
        used = set()
        c_tp = 0
        for frags in expectations:
            found = False
            for i, q in enumerate(extracted):
                if i not in used and all(frag in q for frag in frags):
                    used.add(i)
                    c_tp += 1
                    found = True
                    break
            if not found:
                failures.append({"case": sc["id"], "type": "miss", "expected_all_of": frags})
        c_fp = len([i for i in range(len(extracted)) if i not in used])
        for i in range(len(extracted)):
            if i not in used:
                failures.append({"case": sc["id"], "type": "false_positive", "extracted": extracted[i]})
        c_fn = len(expectations) - c_tp
        if sc.get("cross_segments"):
            op = next((x for x in ops if x["item_type"] == "teacher_opinion"), None)
            assert op is not None and len(op["evidence_segment_ids"]) == sc["cross_segments"]
            assert len(op["source_audio_ranges"]) == sc["cross_segments"]
            assert op["metadata"].get("is_cross_segment_continuation") is True
        if sc.get("pending") is not None:
            assert all(x["review_status"] == "pending_confirmation" for x in ops if x["item_type"] == "teacher_opinion")
            assert all(x["metadata"].get("ambiguous_requirement") for x in ops if x["item_type"] == "teacher_opinion")
        if sc.get("negatives"):
            neg = [x for x in ops if x["item_type"] == "teacher_opinion" and x["metadata"].get("polarity") == "negative"]
            assert len(neg) == sc["negatives"]
        if not sc.get("pending"):
            assert val["valid"], f"{sc['id']} validator errors: {val['errors']}"
        tp += c_tp
        fp += c_fp
        fn += c_fn
        per_case.append({"case": sc["id"], "expected": len(expectations), "expected_atomic": expectations,
                         "extracted": extracted,
                         "tp": c_tp, "fp": c_fp, "fn": c_fn, "valid": val["valid"]})
    p = tp / (tp + fp) if (tp + fp) else 1.0
    r = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    expected_total = sum(len(atomic_expectations(sc)) for sc in RULE_SCENARIOS)
    assert tp + fn == expected_total, (tp, fn, expected_total)
    return {"definition": "atomic_requirement = 可独立确认/拒绝的一条老师意见项；多片段原子要求全部片段命中同一条系统意见计 1 TP",
            "expected_total": expected_total, "tp": tp, "fp": fp, "fn": fn,
            "precision": round(p, 4), "recall": round(r, 4),
            "f1": round(f1, 4), "per_case": per_case, "failures": failures}


def test_r71_rule_scenarios_f1_target_and_failures():
    metrics = run_rule_scenarios()
    assert metrics["f1"] >= 0.90, metrics
    expected_total = sum(len(atomic_expectations(sc)) for sc in RULE_SCENARIOS)
    assert metrics["expected_total"] == expected_total == 23
    assert metrics["tp"] == expected_total and metrics["tp"] + metrics["fn"] == metrics["expected_total"]
    assert metrics["fp"] == 0 and metrics["fn"] == 0
    assert not metrics["failures"], metrics["failures"]
    # 每条老师意见保留原话、segment_id、音频范围；复杂场景证据验证全通过
    net = [c for c in metrics["per_case"] if not c["valid"]]
    assert not net, net


def test_r71_opinion_metadata_ranges_and_ai_source_link():
    segs, res, val = _review(RULE_SCENARIOS[-1]["specs"])
    assert val["valid"]
    ops = [x for x in res["items"] if x["item_type"] == "teacher_opinion"]
    ais = [x for x in res["items"] if x["item_type"] == "ai_suggestion"]
    assert len(ops) == 4 and len(ais) == 4
    assert [o["metadata"]["enumeration_marker"] for o in ops] == ["第一", "第二", "第三", "另外"]
    for op in ops:
        assert op["evidence_segment_ids"] == ["seg_0"]
        assert op["source_audio_ranges"][0]["segment_id"] == "seg_0"
        assert op["source_audio_ranges"][0]["wav_start_ms"] == 0
        assert op["source_audio_ranges"][0]["wav_end_ms"] == 1800
        sq = op["metadata"]["segment_quotes"]
        assert len(sq) == 1 and sq[0]["quote"] == op["quote_text"]
        assert sq[0]["char_start"] is not None and sq[0]["char_end"] > sq[0]["char_start"]
    for ai, op in zip(ais, ops):
        assert ai["ai_generated"] is True and ai["is_teacher_quote"] is False
        assert ai["metadata"]["derived_from_item_local_ids"] == [op["local_id"]]
        assert ai["metadata"]["source_opinion_local_id"] == op["local_id"]


def test_r71_compound_question_merge_followup_and_second_question_regression():
    specs = [
        ("teacher", "你的训练集怎么划分？评价指标有哪些？"),
        ("student", "训练集按说话人划分。指标包括PESQ和STOI。"),
        ("teacher", "第二个问题，你的创新点是什么？"),
        ("teacher", "那如果没有明显停顿就换人，聚类会不会合并错？"),
    ]
    segs, res, val = _review(specs)
    assert val["valid"]
    qs = [x for x in res["items"] if x["item_type"] == "teacher_question"]
    assert len(qs) == 3
    q1, q2, q3 = qs
    assert q1["metadata"]["is_compound"] is True and q1["metadata"]["subquestion_count"] == 2
    assert [s["quote_text"] for s in q1["metadata"]["subquestions"]] == ["你的训练集怎么划分？", "评价指标有哪些？"]
    # 复合问题共用同一学生回答（学生回答项 linked_question_local_ids 只指向 q1）
    answers = [x for x in res["items"] if x["item_type"] == "student_answer"]
    assert len(answers) == 1
    assert answers[0]["metadata"]["linked_question_local_ids"] == [q1["local_id"]]
    assert q1["metadata"]["answer_status"] == "answered"
    # R7 遗留回归：“第二个问题”是新问题，不是追问
    assert q2["metadata"]["is_follow_up"] is False and q2["metadata"]["question_kind"] == "primary"
    assert q2["parent_item_local_id"] is None
    # 明确“那……”仍是追问；两个问题均未回答，等待人工，不编造答案
    assert q3["metadata"]["is_follow_up"] is True and q3["metadata"]["question_kind"] == "follow_up"
    assert q3["metadata"]["unanswered"] is True and q3["metadata"]["answer_status"] == "unanswered"
    assert q2["metadata"]["unanswered"] is True and q2["metadata"]["answer_status"] == "unanswered"


# ---------------------------------------------------------------- API 级：独立操作、级联状态一致、撤销入口数据
def insert_run(om, session_id, run_id, version_no=1):
    now = 1000.0 + version_no
    with om._lock():
        conn = om._conn()
        conn.execute(
            "INSERT INTO offline_runs (run_id, job_id, session_id, version_no, audio_digest, audio_path,"
            " model_revision, config_json, config_digest, speaker_status, summary_json, created_at, completed_at)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (run_id, "job_" + run_id, session_id, version_no, "digest", "recording.wav", "r71-test",
             "{}", "cfg", "completed", json.dumps({"audio": {"timeline_duration_ms": 40000, "wav_duration_ms": 40000}}), now, now))
        conn.commit()


def insert_segment(om, session_id, run_id, segment_id, index, text, *, role="student", role_source="manual"):
    st = index * 2000
    en = st + 1800
    with om._lock():
        conn = om._conn()
        conn.execute(
            "INSERT INTO offline_segments (segment_id, run_id, session_id, seg_index, source_track,"
            " start_sample, end_sample, wav_start_sample, wav_end_sample, start_ms, end_ms, time_source,"
            " asr_text, raw_text, speaker_cluster, role, role_source, quality_flags, model_revision, speaker_score)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (segment_id, run_id, session_id, index, "offline", st * 16, en * 16, st * 16, en * 16,
             st, en, "model_token_timestamp", text, text, "spk_t" if role == "teacher" else "spk_s",
             role, role_source, "[]", "r71-test", 0.9))
        conn.commit()


@pytest.fixture
def env(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    mgr = DefenseSessionManager(data_dir)
    mgr.create_session("ds_r71", "Round7.1 复盘验收", recording_enabled=True)
    om = OfflineManager(mgr, fake=True, auto_start=False)
    insert_run(om, "ds_r71", "run_r71", 1)
    insert_segment(om, "ds_r71", "run_r71", "seg_s0", 0, "我汇报一下研究进展。", role="student")
    insert_segment(om, "ds_r71", "run_r71", "seg_t0", 1,
                   "第一，补充一百二十条样本的划分方式。第二，增加失败案例章节。", role="teacher")
    insert_segment(om, "ds_r71", "run_r71", "seg_s1", 2, "我会补充样本划分方式和失败案例。", role="student")
    yield data_dir, mgr, om
    try:
        om.stop(timeout=1.0)
    except Exception:
        pass
    try:
        mgr.close()
    except Exception:
        pass


@pytest.fixture
def client(env):
    data_dir, mgr, om = env
    app.state.store = ScriptStore(data_dir / "scripts.json")
    app.state.engine = DummyEngine()
    app.state.tts = DummyTTS()
    app.state.llm = DummyLLM(delay=0.01)
    app.state.started_at = 1.0
    app.state.defense_mgr = mgr
    app.state.offline = om
    return TestClient(app)


def test_r71_ai_cascade_reject_undo_and_exports_consistency(env, client):
    data_dir, mgr, om = env
    gen = om.generate_review("run_r71")
    rid = gen["review_run"]["review_run_id"]
    rev = om.get_review("run_r71", rid)
    ops = rev["teacher_opinions"]
    ais = rev["ai_suggestions"]
    assert len(ops) == 2 and len(ais) == 2
    op1, op2 = ops[0]["item_id"], ops[1]["item_id"]
    ai1, ai2 = ais[0]["item_id"], ais[1]["item_id"]

    # 拒绝意见 1 → 只级联拒绝其关联 AI 建议 1，意见 2 / AI 2 保持待确认
    r = client.patch(f"/api/review/runs/{rid}/items/{op1}", json={"review_status": "rejected"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert len(body["cascade_ai"]) == 1
    rev = om.get_review("run_r71", rid)
    by_id = {x["item_id"]: x for x in rev["all_items"]}
    assert by_id[op1]["review_status"] == "rejected"
    assert by_id[ai1]["review_status"] == "rejected" and by_id[ai1]["source_rejected"] is True
    assert by_id[ai1]["source_opinion_statuses"] == {op1: "rejected"}
    assert by_id[op2]["review_status"] == "pending_confirmation"
    assert by_id[ai2]["review_status"] == "pending_confirmation" and by_id[ai2]["source_rejected"] is False
    # 来源意见被拒绝时禁止确认 AI 建议
    r2 = client.patch(f"/api/review/runs/{rid}/items/{ai1}", json={"review_status": "confirmed"})
    assert r2.status_code == 409 and "来源老师意见已被拒绝" in r2.json().get("detail", {}).get("message", "")

    # 导出 JSON / MD 与页面状态一致
    ej = client.get(f"/api/review/runs/{rid}/export?format=json")
    assert ej.status_code == 200
    exp = ej.json()
    eitems = {x["item_id"]: x for x in exp["all_items"]}
    assert eitems[op1]["review_status"] == "rejected" and eitems[ai1]["review_status"] == "rejected"
    assert exp["all_items"] and [x["review_status"] for x in exp["all_items"]] == [x["review_status"] for x in rev["all_items"]]
    emd = client.get(f"/api/review/runs/{rid}/export?format=md").text
    assert "关联来源意见" in emd and "op1（已拒绝）" in emd
    assert "老师原话" in emd and "AI 推导建议" in emd

    # 撤销来源意见 → AI 建议恢复原 pending 状态
    u = client.post(f"/api/review/runs/{rid}/items/{op1}/undo")
    assert u.status_code == 200
    assert u.json()["restored_cascade_ai"] == [{"item_id": ai1, "status": "pending_confirmation"}]
    rev = om.get_review("run_r71", rid)
    by_id = {x["item_id"]: x for x in rev["all_items"]}
    assert by_id[op1]["review_status"] == "pending_confirmation"
    assert by_id[ai1]["review_status"] == "pending_confirmation" and by_id[ai1]["source_rejected"] is False

    # 每条意见可独立确认/拒绝；确认 op1 不自动确认 AI1，AI1 仍需人工单独确认
    assert client.patch(f"/api/review/runs/{rid}/items/{op1}", json={"review_status": "confirmed"}).status_code == 200
    rev = om.get_review("run_r71", rid)
    by_id = {x["item_id"]: x for x in rev["all_items"]}
    assert by_id[op1]["review_status"] == "confirmed" and by_id[ai1]["review_status"] != "confirmed"
    assert client.patch(f"/api/review/runs/{rid}/items/{ai1}", json={"review_status": "confirmed"}).status_code == 200
    assert client.patch(f"/api/review/runs/{rid}/items/{op2}", json={"review_status": "rejected"}).status_code == 200
    rev = om.get_review("run_r71", rid)
    by_id = {x["item_id"]: x for x in rev["all_items"]}
    assert by_id[op2]["review_status"] == "rejected" and by_id[ai2]["review_status"] == "rejected"
    assert by_id[op1]["review_status"] == "confirmed" and by_id[ai1]["review_status"] == "confirmed"


def test_r71_pending_item_edit_exposes_can_undo_after_note(env, client):
    data_dir, mgr, om = env
    gen = om.generate_review("run_r71")
    rid = gen["review_run"]["review_run_id"]
    rev = om.get_review("run_r71", rid)
    student_item = next(x for x in rev["all_items"] if x["item_type"] == "student_statement")
    iid = student_item["item_id"]
    assert student_item["review_status"] == "pending_confirmation"
    assert student_item["can_undo"] is False
    # 待确认项仅修改备注：状态仍 pending，但 can_undo=True，前端据此渲染撤销入口
    r = client.patch(f"/api/review/runs/{rid}/items/{iid}", json={"confirmed_text": "人工补充备注"})
    assert r.status_code == 200
    rev = om.get_review("run_r71", rid)
    it = next(x for x in rev["all_items"] if x["item_id"] == iid)
    assert it["review_status"] == "pending_confirmation"
    assert it["confirmed_text"] == "人工补充备注"
    assert it["can_undo"] is True
    # 页面/JSON/MD 均包含该备注
    exp = client.get(f"/api/review/runs/{rid}/export?format=json").json()
    assert next(x for x in exp["all_items"] if x["item_id"] == iid)["confirmed_text"] == "人工补充备注"
    # 撤销后备注恢复，can_undo 变回 False
    u = client.post(f"/api/review/runs/{rid}/items/{iid}/undo")
    assert u.status_code == 200
    rev = om.get_review("run_r71", rid)
    it = next(x for x in rev["all_items"] if x["item_id"] == iid)
    assert it["review_status"] == "pending_confirmation"
    assert it["confirmed_text"] == student_item["confirmed_text"]
    assert it["can_undo"] is False


def test_r71_review_version_isolation_keeps_old_versions(env):
    data_dir, mgr, om = env
    g1 = om.generate_review("run_r71")
    rrid1 = g1["review_run"]["review_run_id"]
    rev1 = om.get_review("run_r71", rrid1)
    assert rev1["review_run"].get("config", {}).get("engine_version") == "r7.1_deterministic_v2"
    # 旧版本仍可读取；强制重跑生成新版本不覆盖旧版本
    g2 = om.generate_review("run_r71", force_rerun=True)
    rrid2 = g2["review_run"]["review_run_id"]
    assert rrid2 != rrid1
    assert len(om.list_reviews("run_r71")) >= 2
    old = om.get_review("run_r71", rrid1)
    assert old["review_run"]["review_run_id"] == rrid1
    assert old["review_run"]["config"].get("engine_version") == "r7.1_deterministic_v2"