# -*- coding: utf-8 -*-
"""无真人流程检查：Chromium 实际载入合成 WAV 到离线标注工具，检查盲标/复核/新 schema 与校验。

使用带 Playwright 的 Python 运行（例如 C:\\ProgramData\\anaconda3\\python.exe）。
输入音频必须明确为合成音频（dataset_type=synthetic_audio），不冒充真人。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", required=True)
    ap.add_argument("--timeline", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--html", default=str(Path(__file__).resolve().parent / "annotation_r8_1.html"))
    args = ap.parse_args()
    wav = Path(args.wav).resolve()
    tl = Path(args.timeline).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    checks = {}
    errors = []
    result = {"test_type": "flow_check_annotation_browser_synthetic_audio", "note": "合成音频流程夹具，非真人"}
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, args=["--autoplay-policy=no-user-gesture-required"])
        ctx = browser.new_context(viewport={"width": 1500, "height": 1100}, accept_downloads=True)
        page = ctx.new_page()
        page.on("console", lambda m: errors.append("console:" + m.text) if m.type == "error" else None)
        page.on("pageerror", lambda e: errors.append("pageerror:" + str(e)))
        page.goto(Path(args.html).resolve().as_uri(), wait_until="load")
        page.wait_for_timeout(300)
        checks["annotation_blind_by_default"] = not page.locator("#systemPanel").is_visible()
        opts = page.locator("#newKind option").all_inner_texts()
        checks["new_event_types_present"] = all(k in opts for k in ("simulated_stall", "emphasis_pause", "thinking_pause", "true_stall"))
        page.fill("#scenario_id", "flow_synthetic_annotation_A")
        page.fill("#session_id", "r81_smoke_A_flow_fixture")
        page.fill("#participant_id", "P01")
        page.select_option("#dataset_type", "synthetic_audio")
        page.select_option("#policy", "A")
        page.fill("#script_id", "sample-defense")
        page.fill("#audio_file", "flow_check/flow_data/policy_A/data/defense/r81_smoke_A/recording.wav")
        page.fill("#round_index", "1")
        page.fill("#policy_order", "A→E")
        page.fill("#annotator", "a_flow")
        page.fill("#subjective_disturbance_1_5", "2")
        page.fill("#subjective_timeliness_1_5", "3")
        # 载入真实录音链路生成的合成音频 recordings
        page.set_input_files("#audioFile", str(wav))
        page.wait_for_function("() => { const p=document.getElementById('player'); return p && isFinite(p.duration) && p.duration > 0.5; }", timeout=8000)
        dur = page.evaluate("document.getElementById('player').duration")
        result["audio_loaded_duration_s"] = round(float(dur), 3)
        checks["annotation_tool_reads_wav_duration"] = dur > 3.0
        # 添加 true_stall（盲标）
        page.select_option("#newKind", "true_stall")
        page.fill("#newEarliest", "1.5")
        page.fill("#newLatest", "3.5")
        page.fill("#newReason", "流程夹具：合成音频，仅验证窗口与字段")
        page.fill("#newSelfReport", "流程夹具自报（非真人）")
        page.evaluate("document.getElementById('player').currentTime = 1.2")
        page.wait_for_timeout(200)
        page.click("#markStartBtn")
        page.wait_for_timeout(450)
        page.evaluate("document.getElementById('player').currentTime = 2.2")
        page.wait_for_timeout(200)
        page.click("#addEventBtn")
        page.wait_for_timeout(200)
        checks["event_row_added"] = page.locator("#eventBody tr").count() == 1
        checks["self_report_column_present"] = page.locator("#eventBody [data-k='self_report']").count() == 1
        with page.expect_download() as dl:
            page.click("#saveSelfReportBtn")
        selfrep = out_dir / "flow_selfreport.json"
        dl.value.save_as(str(selfrep))
        sr = json.loads(selfrep.read_text(encoding="utf-8"))
        ev0 = (sr.get("events") or [{}])[0]
        checks["selfreport_saved_and_patched"] = bool(sr.get("speaker_self_report", {}).get("events"))
        checks["event_has_event_type_and_self_report"] = ev0.get("event_type") == "true_stall" and bool(ev0.get("self_report"))
        checks["event_has_required_metadata"] = all(ev0.get(k) not in (None, "") for k in ("participant_id", "session_id", "annotator", "gold_version"))
        page.wait_for_timeout(300)
        checks["review_mode_shows_prompts"] = page.locator("#systemPanel").is_visible()
        page.set_input_files("#timelineFile", str(tl))
        page.wait_for_timeout(400)
        prompt_text = page.locator("#promptList").inner_text()
        checks["timeline_prompt_shown_in_review"] = "提示 1" in prompt_text
        result["prompt_panel_excerpt"] = prompt_text[:160]
        # 复核模式添加正常停顿
        page.select_option("#newKind", "natural_pause")
        page.fill("#newReason", "流程夹具：正常换气停顿")
        page.fill("#newSelfReport", "流程夹具自报：正常停顿（非真人）")
        page.evaluate("document.getElementById('player').currentTime = 4.6")
        page.wait_for_timeout(200)
        page.click("#addManualBtn")
        page.wait_for_timeout(200)
        checks["second_event_added"] = page.locator("#eventBody tr").count() == 2
        val_text = page.locator("#validationBox").inner_text()
        result["validation_box_text"] = val_text
        checks["html_validation_passed_for_synthetic"] = "校验通过" in val_text
        with page.expect_download() as dl2:
            page.click("#saveDraftBtn")
        final = out_dir / "flow_annotation_final.json"
        dl2.value.save_as(str(final))
        data = json.loads(final.read_text(encoding="utf-8"))
        evs = data.get("events") or []
        checks["final_has_two_events"] = len(evs) == 2
        checks["second_event_natural_pause_should_false"] = any(e.get("event_type") == "natural_pause" and e.get("should_prompt") is False for e in evs)
        result["saved_annotation"] = str(final)
        page.screenshot(path=str(out_dir / "r8_1_human_annotation_flow.png"), full_page=True)
        checks["no_console_or_page_errors"] = len(errors) == 0
        browser.close()
    result["checks"] = checks
    result["errors"] = errors
    result["all_passed"] = all(checks.values())
    (out_dir / "flow_browser_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"all_passed": result["all_passed"], "checks": checks, "errors": errors,
                      "audio_loaded_duration_s": result["audio_loaded_duration_s"],
                      "validation_box_text": result["validation_box_text"][:200]}, ensure_ascii=False, indent=2))
    return 0 if result["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())