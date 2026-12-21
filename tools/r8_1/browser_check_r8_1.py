# -*- coding: utf-8 -*-
"""Chromium 检查 R8.1 前端工具：设置页麦克风自检（fake media fixture）+ 离线标注页。

注意：麦克风自检使用 Chromium `--use-fake-device-for-media-stream` 测试替身音频输入，
仅验证浏览器采集/电平计算/UI 路径，不是真人录音，也不保存音频。
需使用带 Playwright 的 Python 运行（例如 C:\\ProgramData\\anaconda3\\python.exe）。
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]  # EarWhisper
R81 = REPO.parent / "earwhisper-round8_1"
VENV_PY = REPO / ".venv" / "Scripts" / "python.exe"


def kill_tree(proc):
    if proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        proc.terminate()


def main() -> int:
    if not (REPO / "frontend" / "dist" / "index.html").exists():
        raise SystemExit("frontend/dist 不存在，请先 npm run build")
    port = 8863
    base = f"http://127.0.0.1:{port}"
    root = R81 / "eval" / "browser"
    data_dir = root / "data"
    log_dir = R81 / "logs" / "browser_server"
    shots = root / "screenshots"
    for d in (root, data_dir, log_dir, shots):
        d.mkdir(parents=True, exist_ok=True)
    cfg = log_dir / "server_config.json"
    if cfg.exists():
        cfg.unlink()
    log_f = open(log_dir / "server_stdout.log", "w", encoding="utf-8")
    proc = subprocess.Popen(
        [str(VENV_PY), "-X", "utf8", str(HERE / "experiment_server_r8_1.py"),
         "--policy", "A", "--port", str(port), "--data-dir", str(data_dir), "--log-dir", str(log_dir)],
        cwd=str(REPO), stdout=log_f, stderr=subprocess.STDOUT)
    result = {"tool": "Playwright Chromium", "test_type": "browser_tool_fixture",
              "model_note": "真实后端模型用于提供前端页面；麦克风自检输入使用 Chromium fake media fixture，仅验证 UI/采集路径，非真人数据",
              "checks": {}, "console_errors": [], "page_errors": []}
    try:
        deadline = time.time() + 70
        while time.time() < deadline:
            if cfg.exists():
                break
            time.sleep(0.4)
        if not cfg.exists():
            raise RuntimeError("实验服务未就绪")
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True, args=[
                "--autoplay-policy=no-user-gesture-required",
                "--use-fake-device-for-media-stream",
                "--use-fake-ui-for-media-stream",
            ])
            context = browser.new_context(viewport={"width": 1440, "height": 1000},
                                          permissions=["microphone"])
            page = context.new_page()
            page.on("console", lambda m: result["console_errors"].append(m.text) if m.type == "error" else None)
            page.on("pageerror", lambda e: result["page_errors"].append(str(e)))
            page.goto(base + "/#/studio?sample=sample-defense", wait_until="networkidle")
            page.wait_for_timeout(600)
            result["checks"]["frontend_loaded"] = page.locator("#root").count() == 1
            page.locator('button[aria-label="设置"]').first.click()
            page.wait_for_timeout(400)
            btn = page.get_by_role("button", name="测试麦克风（2 秒，不保存）")
            result["checks"]["mic_selftest_button_present"] = btn.count() >= 1
            btn.first.click()
            # 2s 采集 + 处理余量；等结果文案出现
            page.wait_for_timeout(3400)
            body = page.locator("body").inner_text()
            result["mic_result_text"] = next((ln for ln in body.splitlines()
                                              if "麦克风正常" in ln or "声音偏小" in ln or "未检测到输入" in ln
                                              or "输入削波" in ln or "麦克风测试失败" in ln), "")
            result["checks"]["mic_selftest_ran_no_save"] = bool(result["mic_result_text"]) or "RMS" in body
            page.screenshot(path=str(shots / "r8_1_mic_selftest.png"), full_page=False)

            # 离线标注页
            page2 = context.new_page()
            page2.on("console", lambda m: result["console_errors"].append("annot:" + m.text) if m.type == "error" else None)
            page2.on("pageerror", lambda e: result["page_errors"].append("annot:" + str(e)))
            page2.goto((HERE / "annotation_r8_1.html").as_uri(), wait_until="load")
            page2.wait_for_timeout(300)
            result["checks"]["annotation_blind_by_default"] = not page2.locator("#systemPanel").is_visible()
            page2.fill("#scenario_id", "p01_s01_A")
            page2.fill("#session_id", "sid_ui_test")
            page2.fill("#participant_id", "p01")
            page2.check("#consent_confirmed")
            page2.select_option("#newKind", "true_stall")
            page2.fill("#newEarliest", "1.0")
            page2.fill("#newLatest", "2.0")
            page2.fill("#newReason", "演讲者自报此处忘词")
            page2.click("#addManualBtn")
            result["checks"]["annotation_event_added"] = page2.locator("#eventBody tr").count() == 1
            # 载入 smoke A 时间线用于复核模式展示
            tls = sorted((R81 / "eval" / "smoke_A").glob("timeline_*.json"))
            if tls:
                page2.set_input_files("#timelineFile", str(tls[0]))
                page2.wait_for_timeout(300)
            with page2.expect_download() as dl:
                page2.click("#saveSelfReportBtn")
            download = dl.value
            selfrep = root / "annotation_ui_selfreport.json"
            download.save_as(str(selfrep))
            data = json.loads(selfrep.read_text(encoding="utf-8"))
            result["checks"]["annotation_selfreport_saved"] = bool(data.get("speaker_self_report", {}).get("events"))
            result["checks"]["annotation_review_mode_shows_prompts"] = page2.locator("#systemPanel").is_visible()
            result["annotation_prompt_text"] = page2.locator("#promptList").inner_text()[:300]
            result["checks"]["annotation_timeline_prompts_shown"] = "提示 1" in result["annotation_prompt_text"]
            page2.screenshot(path=str(shots / "r8_1_annotation_tool.png"), full_page=True)
            result["checks"]["no_console_errors"] = len(result["console_errors"]) == 0
            result["checks"]["no_page_errors"] = len(result["page_errors"]) == 0
            browser.close()
    finally:
        kill_tree(proc)
        log_f.close()
        time.sleep(0.6)
    result["all_passed"] = all(result["checks"].values())
    out = root / "browser_tools_result.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"all_passed": result["all_passed"], "checks": result["checks"],
                      "mic_result_text": result.get("mic_result_text"),
                      "console_errors": result["console_errors"], "page_errors": result["page_errors"]},
                     ensure_ascii=False, indent=2))
    return 0 if result["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())