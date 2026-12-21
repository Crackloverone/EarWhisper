# EarWhisper Round 5.1 阶段状态与运行手册（ROUND5_1_STATUS）

> **最后更新**：2026-12-19
> **当前阶段**：Round 5.1 工程验收补强已完成（A 浏览器端到端通过；B 离线性能复测通过；C 60s/600s 检查点/1800s 真 1× 实时测试通过；D Barge-in 时间线已执行，发现并修复 1 个陈旧证据缺陷，仍保留 1 个 P1 回声保护误放行缺陷；E 全量回归 138 passed、离线专项 12 passed、前端构建通过）
> **关联文档**：`../../EARWHISPER_OPTIMIZATION_ROUND5_1.md`、`../../EARWHISPER_OPTIMIZATION_ROUND5.md`、`../../ROUND4_EVIDENCE_ADDENDUM.md`

---

## 1. 阶段完成情况

| 任务 | 状态 | 已完成内容 | 证据 |
|---|---|---|---|
| A 浏览器端到端验收 | ✅ 完成并通过 | Playwright + 真实 Chromium 对 `ds_r5_two_speaker_03` v5 `run_930bc61fb589` 全流程：打开会话、工作台、回听 seg1 定位/停止、改名与角色确认、文本修订/撤销/再修订、单段改归属/撤销、合并/撤销、导出 JSON/MD、刷新/重启持久化、v4/v5 版本隔离、隔离会话两种删除、恢复 v5 原始干净态 | `earwhisper-round5/r5_1_eval/browser/phase1_result.json`、`phase2_result.json`、`export_browser.json/.md`、`screenshots/01..10.png` |
| B 离线性能复测 | ✅ 完成（n=3） | 同一 61.852s 音频 3 次独立冷启动真实 worker；3 次文本/分段/聚类一致；推理 RTF min/P50/max=0.3250/0.3843/0.4650；端到端 RTF 0.8499/1.0498/1.3910；峰值内存 3355.4/3392.5/3392.6MB；记录后台 CPU/内存；未做线程优化 | `r5_1_eval/perf/run_1..3.json`、`offline_perf_runs.json`、`offline_perf_summary.json`、`offline_perf_runs.csv` |
| C 60s 真 1× 校准 | ✅ 完成并通过（最终代码基线） | 会话 `ds_adfdc8c7bb5b4c8a`；feed 60.004s（0.9999×，realtime_valid）；发送滞后 P95 3.476ms/max 46.96ms；样本守恒 976000/976000；WAV 976000 帧；尾帧 confirmed；realtime_skipped=0；RSS 153–156MB | `r5_1_eval/realtime/recording_60s_realtime_r5_1_postfix.json/.resources.csv/.console.log` |
| C 600s 检查点 | ✅ 完成（同一 1800s 实验） | 600.000s 边界 drift=0.0ms、frames_sent=30000、1.000×；检查点 ping 41.06ms 收到 stats（realtime_skipped=0、inflight_max=1）；独立提取文件已保存；未单独再跑独立 600s 实验 | `r5_1_eval/realtime/recording_600s_checkpoint_from_1800s.json` |
| C 1800s 真 1× 持续 | ✅ 完成并通过 | 会话 `ds_5fb34e17b45e4cd8`；feed 1800.0s（1.000×）；frames_sent=90050；样本守恒 28,816,000/28,816,000；gaps=0、dropped=0、write_errors=0；WAV 28,816,000 帧、57,632,044 B 精确一致；尾帧 confirmed；realtime_skipped=0/inflight_max=1；发送滞后 P95 3.247ms/max 145.82ms；系统 CPU mean 58.49%，可用内存 min 1986.87MB，服务端 RSS max 386.71MB | `r5_1_eval/realtime/recording_1800s_realtime_r5_1.json/.resources.csv/.console.log`、`EarWhisper/data/defense/ds_5fb34e17b45e4cd8/recording.wav`、`manifest.json` |
| D Barge-in 时间线 | ⚠️ 已执行，部分失败 | 8 场景覆盖全部要求；3 tick 保留、阈值未改；正常打断/耳机/播放前/正常停顿通过；`repeat_prompt`/`short_noise`/`external_echo` 仍误 barge（207–217ms），定位为 P1 缺陷 D-2；修复 D-1 陈旧 ASR 证据绕过并新增回归测试；物理停声 not_measured | `r5_1_eval/barge_in/barge_browser.py`、`barge_in_browser_timeline.json`、`barge_in_browser_timeline_before_echo_fix.json`、`barge_in_browser_timeline_subset_diag.json` |
| E 回归与交付 | ✅ 完成 | 全量 pytest 138 passed（1 warning，70.72s）；离线专项 12 passed；前端构建成功（7.10s）；新增 `tests/test_barge_stale_evidence.py`；两份 R5.1 报告 | `r5_1_eval/pytest_full_r5_1.log`、`pytest_offline_r5_1.log`、`frontend_build_r5_1.log`、`EARWHISPER_OPTIMIZATION_ROUND5_1.md` |

## 2. 当前关键标识与代码修改

- 服务：`http://127.0.0.1:8000`（`.venv\Scripts\python.exe -X utf8 -m uvicorn backend.app:app --host 127.0.0.1 --port 8000`；最新启动日志 `r5_1_eval/browser/server_restart_5.log/.err.log`；wrapper PID 36868 / 监听 PID 10052）。
- 验收会话 `ds_r5_two_speaker_03`：v5 `run_930bc61fb589` 已恢复原始干净状态（`说话人 A/B`、`role=unknown`、`edited_fields=[]`、`text==raw_text`；history 计数 `segment_edits=3, speaker_edits=5` 为审计历史）；v4 `run_ba79ee62e9d9` 的 R5 修订保持，无跨版本污染。
- 任务 C 会话：60s 最终 `ds_adfdc8c7bb5b4c8a`；60s 早期 `ds_2af18885afe449c6`；1800s `ds_5fb34e17b45e4cd8`（1801s，含 1s 尾帧）。
- 本轮未提交代码修改（`git status` 保留全部 R5/R5.1 修改与未跟踪文件）：
  1. `backend/session.py`：
     - 修复 D-1：`_generate_whisper` 设置 `_echo_guard` 后清空 `_recent_asr_text=""`、`_recent_asr_is_echo=True`；`on_play_event` 的 `play_started` 分支同样重置并清空 `_play_vad_first_at`。
     - 观测：初始化/重置 `_play_vad_first_at`；播放中记录首个 voiced 帧；`whisper_cancel.server_timing` 增加 `first_vad_active_epoch_ms`/`barge_condition_met_epoch_ms`/`cancel_emitted_epoch_ms`/`barge_ms`/`vad_ticks_required` 及回声守卫/最近 ASR 诊断字段；`_stats_snapshot` 增加 `max_asr_ms`/`realtime_skipped`/`audio_inflight_max`。
  2. `backend/app.py`：WS `ping` 回复增加 `stats`；`_end_defense` 的 `defense_state ended` 增加 `stats`。
  3. 新增 `tests/test_barge_stale_evidence.py`（3 项回归测试）。
  - **回滚**：只回退上述增量；不执行 git reset/clean；未改 VAD 阈值、回声守卫阈值（`len<4`、0.75 重合）、3 tick、核心对齐算法。
- 已知 P1 缺陷 **D-2**（未修复，待技术负责人批准）：播放窗口内早期短 ASR partial/单字幻觉（实测取消时 `recent_asr_text="人"`、`echo_suspect_count=0`）被 `_echo_suspect()` 判为非回声（`len<4` 直接 False；早期 partial 重合度未达 0.75），`_barge_allowed()` 放行 3 tick 后取消播放；导致 `repeat_prompt`/`short_noise`/`external_echo` 误 barge（207–217ms）。修复建议见主报告 §6.3：窗口内要求足够长度/稳定的非重合文本、过滤短噪声幻觉文本、以稳定用户语音证据放行，并做真实声学复测。

## 3. 验证命令（当前可复现）

```powershell
cd D:\my-coding-projects\语音大作业\EarWhisper
# 全量测试（最近：138 passed, 1 warning in 70.72s）
.\.venv\Scripts\python.exe -X utf8 -m pytest -q
# 离线专项（12 passed in 9.71s）
.\.venv\Scripts\python.exe -X utf8 -m pytest tests\test_offline.py -q
# Barge 回归专项
.\.venv\Scripts\python.exe -X utf8 -m pytest tests\test_barge_stale_evidence.py tests\test_echo_barge_joint.py -q
# 前端构建（最近 7.10s）
cd frontend; npm run build

# 证据复现（需服务运行）
cd D:\my-coding-projects\语音大作业\earwhisper-round5\r5_1_eval
C:\ProgramData\anaconda3\python.exe -X utf8 .\browser_e2e.py phase1
C:\ProgramData\anaconda3\python.exe -X utf8 .\bench_offline.py --runs 3
C:\ProgramData\anaconda3\python.exe -X utf8 .\run_ws_eval.py --seconds 60 --out .\realtime\recording_60s_realtime_r5_1_postfix.json --title "R5.1-60s真1x校准-postfix"
C:\ProgramData\anaconda3\python.exe -X utf8 .\run_ws_eval.py --seconds 1800 --checkpoints 600 --out .\realtime\recording_1800s_realtime_r5_1.json --title "R5.1-1800s真1x含600s检查点"
cd .\barge_in; C:\ProgramData\anaconda3\python.exe -X utf8 .\barge_browser.py 1
```

## 4. 阻塞点与未完成项（如实）

- **P1 缺陷 D-2 未修复**：回声保护对播放早期短 partial/单字幻觉/低重合 partial 误放行，导致复述提示、短促噪声、外放回声场景误打断；受本轮“不改 VAD/回声阈值、tick 数”约束，仅留证并给建议。
- **物理停声未测**：无可靠声学测量设备，所有 Barge-in 场景 `physical_audio_output_stopped=not_measured`；`browser stop()` 完成时间不等于实际停声延迟。
- **Barge-in 非真实声学链路**：真实 Chromium 页面 + 真实前端 `player.js` + 真实后端 WS + 1× 合成音频帧注入；不是真实麦克风/扬声器回声。
- **实时持续测试为合成恒定音频**（非真人语音，`asr_chars=0`），仅验证 1× 传输/服务端消费/落盘守恒/资源，不评价真实语音长时 ASR 准确率；600s 为同一 1800s 实验检查点，未单独跑独立 600s 且未单独保存 600s manifest 快照。
- **离线性能**：n=3，后台有 Doubao/WorkBuddy/pwsh 负载，系统 CPU 波动大；未做控制负载后的线程数/冷启动优化对照，不把 P95 当稳定总体结论；端到端 RTF 2/3 次 >1。
- **浏览器验收**：真实 Chromium 自动化 + 截图（10 张），未人工鼠标手测、未录屏、未测试其他浏览器。
- **长时 RSS 观察**：1800s 运行约 1661s 处服务端进程 RSS 从约 386MB 降至约 143MB（之后稳定），CPU/落盘/WS 无异常，原因未定性，建议后续监控。

## 5. 下一条命令（建议）

1. **优先处理 D-2（P1）**：在技术负责人批准下调整回声窗口内 barge 放行证据策略（保持 3 tick 的前提下，过滤短 partial/单字幻觉，等待稳定低重合文本），新增 `repeat_prompt`/`short_noise`/`external_echo` 自动化回归，并重跑 `barge_browser.py` 与全量 pytest。
2. 如条件允许，用真实麦克风+扬声器做声学回放测量，补测物理停声延迟并确认回声守卫阈值。
3. 重新运行 60s/600s/1800s 实时验证（若 D-2 修复涉及实时 WS 路径），并将 600s 独立运行与检查点证据分开留档。
4. 在关闭后台应用后复测离线性能（至少 3 次；如需统计结论再增加次数），保留当前配置为对照；经批准后再评估线程数/冷启动优化。
5. 完成上述修复与复测后，再评审是否进入 Round 6（RAG/术语纠错/大模型润色）。