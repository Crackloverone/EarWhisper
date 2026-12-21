# Round 5.2 状态文档（Barge-in 回声保护与用户打断可靠性专项修复）

**日期**：2026-12-19
**状态**：已完成实现、验收与交付；**有条件建议进入 Round 6**。
**详细报告**：`../../EARWHISPER_OPTIMIZATION_ROUND5_2.md`

---

## 1. 当前结论

- D-2 根因已证实并修复：播放窗口内流式 ASR 先输出 cue0 残留单字“人”，R5.1 因 `len<4` 将其判为“非回声证据”，触发 `repeat_prompt`/`short_noise`/`external_echo` 误取消。
- 默认策略 `joint_c3`（环境变量 `EARWHISPER_BARGE_POLICY` 未设置时生效）：
  - A 类：持续 VAD + 新鲜、稳定、非回声且 `norm_len >= 3` 的 ASR 文本；
  - B 类：与当前提示文本 containment（LCS/minlen）>= 0.65，判回声疑似并保护播放；
  - C 类：短文本/单字/两字/不稳定/证据不足，不直接放行，0.8s 有界超时（需最近文本 len>=2 且 VAD 持续）后允许进入 3 tick 计数；
  - 保留 R5.1 陈旧证据清除（`_reset_asr_evidence` on play_started / whisper）与默认 3 tick（`TICK_INTERVAL=0.10s`、`ACTIVE_VAD_HOLD=0.36s` 未改）；VAD、回声守卫阈值常量与前端 `player.js` 未改。
- 稳定性修复：`_record_asr_evidence()` 将“单调前缀续写”视为已稳定（与 `_partial_stable_ready` 语义一致），修复冻结集 `frz_user_partial_late` 在 ASR 续写撞上 tick 时清零 A tick 的边界缺陷；未调整任何阈值、未识别场景名或硬编码预期。
- 策略回滚：设 `EARWHISPER_BARGE_POLICY=r51` 并重启后端即可回到 Round 5.1 行为。

## 2. 最终验收结果（最终代码）

| 项目 | 结果 | 证据 |
|---|---|---|
| R5.1 八场景回归（真实 Chromium+WS+ASR/VAD） | **8/8**（修复前基线 5/8） | `earwhisper-round5/r5_2_eval/baseline/r51_after_default_final2.json` |
| 开发集 DEV | **15/15**（C1 14/15、C2 15/15、C3 15/15；C3 延迟更优） | `dev/c3_default_final2.json`；候选 `dev/c1.json`、`dev/c1_partial_retry.json`、`dev/c2.json` |
| 冻结验收集 FROZEN | **16/16**（修复前 15/16，`frz_user_partial_late` 失败已修复并保留原始失败证据） | `frozen/c3_default_frozen_final2.json`；失败证据 `frozen/c3_default_frozen_final.json` |
| 全量 pytest | **144 passed, 1 warning in 84.71s** | `logs/pytest_full_r5_2_final.log` |
| 离线专项 | **12 passed, 1 warning in 11.15s** | `logs/pytest_offline_r5_2_final.log` |
| 前端构建 | **成功**（vite 5.4.21，1987 modules，7.53s） | `logs/frontend_build_r5_2_final.log` |
| 浏览器 console errors | 0（R5.1/DEV/FROZEN 最终运行） | 对应 JSON `console_errors: []` |

最终服务：`127.0.0.1:8000`，默认 `joint_c3`，wrapper PID 23884 / child 34976，`/api/health` ok=true；日志 `logs/server_restart_12_default.log/.err.log`。

## 3. 代码与测试文件

- `EarWhisper/backend/session.py`（本轮修改，未提交）：策略预设与 `load_barge_policy`、`_reset_asr_evidence`、`_record_asr_evidence`（含单调续写稳定）、`_evidence_kind`、`_barge_echo_suspect`、`_barge_allowed`、`_tick` C 超时与 trace 字段；`_echo_suspect` 恢复 R5.1 语义用于对齐/抑制，避免破坏 `test_stall_triggers_whisper_then_resume`。
- `EarWhisper/tests/test_barge_joint_evidence_r52.py`（新增，6 个测试，覆盖三态、C 超时、单调续写）。
- `EarWhisper/backend/app.py`：保留 R5.1 `debug_barge_trace` WS 指令与 ping/ended stats。
- 测试 harness：`r5_2_eval/barge_browser_r52.py`、`scenarios_r52.py`、`summarize_r52.py`、`assets/gen_tts.py`。
- 合并时间线：`r5_2_eval/barge_timeline_r52.json`、`barge_timeline_r52.csv`、`comparison_r52.json`。

## 4. 关键指标

- R5.1 三处误取消（`repeat_prompt`/`short_noise`/`external_echo`）均已消除：分别为 play_done、no_barge_within_window、play_done。
- DEV/FROZEN 的短噪声、单字/两字幻觉、回声（含不同增益/延迟）均**无误取消**。
- 正常打断仍可触发，但延迟回归：R5.1 用户开口→浏览器 stop 约 315–424ms → R5.2 **约 942–1262ms**（R5.1 回归四场景 961.8–1261.7ms）；前缀与提示重合场景约 3.18–3.50s；全部超过 500ms，逐例分析见主报告 §7.4。服务端 `barge_ms` 保持约 202–219ms（3 tick 未改）。
- 物理停声：**not_measured**（无可靠声学测量设备）；所有测试为合成/TTS 音频经真实 WS 注入真实流式 ASR/VAD + 真实 Chromium，非真实麦克风。
- `repeat_prompt` / `frz_user_exact_repeat`：同文复述与扬声器回声在文本上不可辨识，当前规则为播放窗口内保护、自然播完；属产品取舍，不宣称完全解决。
- `frz_echo_plus_user` 通过仅为合成混合音频结论，不代表真实声学可辨识。

## 5. 未完成 / 待确认

- **待技术负责人确认**：是否接受正常打断延迟升至 942–1262ms 及同文复述保护的产品取舍；若不接受，需先做首证据延迟优化对照实验。
- 未执行：真实麦克风/真人声学测试、物理停声测量；1800s（及 600s 检查点）实时持续测试未重跑（本轮未触及音频接收/队列/录音保存逻辑，沿用 R5.1 结果）。
- 残余风险：持续 0.8s 的 2 字幻觉 + VAD 活跃可能触发 C 超时取消（冻结集未覆盖该组合，建议补测）。
- 未开发 Round 6（RAG、术语纠错、大模型润色），符合约束。
- Git 仓库原有 R5/R5.1/R5.2 修改均未提交；未执行 reset/clean/删除数据。

## 6. 复现命令（PowerShell）

```powershell
cd 'D:\my-coding-projects\语音大作业\EarWhisper'
.\.venv\Scripts\python.exe -X utf8 -m uvicorn backend.app:app --host 127.0.0.1 --port 8000

cd 'D:\my-coding-projects\语音大作业\earwhisper-round5\r5_2_eval'
& 'C:\ProgramData\anaconda3\python.exe' -X utf8 .\barge_browser_r52.py --suite r51 --debug-trace --out .\baseline\r51_after_default_final2.json
& 'C:\ProgramData\anaconda3\python.exe' -X utf8 .\barge_browser_r52.py --suite dev --debug-trace --out .\dev\c3_default_final2.json
& 'C:\ProgramData\anaconda3\python.exe' -X utf8 .\barge_browser_r52.py --suite frozen --debug-trace --out .\frozen\c3_default_frozen_final2.json
& 'C:\ProgramData\anaconda3\python.exe' -X utf8 .\summarize_r52.py

cd 'D:\my-coding-projects\语音大作业\EarWhisper'
.\.venv\Scripts\python.exe -X utf8 -m pytest -q
.\.venv\Scripts\python.exe -X utf8 -m pytest tests\test_offline.py -q
cd frontend; npm.cmd run build
```