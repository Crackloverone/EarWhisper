# EarWhisper 2.0｜真人双人答辩录音与智能复盘端到端验收状态

> 更新时间：2026-12-21
> 当前状态：**端到端链路跑通（有条件通过）**；验收数据仅代表一场 4 分 37 秒两人模拟答辩，不外推普遍真人答辩性能。
> 完整报告：项目根 `EARWHISPER_DUAL_DEFENSE_E2E_ACCEPTANCE.md`
> 失败案例：`earwhisper-dual-defense/reports/KNOWN_FAILURES_AND_IMPROVEMENTS.md`

## 1. 阶段结论

已完成：资源释放与独立 8000 正式测试服务准备 → 真人双人答辩录制（有效会话 `ds_e268bbfd939d4c49`，4:37）→ 真实离线 Paraformer/FSMN-VAD/CT-Punc/CAM++ 转写与聚类（`job_a273d9035cbc` / `run_3aedf25062fc`）→ 人工角色确认与碎片簇合并 → 术语纠错（11 术语、14 建议；7 accepted / 1 rejected / 6 suggested，raw_text 未改）→ 复盘生成 v1（`rev_c7b7a5d1655b43`，review_items=21）→ 原声回听与浏览器 Playwright 验收 → JSON/Markdown 导出 → 人工真值/评测 JSON/CSV。

未完成/待人工：两位参与者尚未独立回听原始 WAV 复核逐字稿、时间边界、T03 缺失原因及提示音污染；DER 未计算；老师修改意见提取未通过（F1=0.2857）。

## 2. 关键运行状态

- 服务：`http://127.0.0.1:8000`，独立数据目录 `earwhisper-dual-defense\data`，PID 23460，`/api/health` ok=true。
- 离线能力：`available=true`、`fake_adapter=false`、模型版本 `earwhisper-r5-funasr1.2.6-cpu-57c83987035c`、`config_digest=cc4ea5c1332b69a82d78db9da1500bd99d891843c2e748cfd7b1b5bdd92ba720`。
- 纠错状态：`mode=retrieval`、`llm_enabled=false`、`auto_apply_default=false`、`degraded=false`、`term_count=11`、`suggestion_count=14`。
- 复盘状态：确定性规则 + 人工确认角色 + 分段证据，`llm_used=false`；`review_runs=1`、`review_items=21`。
- 策略未改：卡壳策略 A / `fixed_baseline`，Barge-in `r53_b_vad_confirm`，实时 ASR/VAD/TTS 未改；未下载新模型、未大规模重构、未执行 git reset/clean。
- SQLite：独立库 `PRAGMA integrity_check=ok`。
- 唯一代码改动：`EarWhisper/backend/offline_core.py` 的 `validate_recording` 兼容 recorder 写入的 16 位截断单元 SHA256 与旧 64 位完整值（修复 422 `audio_corrupt` 阻断）。

## 3. 核心验收数字

| 项目 | 结果 |
|---|---|
| 有效录音 | `ds_e268bbfd939d4c49`，276.82 s（4:37，比 5 分钟少 23.18 s；用户确认“按这个用”），16 kHz 单声道 16-bit，WAV SHA256 `504aafc2…ca64a` |
| 无效尝试保留 | `ds_4cc8e99153424bfe`（0 s disabled）、`ds_ea50f3c30ba54acb`（会话 296 s、WAV 0.74 s，点击“暂停”停止采集） |
| 真实离线任务 | 18 段 / 1039 字 / 语音 246,559 ms；rtf=0.7352（含启动），rtf_inference=0.3078，total_s=203.506，worker 自报峰值内存 3473.9 MB |
| 原始聚类 | 3 簇（spk_0 11 段 195,805 ms；spk_1 1 段 1,592 ms；spk_2 6 段 49,162 ms）；spk_1 人工判为学生碎片合并到 spk_0；s002 保留 `possible_mixed_speakers` |
| 角色确认 | spk_0=student/manual，spk_2=teacher/manual；合并后段级角色准确率 18/18=100% |
| 术语纠错 | 14 建议：7 accepted、1 rejected（你AD→FSMN-VAD）、6 suggested；接受/拒绝/撤销动作全部成功；raw_text 不变 |
| 问题识别 | TP=3、FP=1、FN=0；P=0.75、R=1.0、F1=0.8571（复合问句 q1 拆成 q1/q2） |
| 问答配对 | GT 轮级 3/3=100%；系统问题项级 4/4 有回答链接 |
| 追问识别 | GT 2/2=100% |
| 老师修改意见提取 | TP=1、FP=2、FN=3；P=0.3333、R=0.25、F1=0.2857（**不通过**） |
| 证据引用 | 条目 21/21、时间范围 22/22 合法（100%）；非 AI quote 原文命中 18/18；无依据事实生成=0 |
| 原声回听 | 浏览器逐按钮点击 22/22=100% 命中对应证据 WAV 范围 |
| 人工修订与撤销 | 14/14=100%（纠错 10 次 + 复盘 4 次）；待确认项改备注后界面无撤销按钮，API 撤销成功（F13） |
| CER（参考短稿口径） | raw 350/818=0.4279；术语纠错后 344/818=0.4205；含口播与参考稿差异及 T03 缺失，非最终双人回听 CER |
| DER | 未计算（缺少独立时间边界真值） |
| 导出 | `review_export_JSON.json` 77,814 B；`review_export_MD.md` 10,201 B |
| 浏览器 | 4 问题块、23 范围按钮；确认→撤销成功；刷新持久化；无 console/page error；截图 5 张 |

## 4. 当前阻断/失败项

1. **老师修改意见提取不通过**：仅命中第①条，漏②③④，误报开场句与结束语“修改后再发五”。
2. **界面风险**：点击“暂停”会停止采集（Console.jsx useEffect → stopCapture），导致第二次录制只有 0.74 s；本轮不修改队友模块，仅记录建议。
3. **待确认复盘项人工备注无 UI 撤销入口**：API undo 可用，已在浏览器验收中记录；建议补充界面入口。
4. **人工真值待复核**：当前 `HUMAN_GROUND_TRUTH_*.json/csv` 已标 `pending_two_participants_relisten_verification`，未经两位参与者独立回听，不伪造双人标注；T03 原始 ASR 缺少“代价”段需听检确认；提示音回采待确认。
5. **时长不足**：4:37 < 5 分钟，用户已接受；若正式验收必须 5–8 分钟，需另录一场。

## 5. 交付物索引

- 主报告：`EARWHISPER_DUAL_DEFENSE_E2E_ACCEPTANCE.md`（项目根）
- 本状态文档：`EarWhisper/docs/DUAL_DEFENSE_E2E_STATUS.md`
- 准备方案：`EarWhisper/docs/DUAL_DEFENSE_E2E_ACCEPTANCE_PREP.md`；`earwhisper-dual-defense/reports/PREPARATION_STATUS.md`
- 完整性报告：`earwhisper-dual-defense/reports/RECORDING_INTEGRITY_REPORT.md`、`INTEGRITY_DS_E268BBFD939D4C49.json`
- 模型运行报告/日志：`REAL_OFFLINE_MODEL_RUN_REPORT.md`、`OFFLINE_JOB_RESULT_DS_E268.json`、`OFFLINE_TRANSCRIPT_FULL_DS_E268.json`、`logs/service_8000_*.log`
- 人工真值/评测：`HUMAN_GROUND_TRUTH.json`、`HUMAN_GROUND_TRUTH_SEGMENTS.csv`、`HUMAN_GROUND_TRUTH_TURNS.csv`、`EVALUATION_METRICS.json`、`EVALUATION_METRICS.csv`、`EVALUATION_CER_BY_TURN.csv`
- 纠错/复盘导出：`CORRECTION_SUGGESTIONS_FINAL.json`、`REVIEW_FINAL_DS_E268.json`、`reports/exports/review_export_JSON.json`、`review_export_MD.md`
- 浏览器证据：`BROWSER_E2E_RESULT.json`、`PLAYBACK_ALL_RESULT.json`、`evidence/browser/01_review_workbench_full.png` … `05_reloaded_persisted.png`
- 失败案例：`KNOWN_FAILURES_AND_IMPROVEMENTS.md`
- 受控原始录音：`earwhisper-dual-defense/controlled/dual_human_r1/ds_e268bbfd939d4c49/`（只读、本地，未上传、未提交 Git）

## 6. 下一步（待技术负责人/项目负责人确认后执行）

1. 两位参与者回听 `recording.wav`，修订人工真值逐字稿与时间边界，确认 T03 缺失原因、提示音无污染，再更新 CER/DER 与最终验收结论；
2. 复盘规则负责人评估 F10 修复（枚举项拆解、过滤开场/结束句）；
3. 界面负责人修复“暂停”停止采集（F2）与待确认项撤销入口（F13）；
4. 如需满足 5–8 分钟，安排第二场 ≥5 分钟双人模拟答辩，重点覆盖无停顿交接与老师明确修改意见；本场数据保留不删除。