# EarWhisper 2.0｜Round 7.2 状态文档

> 更新时间：2026-12-21  
> 当前状态：**技术负责人已原则通过工程稳定性验收，批准进入最终真人验收收尾；最新 8000 服务保持运行，录制页面 `http://127.0.0.1:8000/#/studio` 已验证可打开（`R72_RECORDING_PAGE_VERIFY.json`）；新一场两位真人参与者约 2–3 分钟双人模拟答辩待项目负责人和同学现场录制，录完后执行真实离线全流程、人工回听核对与报告更新。**  
> 主报告：`D:\my-coding-projects\语音大作业\EARWHISPER_ROUND7_2_FINAL_ACCEPTANCE.md`  
> 端到端验收：`D:\my-coding-projects\语音大作业\EARWHISPER_DUAL_DEFENSE_E2E_ACCEPTANCE.md`  
> 工作区：`D:\my-coding-projects\语音大作业\earwhisper-round7_2`

## 1. 已完成

- **规则评测计分修正**：`expected_total=23、TP=23、FP=0、FN=0、P/R/F1=1.0`；统一原子要求定义；`TP+FN==expected` 强制校验；旧 `R71_RULES_METRICS.json` 保留。
- **既有真人真值复核**：`ds_e268bbfd939d4c49` 的 WAV SHA256、3 个 GT 问题、4 条 GT 老师意见、段边界与 v1/v2 复盘引文桌面复核全部一致；因未获两位参与者独立回听，状态保持 `provisional_pending_two_participants_relisten`。
- **最新 8000 服务**：独立数据目录 `earwhisper-round7_2\data`（原始数据 82 文件副本；原始 `earwhisper-dual-defense\data` 未改）；`/api/health ok=true`；`/api/offline/capability available=true、fake_adapter=false、model_revision=earwhisper-r5-funasr1.2.6-cpu-57c83987035c`；`/api/review/status algorithm=deterministic_rules_v2_r7_1`。
- **录制前冻结**：`R72_RECORDING_SCRIPT.md`、`R72_REFERENCE_ANNOTATION.json`、`R72_CONSENT_AND_PROTOCOL.md`、`R72_FREEZE_CONFIG.json`。
- **合成双音色浏览器麦克风全链路（非真人）**：会话 `ds_de28f1c5f1a640b4`（162.816 s）；真实离线 `job_c2edce70ed81` / `run_b28139fb3b2e`；14 段、817 字；原始 2 簇；角色确认后段级准确率 13/14=92.86%，轮级 8/10=80%（原始簇 9/10=90%）；问题 TP=2 FP=0 FN=1（P=1.0 R=0.6667 F1=0.80），问答配对 1.0；老师意见 4/4（P/R/F1=1.0）；证据 17/17；浏览器回听 20/20；人工操作 8/8；无依据事实 0；任务端到端 wall 112.248 s；worker total_s 109.293 s（导入 41.164 + 加载 10.971 + 推理 57.031）；按完整录音 162.816 s 分母：worker RTF 0.6713（109.293/162.816）、端到端 wall RTF 0.6894（112.248/162.816）、纯推理 RTF 0.3503（57.031/162.816）；worker 峰值 3102.3 MB、服务 766.4 MB；复盘生成 0.044 s；导出 JSON 123,535 B / MD 9,843 B。
- **录音完整性缺陷修复**：
  - `Console.jsx`：答辩录音 active/recording 时，提词结束（`session.finished`）与 `finishSession` 不再停采集/停发帧，只停耳语并弹 summary；结束答辩先 flush 尾帧再 end；`DefenseEndModal` 时长按 `duration_ms/1000` 显示；
  - 回归：`ds_5f0d61bd55324613` summary 6.84 s 后继续录到 13.62 s（+6.78 s），PCM 守恒，弹窗 `00:14`；新增 4 条静态断言。
- **全量回归**：`pytest -q` 206 passed（98.81 s）；`npm run build` 成功；最新资源 `index-CmmN6DSm.js` / `index-DDopFnNn.js` / `index-D3Ep2E9q.css`；8000 首页已引用最新构建。
- **交付文档**：最终验收报告、端到端验收报告、状态文档、演示流程、技术架构、优化前后与限制、已知失败案例、录音完整性报告、性能/RTF 口径审计、人工回听核对表、真实失败案例记录模板、课堂演示数据、给专家工作清单。
- **RTF 口径审计**：`RTF 0.6713 = worker total_s 109.293 / 完整录音 162.816`；任务端到端 wall 112.248 秒对应 wall RTF 0.6894；纯推理 RTF 0.3503；已统一全部报告与 `R72_NEW_SESSION_METRICS.json` 的 `rtf_audit`，见 `reports/R72_PERFORMANCE_METRIC_AUDIT.md`。

## 2. 未完成 / 阻塞

- **唯一硬项：新一场两位真人参与者 2–3 分钟双人模拟答辩未录制**。本轮无真人参与者，未伪造、未用合成或旧录音替代。需项目负责人安排两位同意录音的参与者，按 `R72_RECORDING_SCRIPT.md` 通过 8000 服务实际录制，再执行 `R72_DEMO_FLOW.md` 第 5 节（完整性检查、真实离线、人工确认与评测）。
- 既有真人 GT 仍待两位参与者独立回听签字；真人 CER/DER 保持暂定，DER 未按独立时间边界计算。

## 3. 已知失败/限制

- 无停顿交接 `T04+T05` 被 VAD 合并为 `s004` 且被 CAM++ 聚到 `spk_0`；人工保留 `unknown` 后 Q2 漏检；
- 英文术语误识（`u net`、`power former`、`cam加加` 等），纠错仅覆盖 7 条建议；被拒绝术语建议不可直接撤销（409）；
- 合成测试指标（CER 11.69%、问题 F1 0.80、意见 F1 1.0、DER-like 0.2247 等）只代表该合成样例，不外推；
- 录制前冻结后修改了 `Console.jsx`（录音守卫/时长格式）、`tests/test_recording_continuity_r71.py` 与规则测试计分 `tests/test_review_r71.py`，并重建前端；后端复盘/聚类算法、队友实时提词策略/Barge-in/实时 ASR-VAD-TTS 未改；差异见 `R72_POST_ACCEPTANCE_STATE.json`。

## 4. 证据索引（均在 `earwhisper-round7_2`）

- `reports/R72_RULES_METRICS.json/.csv`
- `reports/R72_HUMAN_GT_REVIEW.json`、`R72_HUMAN_GT_REVIEW_EVIDENCE.md`
- `reports/R72_SERVICE_PREP.json`、`R72_FREEZE_CONFIG.json`、`R72_POST_ACCEPTANCE_STATE.json`
- `reports/R72_NEW_OFFLINE_JOB.json`、`R72_NEW_RAW_TRANSCRIPT.json`、`R72_NEW_SESSION_ACCEPTANCE.json`
- `reports/R72_NEW_REVIEW_GENERATE.json`、`R72_NEW_REVIEW_CASCADE_CHECK.json`、`R72_NEW_BROWSER_REVIEW.json`、`R72_NEW_REVIEW_EXPORT.json/.md`、`R72_BROWSER_EXPORT.json/.md`
- `reports/R72_NEW_SESSION_METRICS.json/.csv`（已修正重跑）
- `reports/R72_HUMAN_RECORDING_INTEGRITY.md`、`R72_DEMO_FLOW.md`、`R72_TECHNICAL_ARCHITECTURE.md`、`R72_BEFORE_AFTER_AND_LIMITATIONS.md`、`R72_KNOWN_FAILURES_AND_ACTIONS.md`、`R72_WORK_SUMMARY_FOR_EXPERTS.md`
- `evidence/synthetic_dual_voice/R72_SYNTHETIC_BROWSER_RECORDING.json`、`R72_SCRIPT_FINISH_CONTINUITY.json`、截图 `00…07*.png`
- `logs/pytest_r72.log`、`frontend_build_r72.log`、`run_offline_r72.log`、`mem_samples_r72.jsonl`

## 5. 下一步

1. 项目负责人安排两位真人参与者录制 2–3 分钟新双人模拟答辩；
2. 用 `scripts/check_recording_r72.py <SID>` 检查完整性；`scripts/run_offline_r72.py <SID>` 跑真实离线并另存 `R72_HUMAN_*`；
3. 两位参与者独立回听建立真值与评测 JSON/CSV，更新主报告与状态；
4. 真人验收关闭后再宣布结束本模块功能开发，进入课程答辩准备。