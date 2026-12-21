# EarWhisper 2.0｜真人双人答辩录音与智能复盘端到端验收状态（R7.2 最终更新）

> 更新时间：2026-12-21  
> 当前状态：**技术负责人已原则通过工程稳定性验收，批准进入最终真人验收收尾；最新 8000 服务保持运行，录制页面 `http://127.0.0.1:8000/#/studio` 已验证可打开；真实离线全链路、浏览器复盘与导出已通过（在合成双音色浏览器麦克风会话上完成稳定性验证）；新一场“两位真人参与者”2–3 分钟双人模拟答辩待项目负责人和同学现场录制。**  
> 说明：Round 8.1 第一轮验收原文已归档为 `DUAL_DEFENSE_E2E_STATUS_R8_1.md`，其“老师意见 F1=0.2857、暂停停采集、待确认无 UI 撤销”等历史结论已被 R7.1/R7.2 更新，不删除历史记录。  
> 主报告：`D:\my-coding-projects\语音大作业\EARWHISPER_ROUND7_2_FINAL_ACCEPTANCE.md`  
> 端到端验收：`D:\my-coding-projects\语音大作业\EARWHISPER_DUAL_DEFENSE_E2E_ACCEPTANCE.md`  
> 状态文档：`EarWhisper/docs/ROUND7_2_STATUS.md`

## 1. 阶段结论

- **既有双人答辩真人数据**：`ds_e268bbfd939d4c49`（276.82 秒 / 4:37）完整保留；R7.1 重跑 `run_47a651310b96` / `rev_ab7c4c72e18e4a`：老师修改意见 4/4（P/R/F1=1.0，较 R8.1 v1 F1=0.2857 修复）；3 个 GT 问题（q1 复合含 2 子问题、q2/q3 追问）；证据 22/22 有效；R7.2 桌面复核 4 项全部通过；因未由两位参与者独立回听，指标保持 `provisional_pending_two_participants_relisten`。
- **本轮新增合成双音色浏览器麦克风测试（非真人）**：会话 `ds_de28f1c5f1a640b4`，162.816 秒；真实离线 Paraformer/FSMN-VAD/CT-Punc/CAM++（`fake_adapter=false`）任务 `job_c2edce70ed81` / `run_b28139fb3b2e`；14 段 / 817 字；原始 2 簇；人工角色确认后段级准确率 13/14=92.86%，轮级 8/10=80%（原始簇 9/10=90%）；问题 TP=2 FP=0 FN=1（P=1.0 R=0.6667 F1=0.80），问答配对 2/2=1.0，子问题召回 1.0；老师意见 4/4（P/R/F1=1.0，含否定要求）；证据 17/17；浏览器回听 20/20；人工操作 8/8；无依据事实 0；任务 wall 112.248 秒；worker total_s 109.293 秒；按完整录音 162.816 秒分母：worker RTF 0.6713（109.293/162.816）、端到端 wall RTF 0.6894（112.248/162.816）、纯推理 RTF 0.3503（57.031/162.816）；worker 峰值 3102.3 MB，服务 766.4 MB；导出 JSON 123,535 B / MD 9,843 B。
- **录音完整性/连续性**：合成测试会话 162.816 秒、PCM 2,605,056 样本守恒、missing/gaps/duplicates=0、manifest completed、WAV SHA256 `f2cf5cec…7a06`；暂停提词 108.896–118.043 秒（9.148 秒）前后徽章保持 `● 录音中`；提词结束连续性回归 `ds_5f0d61bd55324613` summary 6.84 秒后继续录到 13.62 秒、弹窗 `00:14`；修复 `Console.jsx` 提词结束/结束提词误停录音和 `duration_ms` 显示错误，新增 4 条静态回归断言。
- **回归/构建**：`pytest -q` 206 passed（98.81 秒）；`npm run build` 成功（`index-CmmN6DSm.js` / `index-DDopFnNn.js` / `index-D3Ep2E9q.css`）；8000 首页已引用最新构建。
- **服务**：`http://127.0.0.1:8000`，独立数据目录 `earwhisper-round7_2\data`；`/api/health ok=true`；`/api/offline/capability available=true、fake_adapter=false、model_revision=earwhisper-r5-funasr1.2.6-cpu-57c83987035c`；`/api/review/status deterministic_rules_v2_r7_1`。原始 `earwhisper-dual-defense\data` 未改（`sessions.db` SHA256 `cd51a0fe…e797` 与冻结一致）。

## 2. 主要未完成项 / 阻断

1. **新一场两位真人参与者 2–3 分钟双人模拟答辩未录制**：本轮无真人参与者，不伪造、不用合成或旧录音替代；已准备 `R72_RECORDING_SCRIPT.md`、`R72_REFERENCE_ANNOTATION.json`、`R72_CONSENT_AND_PROTOCOL.md`，需项目负责人安排两位同意录音的参与者现场通过 8000 服务录制，再执行 `R72_DEMO_FLOW.md` 第 5 节（`check_recording_r72.py` → `run_offline_r72.py` → 人工确认 → 评测）。
2. 既有真人真值仍待两位参与者独立回听签字；真人 CER/DER 仍为暂定，DER 未按独立时间边界计算。
3. 合成测试已知失败：无停顿交接 `T04+T05` 被 VAD 合并为 `s004` 且被 CAM++ 聚到 `spk_0`，人工保留 `unknown` 后 Q2 漏检；英文术语被 ASR 误识（`u net`、`power former`、`cam加加` 等），纠错仅覆盖部分建议；被拒绝的术语建议不支持直接撤销（`POST /undo` 409）。
4. 录制前冻结后仅修改 `Console.jsx`（录音守卫/时长格式）、`tests/test_recording_continuity_r71.py`、规则测试计分 `tests/test_review_r71.py` 并重建前端；后端复盘/聚类算法、队友实时提词策略/Barge-in/实时 ASR-VAD-TTS 未改；差异记录于 `R72_POST_ACCEPTANCE_STATE.json`。

## 3. 核心交付索引

- 最终验收报告：`D:\my-coding-projects\语音大作业\EARWHISPER_ROUND7_2_FINAL_ACCEPTANCE.md`
- 端到端验收报告：`D:\my-coding-projects\语音大作业\EARWHISPER_DUAL_DEFENSE_E2E_ACCEPTANCE.md`
- 本轮工作清单（给专家）：`earwhisper-round7_2\reports\R72_WORK_SUMMARY_FOR_EXPERTS.md`
- 演示流程：`earwhisper-round7_2\reports\R72_DEMO_FLOW.md`
- 技术架构：`earwhisper-round7_2\reports\R72_TECHNICAL_ARCHITECTURE.md`
- 优化前后与限制：`earwhisper-round7_2\reports\R72_BEFORE_AFTER_AND_LIMITATIONS.md`
- 失败案例：`earwhisper-round7_2\reports\R72_KNOWN_FAILURES_AND_ACTIONS.md`
- 录音完整性：`earwhisper-round7_2\reports\R72_HUMAN_RECORDING_INTEGRITY.md`
- 规则评测：`earwhisper-round7_2\reports\R72_RULES_METRICS.json/.csv`
- 真人 GT 复核：`earwhisper-round7_2\reports\R72_HUMAN_GT_REVIEW.json`、`R72_HUMAN_GT_REVIEW_EVIDENCE.md`
- 服务/冻结/修复后状态：`R72_SERVICE_PREP.json`、`R72_FREEZE_CONFIG.json`、`R72_POST_ACCEPTANCE_STATE.json`
- 新合成会话离线/验收/复盘/导出：`R72_NEW_*`、`R72_BROWSER_EXPORT.*`、`R72_NEW_SESSION_METRICS.json/.csv`
- 合成录音/连续性证据：`earwhisper-round7_2\evidence\synthetic_dual_voice\R72_SYNTHETIC_BROWSER_RECORDING.json`、`R72_SCRIPT_FINISH_CONTINUITY.json`、截图 `00…07*.png`
- 人工回听核对表：`earwhisper-round7_2\reports\R72_HUMAN_RELISTEN_CHECKLIST.md`
- 真实失败记录模板：`earwhisper-round7_2\reports\R72_REAL_FAILURE_LOG.md`
- 课堂演示数据：`earwhisper-round7_2\reports\R72_CLASSROOM_DEMO_DATA.md`
- RTF 口径核对：`earwhisper-round7_2\reports\R72_PERFORMANCE_METRIC_AUDIT.md`
- 录制页面地址验证：`earwhisper-round7_2\reports\R72_RECORDING_PAGE_VERIFY.json`
- 全量日志：`earwhisper-round7_2\logs\pytest_r72.log`、`frontend_build_r72.log`、`run_offline_r72.log`、`mem_samples_r72.jsonl`
- 历史：`EARWHISPER_DUAL_DEFENSE_E2E_ACCEPTANCE_R8_1.md`、`EarWhisper/docs/DUAL_DEFENSE_E2E_STATUS_R8_1.md`

## 4. 下一步

1. 项目负责人安排两位真人参与者录制 2–3 分钟新双人模拟答辩；
2. 执行录音完整性检查、真实离线模型、人工角色确认、术语纠错、复盘回听与导出；
3. 两位参与者独立回听建立人工真值与评测 JSON/CSV，更新指标状态；
4. 完成真实新样本验收后，结束本模块功能开发，进入课程答辩准备。