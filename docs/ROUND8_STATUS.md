# EarWhisper 2.0｜Round 8 状态文档

更新时间：2026-12-19（Asia/Shanghai）  
Git HEAD：`3de18314deacd187d15bc325ba2433c822293c66`（未 commit / push / reset / clean；保留既有未提交修改与 R4–R7 数据）  
默认策略：卡壳检测 **A 固定基线不变**；Barge-in 默认 **`r53_b_vad_confirm`** 不变（`joint_c3` / `r51` 回滚保留）。  
本轮未修改实时 ASR / VAD / TTS / 讲稿对齐 / 离线 Paraformer / CAM++ / R6 纠错 / R7 复盘的数据语义；未下载新模型、未调用云端 API、未上传私人音频；未开发 Round 9。

## 1. 阶段状态

| 阶段 | 状态 | 说明 |
|---|---|---|
| R8A 基线检查与场景评测集 | 已完成 | 核对 `backend/session.py`、`aligner`、VAD/讲稿进度/耳语状态机；建立 DEV/HOLDOUT 各 16 场景规则构造时间线（手工语义标签，非静音长度自动生成金标） |
| R8B 自适应卡壳候选 | 已完成（实验选项） | 新增 `backend/stall_policy.py`：A–E 预设、`PersonalPauseBaseline` 中位数+MAD/winsorize/冷启动/会话隔离、`StallFeatures`、`StallPolicyEvaluator` 输出 action/reasons/warnings/visual_feedback/diagnostics(leak_cost) |
| R8C 耳语决策优化 | 已完成（实验选项） | 触发前延迟观察/抑制/空闲状态、重复冷却与次数上限、恢复证据清旧提示、他人插话/跳段/重讲/ASR 无输出保护、非侵入式视觉反馈字段与漏提示代价记录；Barge-in 状态机默认不变 |
| R8D 对照与消融 | 已完成 | DEV 调参后冻结 HOLDOUT；A–E 各阶段指标、逐场景决策时间线、JSON/CSV、资源统计；全量回归、前端 build、Chromium+WS 场景测试 |
| 真人演讲测试 | **未完成** | 无获明确同意的真人参与者/录音/金标；已提交操作手册、标注规范与同意流程；未编造任何真人指标 |

## 2. 代码与数据清单

- 新增：`backend/stall_policy.py`（Round 8 自适应策略独立模块）
- 修改：`backend/session.py`（默认 A 不创建 evaluator、原逻辑零改变；仅 B–E 走新分支与诊断字段）
- 修改：`backend/app.py`（`/api/health.stall_policy`、`GET /api/stall/status`）
- 新增：`tests/test_stall_policy_r8.py`（14 项专项测试）
- 文档：`README.md`、`.env.example` 追加 Round 8 配置与回滚说明
- 证据：`earwhisper-round8/eval/`（数据集、评测脚本、JSON/CSV、冻结清单、浏览器结果、标注规范、真人手册、截图）
- 日志：`earwhisper-round8/logs/`（`pytest_full.log`、`frontend_build.log`、`browser_ws_r8.log`、`r8_browser_server.log`）
- 未触碰/未覆盖：现有录音、转写、人工修订、复盘数据、模型目录。

## 3. 配置与回滚说明

- 实验开关：`EARWHISPER_STALL_POLICY=A|B|C|D|E`，缺省/空值 = `A`；仅显式设置才启用 B–E。
- 预设：
  - `A`：现有固定静音阈值基线（默认，保持原行为）
  - `B`：个性化自然停顿自适应阈值（冷启动回退固定阈值）
  - `C`：B + 句末宽限/对齐置信度/近跳段/近重讲保护
  - `D`：C + 最近语速调整（有界，防抖）
  - `E`：D + 他人插话/持续讲话无进度/跳段低置信/重讲/提示后恢复保护（最终实验候选，未默认启用）
- 状态查看：`GET /api/stall/status`（含 `default_unchanged`、`experimental_switch`）与 `GET /api/health` 的 `stall_policy`。
- 非法环境变量：回退 `A`，`source=env_invalid_fallback`，并在 `requested_env` 记录原值。
- 回滚：删除 `EARWHISPER_STALL_POLICY` 或设为 `A` 即恢复原固定策略与事件结构；无需数据库迁移。
- 默认 A 路径未新增 evaluator，tick/whisper 原字段结构保持原样（`session_state` 仅新增向后兼容的 `stall_policy` 字段），Barge-in 默认策略保持原样（由 `tests/test_session.py`、`tests/test_api.py`、`tests/test_barge_r53_candidates.py` 与全量 pytest 回归验证）。

## 4. 实测与验证结果（2026-12-19）

| 项目 | 结果 | 日志/证据 |
|---|---|---|
| R8 专项单测 | 14 passed | `tests/test_stall_policy_r8.py` |
| 全量 pytest | **185 passed, 1 warning in 98.35s** | `earwhisper-round8/logs/pytest_full.log` |
| 前端构建 | `vite build` 成功，7.69s | `earwhisper-round8/logs/frontend_build.log` |
| 真实 Chromium + 真实 WS 场景 | **12/12 checks passed**（策略 E 显式开启；whisper 带 `stall_policy=E`/`stall_reasons`；恢复收到 resume 且无额外 whisper） | `earwhisper-round8/eval/browser_ws_result.json`、`screenshots/browser_ws_stall_r8.png` |
| Barge-in 默认检查 | `r53_b_vad_confirm` / source=default | `backend/session.py::barge_policy_info` |
| DEV 规则构造 16 场景（A → E） | A P/R/F1 .60/1.0/.75、FP 6；E 1.0/1.0/1.0、FP 0、FN 0；E 延迟 P50/P95 2.05/3.12s | `r8_dev_eval.json/.csv`、`r8_dev_decision_timeline.json` |
| HOLDOUT 规则构造 16 场景（冻结后单次运行，A → E） | A .60/1.0/.75、FP 6；E 1.0/1.0/1.0、FP 0、FN 0；E 延迟 P50/P95 2.04/3.078s；恢复取消延迟模拟 0.1s | `r8_holdout_eval.json/.csv`、`r8_freeze_manifest.json` |
| 资源 | evaluator E 微基准约 14.49 µs/call（2000 调用，CPU）；16 场景整轮仿真约 0.36s；tracemalloc 峰值 ~325KB（仅 Python 分配，不是生产 RSS） | `r8_holdout_eval.json` |

## 5. 评测口径与未验证项

- 本轮 A–E 数值全部来自**规则构造的 tick 级时间线（手工语义标签）**，不是真人录音，不是声学实验，也不是离线 Paraformer 真模型卡壳推理；不能宣称真人答辩效果。
- DEV 用于调参（句末自然停顿场景扩到 2.80s 后调整 end_grace 到 `max(0.60, min(1.25, base*0.60))`）；HOLDOUT 生成后记录 SHA256 并只运行一次，查看结果后未再修改规则/阈值（`stall_policy.py` SHA256 与冻结清单一致）。
- 待验证：获授权的真人小样本对照（不同语速/停顿习惯、真实忘词自报）、真实声学音频（合成/真人）端到端误提示与延迟、ASR/对齐误差在真实麦克风环境下的鲁棒性、长时运行 CPU/RSS。
- 未通过/风险：候选 E 在规则构造集上 P95 延迟比 A 慢约 1.0s（`2.04→3.078s`），慢语速/句末场景更保守；当前无真人证据，不能申请直接切换默认。
- 真人测试：**未完成**；操作手册/标注规范/同意流程见 `earwhisper-round8/eval/HUMAN_TEST_MANUAL_R8.md` 与 `ANNOTATION_SPEC_R8.md`。

## 6. 建议

- **不建议直接切换默认策略**：保留 `A` 默认与既有回滚能力；E 仅在显式 `EARWHISPER_STALL_POLICY=E` 下用于后续受控实验。
- 建议技术负责人评审本轮证据后，先批准并完成小规模真人对照验证（A vs E），再据真人误提示率、漏提示率与延迟综合收益决定是否申请默认切换或提供 UI 可选开关。
- **是否建议进入 Round 9：否**（本轮禁止提前开发；真人验证与本轮遗留项未完成前不进入下一轮）。