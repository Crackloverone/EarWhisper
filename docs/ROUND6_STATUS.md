# EarWhisper 2.0｜Round 6 状态文档

- 更新时间：2026-12-19
- 仓库：`D:\my-coding-projects\语音大作业\EarWhisper`
- 基线 HEAD：`3de1831`（未提交、未推送、未 reset/clean；原有未提交修改均保留）
- 默认 Barge-in 策略：`r53_b_vad_confirm`（未修改；`joint_c3`、`r51` 回滚保留；`/api/health` 默认 `source=default`）
- 结论状态：**R6A / R6B / R6C 实现、测试、评测、回归与报告已完成；未进入 Round 7。**

## 1. 工程基线与保护项

| 项目 | 状态 |
| --- | --- |
| 实时 VAD/ASR/TTS/对齐/卡壳状态机 | 未修改（`backend/session.py` 等未改动） |
| Round 5 原始录音、离线模型输出、历史人工修订 | 未覆盖、未修改 |
| 实时/离线 Python 环境隔离 | 保持：实时与单测 `.venv`（Python 3.13，含 pypinyin 0.55.0、jieba 0.42.1）；离线 `paraformer`（3.12）；浏览器脚本 `anaconda3` |
| 模型/依赖变更 | 无新增模型下载，无新增第三方依赖，无云端调用，无资料上传 |
| 数据迁移 | 仅新增 `CREATE TABLE IF NOT EXISTS`，不破坏旧库；无删表/改列 |
| 原始模型输出 | 任何建议均不写入 `raw_text`；接受建议只写入既有 `offline_segment_edits` |
| Speaker 归属 | 纠错不改 `speaker_cluster` / `role` |

## 2. 已完成能力

### R6A 项目术语库与候选召回
- 新增 `backend/correction.py`、`backend/offline_correction.py`：
  - 授权来源登记（`term_sources`，必须 `authorized: true`）与来源定位（`source_location`、`source_type`、`source_id`）。
  - 术语表（`project_terms`）：`term_id`、`term`、`normalized_term`、`pinyin`、`aliases`、`domain`、来源字段、`enabled`、时间戳；支持手工增删改/启停及从授权文本抽取候选术语。
  - 复用 `backend/aligner.py` 的 `pinyin_of`，不重写拼音引擎。
  - 候选来源：`dictionary_alias`、`dictionary_case`、`pinyin_exact`、`pinyin_near`、`shape_edit_distance`、`english_fuzzy`、`local_retrieval`。
  - 两字纯同音且无共同字直接跳过，避免“同音即纠错”；未校准 `confidence_score` 只作排序分，标注 `confidence_calibration_status=uncalibrated_ranking_only`。
  - 候选默认 `auto_apply_allowed=False`、`requires_manual_confirmation=True`。
- 建议输出字段：`suggestion_id`、`run_id`、`segment_id`、`original_span`、`proposed_span`、`start_char`、`end_char`、`candidate_sources`、`evidence_features`、`confidence_score`、`confidence_calibration_status`、`risk_flags`、`review_status`，附加术语/来源/风险标记。
- 真实可运行样例：
  - `信噪笔 → 信噪比`
  - `训练、集合测试集 → 训练集和测试集`

### R6B 本地检索与安全约束
- 纯本地轻量检索 `LocalBM25Index`（倒排词项 + BM25 + 拼音检索 + 字符 n-gram 证据），零新依赖，不引入向量数据库/嵌入模型。
- A–E 消融模式：`baseline` / `dictionary` / `pinyin` / `dict_pinyin` / `retrieval`（配置 `EARWHISPER_CORRECTION_MODE`，支持别名；非法值回退并标 `invalid_mode_fallback`）。
- 开关与降级：`EARWHISPER_CORRECTION_ENABLED`（0 可完整关闭）、`EARWHISPER_CORRECTION_LLM=0`（默认禁用，仅保留配置开关，本轮不调用 LLM）；无 pypinyin 时通过依赖检测关闭拼音分量并标 `pinyin_dependency_unavailable`。
- 约束规则：
  - 仅允许针对明确定位片段提出替换；整句补写、新增句级标点直接拒绝。
  - 跨替换边界保护否定词（没有/不/未/无/不能）、限定词（只/仅/至少/至多）、数字/日期/百分比/单位、疑问词、项目名/人名 domain。
  - 可能改变事实的替换可保留为候选但带 `protected_number_or_unit_change` / `protected_negation_change` 等 `risk_flags`，且 `auto_apply_allowed=False`，必须人工确认；绝不自动改写。
  - 禁止修改 speaker 归属，禁止覆盖 `raw_text`。

### R6C 人工确认、版本管理与工作台
- 新增表：`term_sources`、`project_terms`、`term_chunks`、`correction_suggestions`、`correction_actions`；删除会话时清理该会话建议/动作，保留全局术语库。
- 状态机：`suggested → accepted → rejected`，支持接受、拒绝、撤销接受、重复点击幂等、重复重跑去重、版本隔离（不同 run 独立）、重启/刷新持久化。
- 接受建议写入既有 `offline_segment_edits`，原始 ASR 文本保留；既有手工修改与新建议冲突时保护已有编辑，不静默覆盖。
- 导出三层文本：`raw_text`（原始模型文本）、`suggested_text`（系统建议预览）、`confirmed_text`/`text`（人工确认文本）；Markdown 表头同步区分。
- REST API：
  - `GET /api/correction/status`
  - `GET/POST/DELETE /api/terms` 及启停
  - `POST /api/offline/runs/{run_id}/suggestions`
  - `GET /api/offline/runs/{run_id}/suggestions`
  - `POST /api/offline/suggestions/{suggestion_id}/accept|reject|undo`
  - `/api/health` 增加 `correction` 可观察字段，`barge_policy` 仍为 `r53_b_vad_confirm`
- `TranscriptWorkbench.jsx`：新增“生成纠错建议”按钮、项目术语库面板（手工添加/启停/来源显示）。
- `TranscriptSegment.jsx`：建议卡片显示原始/建议文本、依据、来源术语、风险标记、未校准排序分、原声回听入口、接受/拒绝/撤销。
- `frontend/src/styles/transcript.css` 增加建议与术语库样式。

## 3. 实际修改文件

新增：
- `EarWhisper/backend/correction.py`
- `EarWhisper/backend/offline_correction.py`
- `EarWhisper/tests/test_correction_r6.py`
- `earwhisper-round6/`（数据集、评测/复现/E2E/浏览器脚本、结果、日志、截图、数据副本）

修改：
- `EarWhisper/backend/defense.py`
- `EarWhisper/backend/offline_manager.py`
- `EarWhisper/backend/offline_edit.py`
- `EarWhisper/backend/app.py`
- `EarWhisper/frontend/src/lib/api.js`
- `EarWhisper/frontend/src/components/TranscriptWorkbench.jsx`
- `EarWhisper/frontend/src/components/TranscriptSegment.jsx`
- `EarWhisper/frontend/src/styles/transcript.css`
- `EarWhisper/README.md`
- `EarWhisper/.env.example`

未修改：`backend/session.py`、实时 VAD/ASR/TTS 模型、`backend/aligner.py`、`backend/hotwords.py`、Round 5 原始数据与离线输出。

## 4. 测试与回归证据

| 回归项 | 结果 | 证据 |
| --- | --- | --- |
| 新增 Round 6 单测 | 11 passed | `tests/test_correction_r6.py` |
| Round 5 离线专项 | 12 passed | `earwhisper-round6/logs/pytest_offline.log` |
| 全量 pytest | **162 passed, 1 warning, 90.46s**（基线 151 + 11） | `earwhisper-round6/logs/pytest_full.log` |
| 前端构建 | 成功，1987 modules transformed，7.23s | `earwhisper-round6/logs/frontend_build.log` |
| 真实 Round5 转写副本 E2E | 9 段/7 术语/2 条准确建议；接受/幂等/撤销/拒绝/导出通过 | `earwhisper-round6/eval/e2e_real_round5_result.json`、`e2e_export.json`、`e2e_export.md` |
| Playwright 工作台回归 | 所有布尔检查 true，console/page errors 为空；刷新持久化、回听、术语 UI 通过 | `earwhisper-round6/eval/browser_result.json`、`eval/screenshots/` |
| Barge-in / `/api/health` | `barge_policy=r53_b_vad_confirm, source=default`；`joint_c3`/`r51` 回滚路径由既有策略测试覆盖 | `browser_result.json`、全量 pytest |
| 1800 秒 WS 压力测试 | 未重跑（本轮未修改实时链路、录音或队列） | — |

## 5. 评测结果摘要

- 评测口径：**纯文本算法级评测**（DEV 18 例、HOLDOUT 19 例），不是新 ASR 推理实验，也不是真人录音实验。
- 数据集 SHA256：
  - DEV：`2f8295254f1a85d5d43647dd9074180b521ffd55f3d7a6ec423cd24bedc558d5`
  - HOLDOUT（冻结后仅跑一次）：`614b3a35cb14e8a72760d142f7ba09f37dd85fb8bee8e8fcfea9fbbc26abe8a7`
- 指标分三层：`suggested_cer` 为全部系统候选预览（含受保护风险候选），`confirmed_cer_simulated_human` 为模拟人工只接受金标建议后的结果；**二者均不得冒充自动纠错 CER**。原始模型输出 CER 保持不变（DEV 0.038049，HOLDOUT 0.042312）。

| 集 | 模式 | 建议预览 CER | 模拟确认 CER | 召回 | P@1 | 无误原文误建议率 | 受保护自动修改率 | 保护保真 | 生成 mean/P95(ms) | 检索 mean(ms) | 峰值内存(KB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DEV | A baseline | 0.038049 | 0.038049 | 0 | 0 | 0 | 0 | 1.0 | 1.446/1.564 | 0 | 34.3 |
| DEV | B dictionary | 0.045020 | 0.038049 | 0 | 0 | 0 | 0 | 1.0 | 5.063/2.599 | 0 | 152.0 |
| DEV | C pinyin | 0.003704 | 0.0 | 1.0 | 0.888889 | 0 | 0 | 1.0 | 64.539/146.248 | 0 | 56.5 |
| DEV | D dict+pinyin | 0.006972 | 0.0 | 1.0 | 0.8 | 0 | 0 | 1.0 | 60.306/137.399 | 0 | 43.0 |
| DEV | E +retrieval | 0.006972 | 0.0 | 1.0 | 0.8 | 0 | 0 | 1.0 | 66.286/149.233 | 2.035 | 132.5 |
| HOLDOUT | A baseline | 0.042312 | 0.042312 | 0 | 0 | 0 | 0 | 1.0 | 1.457/1.980 | 0 | 35.3 |
| HOLDOUT | B dictionary | 0.048504 | 0.042312 | 0 | 0 | 0 | 0 | 1.0 | 6.960/2.965 | 0 | 151.5 |
| HOLDOUT | C pinyin | 0.003096 | 0.0 | 1.0 | 0.9 | 0 | 0 | 1.0 | 72.205/112.879 | 0 | 60.9 |
| HOLDOUT | D dict+pinyin | 0.006192 | 0.0 | 1.0 | 0.818182 | 0 | 0 | 1.0 | 72.457/115.703 | 0 | 45.4 |
| HOLDOUT | E +retrieval | 0.006192 | 0.0 | 1.0 | 0.818182 | 0 | 0 | 1.0 | 71.158/99.337 | 2.251 | 148.0 |

说明：
- 以上生成/检索耗时为启用 `tracemalloc` 的算法级测量；另有未启用 tracemalloc 的墙钟基准：HOLDOUT 19 例 ×10 repeats，E 模式生成 mean 12.215ms、P50 11.908ms、P95 23.641ms；检索建索引+查询 mean 0.601ms、P95 1.176ms（见 `perf_benchmark.json`）。
- B/D/E 建议预览 CER 略升来自两个受保护候选（`3组实验→三组实验`、`能省略→不能省略`，alias 来源）：它们可被展示但标记风险且 `auto_apply_allowed=False`，因此 `suggested_cer` 预览计入后上升，而所有模式 `protected_auto_modification_rate=0`、`protected_unflagged_change_count=0`、无误原文误建议率为 0、保护保真 1.0。
- 含检索证据候选率：仅 E=1.0；C/D=0。
- 真实 Round5 副本 E2E：只读复制 `job_98c3a06cafa1` 的 9 段文本与 `ds_r5_two_speaker_03/recording.wav`（1,979,298 字节）到独立 `e2e_data`，原始 `data/` 未改；只产生 2 条预期建议（`信噪笔→信噪比` score 0.7396、`训练、集合测试集→训练集和测试集` score 0.8429），均由 `pinyin_exact + local_retrieval` 支持；`generate_ms=785.044`、`total_ms=809.556`、峰值内存 178.2KB（含 tracemalloc 开销）；音频 API 返回 200 `audio/wav`。

## 6. 已知失败、限制与残余风险

1. **未验证真实 ASR / 真人录音 / 真实麦克风**：本轮没有重新跑新合成语音的 ASR 推理，也未采集真人录音；指标仅为文本算法级实验。
2. **`confirmed_cer_simulated_human=0.0` 不是自动纠错 CER**：依赖模拟人工接受金标建议；系统本身不自动应用任何候选。
3. **受保护词候选仍会被展示**：如数量/否定 alias 候选，需人工拒绝；这是 D/E P@1 低于 C 的直接原因，不应宣称自动纠错精度提升。
4. **历史 Barge-in 风险仍未解决**：`nv_halluc_two_late`、前缀重合打断延迟、真实声学验证缺失仍保留，不因本轮标记修复。
5. **无 pypinyin 降级**通过参数/依赖注入模拟测试，未在真正卸载依赖的环境中验证。
6. **可选 LLM 未启用、未评测**：`EARWHISPER_CORRECTION_LLM` 仅为开关说明，本轮保留纯检索方案，未证明 LLM 有收益。
7. **性能范围有限**：BM25/候选生成仅在小规模术语库与 61 秒样本上测试，未验证大规模术语库/超长音频；E2E 含 `tracemalloc` 开销，不能直接当生产延迟。
8. **检索证据不等于声学真值**：术语来源仅辅助排序与可解释性，候选仍需人工确认。

## 7. 回滚与降级

- 关闭本轮新增纠错能力：设置 `EARWHISPER_CORRECTION_ENABLED=0`（工作台不生成/不展示新建议；既有手工修订不受影响）。
- 降级到确定性方案：`EARWHISPER_CORRECTION_MODE=dictionary` 或 `baseline`；无 pypinyin 时自动关闭拼音分量并显式提示。
- 历史 Barge-in 回滚保持不变：`EARWHISPER_BARGE_POLICY=joint_c3` 或 `r51`。
- 新增表为增量建表；关闭功能无需删表或迁移，旧库兼容。

## 8. 复现命令（仓库根 `EarWhisper`）

```powershell
# 全量测试
.\.venv\Scripts\python.exe -X utf8 -m pytest tests -q -p no:cacheprovider

# 前端构建
cd frontend; npm run build; cd ..

# 文本消融评测（DEV / HOLDOUT；脚本要求显式传入输入输出路径）
.\.venv\Scripts\python.exe -X utf8 ..\earwhisper-round6\eval\evaluate_r6.py `
  --dataset ..\earwhisper-round6\eval\dataset_dev.json `
  --out-json ..\earwhisper-round6\eval\dev_ablation.json `
  --out-csv ..\earwhisper-round6\eval\dev_cases.csv
.\.venv\Scripts\python.exe -X utf8 ..\earwhisper-round6\eval\evaluate_r6.py `
  --dataset ..\earwhisper-round6\eval\dataset_holdout.json `
  --out-json ..\earwhisper-round6\eval\holdout_ablation.json `
  --out-csv ..\earwhisper-round6\eval\holdout_cases.csv

# 真实 Round5 转写副本 E2E
.\.venv\Scripts\python.exe -X utf8 ..\earwhisper-round6\eval\run_e2e_real_r5.py

# 浏览器工作台回归（需先启动 browser_server.py，详见脚本）
C:\ProgramData\anaconda3\python.exe ..\earwhisper-round6\eval\browser_workbench_r6.py
```

## 9. 阶段完成情况

| 阶段 | 状态 |
| --- | --- |
| R6-0 基线检查与状态文档 | 完成 |
| R6A 术语库与候选召回 | 完成 |
| R6B 本地检索与安全约束 | 完成 |
| R6C 人工确认/版本/工作台 | 完成 |
| 专项评测与 A–E 消融 | 完成 |
| 回归与构建 | 完成（162 passed / build 成功 / 浏览器回归通过） |
| 最终报告 `EARWHISPER_OPTIMIZATION_ROUND6.md` | 完成 |
| Round 7 | 未开始，等待正式任务书 |