# EarWhisper 2.0｜Round 7 状态文档

- 更新时间：2026-12-19
- 仓库：`D:\my-coding-projects\语音大作业\EarWhisper`
- 基线 HEAD：`3de1831`（未提交、未推送、未 reset/clean；原有未提交修改均保留）
- 默认 Barge-in 策略：`r53_b_vad_confirm`（未修改；`joint_c3`、`r51` 回滚保留；`/api/health` 默认 `source=default`）
- 结论状态：**R7-0 / R7A / R7B / R7C / R7D 实现、评测、回归、浏览器验收与交付文档已完成；未进入 Round 8。**

## 1. 工程基线与保护项

| 项目 | 状态 |
| --- | --- |
| 实时 VAD/ASR/TTS/对齐/卡壳状态机、Barge-in | 未修改；`backend/session.py` 未改；`/api/health` 默认 `r53_b_vad_confirm, source=default` |
| Round 5 原始录音与离线模型输出、Round 6 历史人工修订 | 未覆盖；R7-0/浏览器使用独立只读复制副本 |
| 实时/离线 Python 环境隔离 | 保持：实时与单测 `.venv`（Python 3.13）；离线 `paraformer`（3.12.14，funasr 1.2.6 / torch 2.6.0，CPU 4 线程）；浏览器与 Playwright 使用 `anaconda3` |
| 模型/依赖变更 | 无新增模型下载、无新增第三方 Python/npm 依赖、无云端调用、无资料上传；LLM 未接入、未调用、未评测 |
| 数据迁移 | 仅增量 `CREATE TABLE IF NOT EXISTS` 新增 `review_runs` / `review_items` / `review_actions`；旧库启动自动补表、旧数据保留；删除会话时清理关联复盘数据 |
| 原始模型输出 | 复盘不改写 `raw_text`；人工确认文本写入独立 `confirmed_text`，证据原话 `quote_text` 保留 |
| 角色归属 | 仅 `role_source in ("manual","verified")` 才视为已确认；未确认角色保持匿名，不因文本含问号标注为老师 |

## 2. 已完成能力

### R7-0：真实离线 ASR 验证与受保护候选降噪
- 使用本地已授权真实 Paraformer（`fake_adapter=false`，非 fake 适配器）在 Round 5 合成录音副本 `ds_r5_two_speaker_03`（61.85s，双人合成语音）重新转写；明确标记 `voice_type=synthetic_speech_sapi_round5_two_speaker`、`is_human_recording=false`。
- 导入 5 条授权术语后仅生成 2 条建议：`信噪笔 → 信噪比`、`训练、集合测试集 → 训练集和测试集`，均带 `dictionary_alias + pinyin_exact + local_retrieval`、`risk_flags=["explicit_alias"]`、`risk_level=medium`、`default_collapsed=false`。
- 模拟人工仅接受这 2 条建议：原始 CER `0.020325` → 建议预览/人工确认后 CER `0.00813`；`raw_preserved_after_accept=true`。属于合成语音结果，不是真人指标，也不冒充自动纠错 CER。
- 风险分级 `classify_risk`：`protected_*`、`large_edit`、`sentence_level_edit_forbidden`、`protected_entity_requires_review` 判为高风险，默认 `default_collapsed=true`、`ui_section=risk_folded`、`requires_fact_change_confirmation=true`、`auto_apply_allowed=false`，给出 `fact_change_warning`；中风险（如 `explicit_alias`、`english_fuzzy_match`）不折叠；高风险候选不删除，仍在 API/DB 中。
- 接受高风险候选必须显式 `confirm_fact_change=true`，否则返回 HTTP 409 `fact_change_confirmation_required`；前端普通列表只展示非折叠候选，高风险进入可展开 `<details>`，确认前弹出事实变更提示。
- 文本算法级降噪对照（DEV 18 例 / HOLDOUT 19 例）：
  - DEV：全部 11 候选保留、初始展示 9、折叠 2 个高风险；召回 all/primary 均 1.0；P@1 all `0.8` / primary `1.0`；普通无错例误建议率 0；受保护例 2 个，高风险普通列表暴露率 `1.0 → 0.0`；未标记/自动允许/删除均为 0。
  - HOLDOUT：全部 12 候选保留、初始 10、折叠 2；召回 1.0；P@1 all `0.818182` / primary `1.0`；其余同上。**primary 视图 P@1 不能单独宣称整体 Precision 提升。**

### R7A / R7B：结构化问答、意见提取与证据验证
- 新增 `backend/review.py`（纯确定性规则）：
  - 角色门槛：未确认角色即使含问号也绝不标为老师提问，进入匿名/`pending_confirmation`。
  - 问答：老师连续多问/多段共享后续学生回答；一个问题合并多段学生回答；老师追问与父问题关联；学生漏答标 `unanswered_question` 并进入待确认；老师意见后学生回应；混说/时间重叠标 `speaker_overlap_possible` 并降级待确认。
  - 老师明确意见：`teacher_opinion`，`is_teacher_quote=true`，`task_category=teacher_explicit_requirement`，保留否定/数字/限定词；无明确意见时不编造，生成 `pending_confirmation`（`no_explicit_teacher_opinion`）。
  - AI 推导建议：独立 `ai_suggestion` 类型，`is_teacher_quote=false`、`ai_generated=true`、标注“AI 推导建议（非老师原话）”，只基于已确认老师意见或未答问题证据生成，无证据不生成。
  - 引用验证器：拒绝不存在 segment_id、空证据、缺 `source_audio_ranges`、越界或与分段真实范围不一致、老师原话但角色未确认、AI 冒充老师原话、pending 标老师原话。
- 新增 `backend/offline_review.py` 持久化与 API：
  - `generate_review` 使用输入指纹幂等复用；输入变化或 `force_rerun` 创建 `version_no+1`，不覆盖旧版本人工状态；记录耗时、峰值内存、验证结果。
  - `update_review_item` 支持确认/拒绝/备注/回答改配问题，动作记录到 `review_actions`，幂等；`undo_review_item` 撤销最近操作，幂等；重启后状态保持。
  - `export_review` 导出前再次验证证据，非法引用返回 422；JSON/Markdown 严格区分老师原话、AI 推导建议、待人工确认与证据分段/WAV 范围。

### R7C：本地智能总结与复盘
- 默认本地确定性规则（`deterministic_rules_v1`），结合人工确认角色、人工修订文本、已保存离线转写、术语/证据片段完成复盘；`/api/review/status` 明确 `llm_used=false`。未引入或调用 LLM。
- 无 LLM 依赖下可完成结构化复盘、待确认事项、AI 推导建议与导出。

### R7D：前端复盘工作台
- `ReviewPanel.jsx` 挂载到 `TranscriptWorkbench.jsx`：生成/重跑新版本、版本选择、免责声明、统计、原声播放器、问题与回答配对、老师明确修改要求、独立 AI 推导建议区（标“非老师原话”）、待确认事项、证据 WAV 范围回听、证据分段索引、确认/拒绝/撤销、修改备注、回答改配问题、JSON/Markdown 导出。
- 刷新与重启后人工状态保持；重跑新版本不覆盖旧版本人工确认；高风险候选折叠卡片在转写段内展示。
- REST API：`/api/review/status`、`/api/offline/runs/{run_id}/review`（POST/GET）、`/api/offline/runs/{run_id}/reviews`、`/api/review/runs/{review_run_id}`、`/api/review/runs/{review_run_id}/items/{item_id}`（PATCH）、`.../undo`、`.../export?format=json|md`；`/api/health` 增加 `review` 字段，`barge_policy` 仍默认 `r53_b_vad_confirm`。

## 3. 量化评测结果

### 3.1 R7-0 真实离线 ASR（合成语音，非真人）
| 指标 | 结果 |
| --- | --- |
| 样本 | `ds_r5_two_speaker_03` 只读副本，61.85s 双人合成语音 |
| 模型 | 本地 Paraformer-large zh + FSMN-VAD + CT-Transformer 标点 + CAM++（`fake_adapter=false`） |
| 任务 | `job_15dd183211f7` / `run_826458474b09`，状态 completed |
| 耗时 | 任务 wall `80.61s`；inference `35.616s`；RTF `1.2407` / 推理 RTF `0.5758`；峰值内存 `3355.4 MB` |
| 生成建议 | 2 条（均为预期待纠错，全部召回） |
| CER | raw `0.020325` → 建议预览 `0.00813` → 人工确认（接受两条）`0.00813` |
| 原始文本保护 | `raw_equals_model_output=true`、`raw_preserved_after_accept=true` |
| 候选生成耗时 | `generate_ms=593.492`，`total_ms=626.202`，峰值 `182.9 KB` |

### 3.2 R7A/B 复盘评测（规则构造文本 + 合成真实 ASR，无真人录音）
| 数据集 | 例数/通过 | 问题 P/R/F1 | QA 配对 | 追问准确率 | 漏答检测 | 意见 P/R/F1 | 证据有效 | 音频范围命中 | 角色错误 | 无依据事实 | 平均/最大耗时 | 峰值内存 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DEV（规则构造） | 5/5 | 1.0 (TP7) | 1.0 | 1.0 | 1.0 (1 例) | 1.0 (TP2) | 1.0 | 1.0 | 0 | 0 | 1.133 / 2.208 ms | 15.9 KB |
| HOLDOUT 整体 | 10 例 9 通过 | 1.0 (TP15) | 1.0 | 0.933333 | 1.0 (2 例) | 1.0 (TP3) | 1.0 | 1.0 | 0 | 0 | 1.342 / 2.149 ms | 16.7 KB |
| HOLDOUT 规则构造子集 | 9 例 8 通过 | 1.0 (TP12) | 1.0 | 0.916667 | 1.0 (2 例) | 1.0 (TP2) | 1.0 | 1.0 | 0 | 0 | 1.296 / 2.149 ms | 11.3 KB |
| HOLDOUT 合成真实 ASR 子集 | 1/1 | 1.0 (TP3) | 1.0 | 1.0 | — | 1.0 (TP1) | 1.0 | 1.0 | 0 | 0 | 1.754 ms | 16.7 KB |

- 数据集 SHA256：DEV `dc4dd1a8703357a917efc14540f5dbe0434da23388d58859da6255c5db02a82f`；HOLDOUT `80a56bb323c7865843c02608784f351b840397778ebaf6ee93c20c958f71d4fe`（冻结后仅运行一次；看到失败后未修改规则、未重跑）。
- `human_recording_metrics.available=false`：0 例真人录音，不编造真人指标；规则构造文本结果不代表真人答辩效果。

## 4. 测试与回归

- Round 7 单测：`tests/test_review_r7.py` **9 passed, 1 warning**（新增旧库迁移兼容测试；覆盖风险分级/折叠/409 事实确认、未确认角色门槛、多问/多答/追问/漏答、否定数字保护、AI 与老师原话分离、重叠风险、引用验证拒绝坏证据、幂等/版本隔离/确认/撤销/改配/重启持久化、导出与污染拒导、删除清理、REST、health、旧库迁移）。
- 专项回归子集：`test_correction_r6` + `test_pinyin_hotwords` + `test_offline` + Barge-in 相关 + `test_api` + `test_review_r7`，**68 passed, 1 warning**。
- 全量 pytest：**171 passed, 1 warning**（基线 151 → R6 162 → R7 171）。
- 前端构建：`npm run build` 成功；1988 modules transformed，built in 8.69s；产物 `dist/index.html`、`index-D3Ep2E9q.css`、`index-Dg44GIxv.js`、`index-BxsnRX0h.js`。
- 浏览器回归（Playwright Chromium + 真实构建 dist + 真实 FastAPI 路由 + R7-0 真实 ASR 副本）：
  - 复盘工作台：`ok: true`，25 项检查全部 true，`console_errors=[]`、`page_errors=[]`；覆盖生成、3 问/1 老师意见/1 AI 建议、AI 非老师原话与免责声明、证据段与时间戳、原声实际播放（`currentTime≈7.97s, paused=false, readyState=4`）、确认/修改备注/撤销、拒绝/撤销、回答改配、JSON/MD 导出、刷新持久化、重跑 v2 保留旧 v1 确认。
  - 高风险折叠 UI：`ok: true`，7 项检查全部 true，`console_errors=[]`、`page_errors=[]`；覆盖默认折叠、普通列表不显示高风险、展开后显示事实变更提示、点击接受先弹确认取消保持待确认、再次确认后接受、原文保留。
- `/api/health`：`barge_policy.name=r53_b_vad_confirm`、`source=default`、`review.enabled=true`、`review.llm_used=false`、`correction_mode=retrieval`。

## 5. 已知失败、限制与尚未验证

1. **HOLDOUT 唯一失败场景**：`hold_consecutive_teacher_questions` 第二问“第二个问题，你的评价指标有哪些？”被规则因 `^第二` 判为 `is_follow_up=true`，金标为 `false`。未用 HOLDOUT 调参；这是已知规则启发式边界失败。
2. **无真人录音**：R7-0 仅合成语音真实 ASR；DEV/HOLDOUT 为规则构造文本 + 1 个合成真实 ASR 场景；无真人答辩录音，真实多老师、真实重叠、真实漏答、真实口音/噪声条件未验证，不宣称真人效果。
3. **LLM 未接入未评测**：本轮使用确定性规则，`llm_used=false`；本地 LLM 重排/总结收益未知。
4. **规则边界风险**：问题/意见抽取依赖问号、疑问词、指令词和角色确认，自然语言复杂表达存在漏检/误判边界。
5. **历史风险未修复**：`nv_halluc_two_late`、前缀重合打断延迟、真实声学验证缺失不在本轮修复范围，不标记已修复。
6. 未进入 Round 8。

## 6. 证据路径（相对 `D:\my-coding-projects\语音大作业`）

- 报告：`EARWHISPER_OPTIMIZATION_ROUND7.md`
- 真实 ASR 验证：`earwhisper-round7/eval/validate_r7_0_asr.py`、`r7_0_asr_result.json`、`r7_0_export.json`、`r7_0_data/`、`r7_0_asr_run.log`
- 风险降噪：`earwhisper-round7/eval/evaluate_r7_0_risk.py`、`r7_0_risk_reduction.json`、`r7_0_risk_reduction_cases.csv`
- 复盘评测：`earwhisper-round7/eval/dataset_review_dev.json`、`dataset_review_holdout.json`、`evaluate_review_r7.py`、`review_dev_eval.json`、`review_dev_cases.csv`、`review_dev_details.json`、`review_holdout_eval.json`、`review_holdout_cases.csv`、`review_holdout_details.json`、`review_holdout_eval.log`
- 浏览器验收：`earwhisper-round7/eval/browser_workbench_r7.py`、`browser_server.py`、`browser_result.json`、`browser_risk_ui_r7.py`、`browser_risk_result.json`、`screenshots/review_workbench.png`、`review_ai_and_evidence.png`、`review_workbench_reloaded.png`、`risk_folded_ui.png`
- 测试与构建日志：`earwhisper-round7/logs/pytest_review_r7.log`、`pytest_r7_regression.log`、`pytest_full.log`、`frontend_build.log`、`browser_workbench_r7.log`、`browser_server.log`、`browser_server_risk.log`