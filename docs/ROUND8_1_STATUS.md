# EarWhisper 2.0｜Round 8.1 状态文档

**更新时间**：2026-12-19　　**Git HEAD**：`3de18314deacd187d15bc325ba2433c822293c66`

## 一、总体状态

| 阶段 | 状态 | 说明 |
|---|---|---|
| 第一阶段：实验准备审计 | **已完成** | 已核对 R8 报告/状态/手册/标注规范/冻结清单、Git 未提交修改保护、真实 ASR/VAD/TTS/对齐/录音链路、A/E 独立会话、统一时间轴、现有测试脚本复用 |
| 第二阶段：真实音频测试工具 | **已完成** | 新增 `tools/r8_1/` 工具集 + 设置页麦克风自检；默认策略/阈值未改 |
| 第三阶段：无真人真实链路冒烟 | **已完成** | A/E 独立真实服务上使用合成 Piper TTS 音频走真实 ASR/VAD/对齐/策略/录音链路，A 24/24、E 23/23 检查通过 |
| 第四阶段：真人 A/E 对照实验 | **未执行（等待授权）** | 尚未收到用户确认参与者已招募、知情同意与采集准备完成；无真人录音/金标/指标 |
| 第五阶段：评测与决策 | **未进入真人评测** | 无真人指标；不申请将 E 切换为默认 |
| 第六阶段：交付 | **本轮交付已完成（至第三阶段）** | 见下方交付清单；未开发 Round 9 |

## 二、默认策略与保护状态

- 默认卡壳策略：**A**（`EARWHISPER_STALL_POLICY` 缺省/空值为 A；仅显式设置才启用 B–E；非法值回退 A）。
- Barge-in 默认：`r53_b_vad_confirm`，`joint_c3` / `r51` 回滚保留。
- E 候选策略：仅实验启动器显式进程环境变量选择；**未改默认、未改阈值、未获批准为默认**。
- 未执行 `git reset` / `git clean` / 自动 commit / push；未覆盖既有录音、转写、修订、复盘数据；未下载模型、未调用云端、未上传音频。

### 关键文件哈希

| 文件 | 状态 | sha256 |
|---|---|---|
| `backend/stall_policy.py` | 与 R8 冻结一致 | `91bfdf254f5a6f07b2b5074884cf60cdf6c6c1601201af5d127459becaacd242` |
| `backend/app.py` | 与 R8 冻结一致 | `e64c9b06238317ced792c35d656ad7f9f068cabd36ec2471d56cad0840d8fca6` |
| `backend/session.py` | 仅新增默认关闭的 `EARWHISPER_WS_EVENT_LOG` 事件采集 | `5478d0b519da92f946ed873a1525ccffe2e83d859322b78e434172f2b57cf6a8`（R8 为 `82e6e9b1…`） |

## 三、交付清单

| 交付物 | 路径 | 状态 |
|---|---|---|
| R8.1 主报告 | `EARWHISPER_OPTIMIZATION_ROUND8_1.md` | 完成 |
| 状态文档 | `EarWhisper/docs/ROUND8_1_STATUS.md` | 完成 |
| 测试工具与复现说明 | `EarWhisper/tools/r8_1/README.md` 及 `tools/r8_1/` 下脚本/HTML | 完成 |
| 实验配置与设备记录 | `earwhisper-round8_1/eval/experiment_config_and_device_record.json`、`experiment_config_A/E.json`、`preflight_A/E.json`、`logs/smoke_server_{A,E}/server_config.json` | 完成 |
| 匿名标注与指标脚本 | `tools/r8_1/annotation_r8_1.html`、`annotate_r8_1.py`、`metrics_r8_1.py`、`export_anonymized_r8_1.py` | 完成 |
| 真实模型链路冒烟证据 | `earwhisper-round8_1/eval/smoke_matrix_result.json`、`eval/smoke_{A,E}/`（result/timeline/integrity/ws events/synthetic TTS）、`eval/smoke_data/{A,E}/defense/<sid>/` | 完成（合成音频层） |
| 真人测试准备 | `earwhisper-round8_1/eval/CONSENT_TEMPLATE_R8_1.md`、`earwhisper-round8_1/human_data/README.md`（当前无录音） | 就绪待授权 |
| 全量 pytest 日志 | `earwhisper-round8_1/logs/pytest_full.log`（190 passed, 1 warning, 96.76s） | 完成 |
| 前端构建日志 | `earwhisper-round8_1/logs/frontend_build.log`（vite build 9.11s 成功） | 完成 |
| 浏览器工具检查 | `earwhisper-round8_1/eval/browser/browser_tools_result.json`（10/10，fake media fixture 仅测 UI） | 完成 |
| 已知失败/未测/风险 | 见主报告第 7 节 | 已记录 |

## 四、真实链路冒烟摘要（合成音频，非真人）

| 项目 | A | E |
|---|---|---|
| 检查通过数 | 24/24（含 `default_policy_unchanged`） | 23/23 |
| ASR 最终文本 | 各位老师好我是今天的答辩人 | 各位老师好我是今天的答辩人 |
| 对齐进度 | 0→13→35 | 0→13→37 |
| 耳语 | 1 次，cue 1，2.03s / decision 28ms | 1 次，cue 1，1.80s / decision 102ms |
| 策略诊断字段 | 无（默认结构保持） | `stall_policy=E` + 3 条 `stall_reasons` |
| 录音完整性 | 11140ms，零缺口/丢弃，样本守恒 | 11020ms，零缺口/丢弃，样本守恒 |
| 恢复取消旧提示 | resume→play_cancelled 20ms，无过期提示 | 同左 |

> 单轮合成冒烟只证明链路可用，不构成 A/E 优劣统计证据。

## 五、自动化结果

- 新增专项单测：`tests/test_r8_1_tools.py` → **5 passed**。
- 全量 pytest：**190 passed, 1 warning in 96.76s**（warning 为既有 Starlette httpx 弃用提示）。
- 前端构建：**成功**（`frontend/dist/` 已更新：index.html + 1 CSS + 2 JS；1988 modules transformed，9.11s，见构建日志）。
- Chromium 工具检查：10/10（真实后端页面 + fake media 麦克风 fixture + 离线标注页；无控制台/页面错误）。

## 六、已知限制与阻塞

1. **真人实验阻塞**：未获得用户关于参与者招募与知情同意的明确确认；不能录音、不能声称真人评测完成。
2. **可选模型缺失**：第二遍离线 Paraformer、3D-Speaker 声纹模型、bge 语义模型/`torch`、本地 LLM 本机不可用；真实冒烟仅覆盖基础实时链路（流式 ASR + VAD + Piper TTS + 对齐 + 录音）。
3. **合成素材局限**：清晰双句 TTS，无噪声/口音/插话/ASR 误识别/跳稿等真实复杂性；E 的说话人/历史保护未受压力测试。
4. **延迟口径**：20ms 帧粒度 WS 模拟取消，不等于真实浏览器声学停止延迟；墙钟与音频 offset 存在约 50–60ms 漂移，指标以音频 offset 为准。
5. **CPU/内存**：本机无 `psutil`，冒烟未自动采样；已提供 `tools/r8_1/sample_resources_r8_1.ps1` 供真人实验使用。

## 七、下一步

1. 等待技术负责人审核 Round 8.1 第一至第三阶段交付。
2. 等待用户明确确认参与者已招募、已取得知情同意并完成采集准备后，再按 `tools/r8_1/README.md` 执行第四阶段真人 A/E 对照。
3. 在获得真人 A/E 指标与人工审批前：**保持默认 A，不切换 E，不启动 Round 9**。