# EarWhisper 2.0｜Round 8.1 第四阶段（真人 A/E 对照实验）状态

**更新日期**：2026-12-19 22:38（Asia/Shanghai）
**总体状态**：`PLAN_UPDATED_2_PARTICIPANTS_PENDING_CONSENT_AND_MANUAL_DEVICE_CHECK`（2 人计划 v1.1 已更新；**真人阶段未开始，未采集任何真人音频**）

## 关键状态

| 项目 | 状态 |
|---|---|
| 默认卡壳策略 | **A**（未修改；`default_unchanged=true`） |
| 实验候选 E | 仅显式 `EARWHISPER_STALL_POLICY=E` 启动；**未获批默认** |
| Barge-in 默认 | `r53_b_vad_confirm`（回滚 `joint_c3`/`r51` 保留） |
| Git HEAD / 工作区 | `3de18314deacd187d15bc325ba2433c822293c66`；工作区仍 63 项原有未提交状态；未 reset/clean/commit/push；未改核心代码/算法/模型；本轮仅更新 2 人计划文档 |
| 参与者计划 | **2 人已确认**：P01（项目负责人本人）A+S1 → E+S2；P02 E+S1 → A+S2；共 **4 轮**，每轮 3–5 分钟；两人轮流主试并互评；探索性小样本，不作显著性/泛化宣称 |
| 知情同意 | **0/2 已签署**：P01/P02 已确认参与（`recruited=true`），`consent_completed=false`；模板/状态更新为 **R8.1-HUMAN-v1.1**；`controlled/consent_records/` 为空 |
| 真人录音 / 自报 / 第二标注 / 金标 / 指标 | **全部 0**（`controlled/` 除 README 外无文件；`annotations/`、`metrics/` 为空） |
| 设备配置 | 输入=笔记本内置麦克风「麦克风阵列（英特尔智音）」；输出=耳机「Cirrus Logic High Definition Audio」；设备模式 `laptop_mic_headset_output` |
| 设备端点重核（22:38） | **端点已就绪**：系统与 Chromium 均识别耳机与内置麦克风；耳机为默认输出；**当前默认输入为 Headset Microphone，非内置麦克风**，采集前须在设置页显式改选内置「麦克风阵列」 |
| 人工设备检查 | **未完成**：耳机人工试听 Piper 耳语、真实房间 2 秒内置麦克风自检、系统音量 % 记录与锁定均待做 |
| A/E 服务健康重核（22:38） | 通过：A(:8010) policy=A、default_unchanged=true；E(:8011) policy=E；两者 Barge-in=`r53_b_vad_confirm`，真实 Zipformer ASR / Silero VAD / Piper TTS 就绪；核对用临时目录并已停止、删除；当前未运行 |
| 稿件 | S1/S2 SHA256 与配置一致（`134ddb5f…` / `741b8ba4…`）；未修改 |
| 受控目录 | 存在；`controlled/audio/policy_A|E/data` 为空；`controlled/consent_records/` 为空；仅 `controlled/README.md` |
| 真实模型链路（历史合成音频证据） | A 24/24、E 23/23 通过；回放 A/E、标注浏览器 15/15、指标规则夹具均通过（均为合成/规则夹具，非真人） |
| 全量 pytest / 前端构建（历史） | 191 passed, 1 warning（101.27s）；Vite 构建成功（8.87s）；本轮未改代码 |
| 是否建议 E 切换默认 | **否**（无真人对照证据；E 未获批） |
| 是否具备进入 Round 9 条件 | **否**（真人 A/E 实验未完成，需技术负责人审查） |

## 当前阻塞项（全部通过前禁止真人录音）

1. **知情同意 0/2**：P01、P02 均需签署并归档 `R8.1-HUMAN-v1.1` 同意书；P01 虽为负责人本人也必须签署；`consent_status_template.json` 更新并存入 `controlled/consent_records/`。
2. **耳机人工试听与音量**：端点已连接并被识别为默认输出，但需人工试听 Piper 中文耳语、记录系统输出音量 % 并锁定。
3. **内置麦克风显式选择 + 2 秒自检**：当前默认输入为 Headset Microphone；需在浏览器设置页将收音麦克风改选内置「麦克风阵列（英特尔智音）」、确认电平正常/不削波并记录设备名与结果。
4. **正式受控目录启动服务与导入稿件**：`controlled/audio/policy_A|E/data` 仍为空；负责人确认后启动正式 A/E 服务、重跑 preflight、导入 S1/S2 并登记 script_id。
5. 完成并签署 `protocol/PRE_COLLECTION_CHECKLIST_R8_1_HUMAN.md` 前，不得开启真实麦克风录制真人音频。

## 已完成的重要文件

- 主报告（准备阶段版，含 2 人修订说明）：`EARWHISPER_OPTIMIZATION_ROUND8_1_HUMAN.md`
- 2 人计划文档（v1.1）：
  - 协议：`protocol/EXPERIMENT_PROTOCOL_R8_1_HUMAN.md`（2 人、互评、偏差声明）
  - Runbook：`protocol/HUMAN_RUNBOOK_R8_1_HUMAN.md`（互为主试、自报/复核分开保存）
  - 固定配置：`protocol/experiment_config.json`（v2，P01/P02 与设备重核结果）
  - 清单：`protocol/PRE_COLLECTION_CHECKLIST_R8_1_HUMAN.md`（v1.1）
  - 同意模板/状态：`consent/CONSENT_TEMPLATE_R8_1_HUMAN.md`（v1.1）、`consent/consent_status_template.json`（P01/P02）
  - 登记：`participants/participant_register.csv`（P01/P02）
  - 标注说明：`annotations/README.md`（自报与第二标注分开、互评偏差）
  - 就绪摘要：`reports/PRE_COLLECTION_READINESS_R8_1_HUMAN.json`
  - 设备与服务重核：`reports/DEVICE_AND_SERVICE_RECHECK_R8_1_HUMAN.json`
- 历史证据保持：`logs/device_check/*`、`logs/flow_check/*`（全部为合成/规则夹具，非真人）
- 工具：`EarWhisper/tools/r8_1/*` 未修改（保留 Round 8.1 工具与测试）

## 下一步（待负责人确认后）

1. 两位参与者分别签署 `R8.1-HUMAN-v1.1`，归档原件并更新同意状态。
2. 浏览器设置：输入显式选择内置「麦克风阵列（英特尔智音）」；输出「耳机（Cirrus Logic）」；完成 2 秒自检、人工试听 Piper 耳语并记录锁定音量 %。
3. 启动正式 A/E 服务（`controlled/audio/policy_A|E/data`），重跑 preflight，导入 S1/S2 并登记 script_id。
4. 按固定顺序完成 4 轮：P01 A+S1、E+S2；P02 E+S1、A+S2（每轮 3–5 分钟）。每轮封存 WAV、校验、导出时间线；演讲者自报存 `controlled/raw_timelines/..._selfreport.json`，另一人复核金标另存 `annotations/..._gold_vN.json`；互为主试/互评偏差在报告中注明。
5. 指标按探索性 2 人小样本报告逐例与配对描述，不作统计显著性或泛化宣称；更新报告后交技术负责人审查是否切换 E 默认；在此之前不进入 Round 9。