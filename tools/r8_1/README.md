# Round 8.1 真实音频测试工具与复现说明

范围：**A/E 真人语音对照实验准备 + 真实模型链路冒烟**。默认卡壳策略仍为 **A**，Barge-in 默认仍为
`r53_b_vad_confirm`，E 仅作为实验选项；不修改离线 ASR/纠错/复盘数据语义；不下载模型、不调用云端、不上传音频。

> **重要**：第四阶段（真人录音/A-E 对照）**尚未采集任何真人数据**。只有在项目负责人书面确认参与者已招募、已取得知情同意并完成采集前检查后，才可按正式目录 `earwhisper-round8/r8_1_human_eval/` 的 `protocol/HUMAN_RUNBOOK_R8_1_HUMAN.md` 开展真人测试（下方旧示例路径 `earwhisper-round8_1/human_data` 仅为第一至第三阶段流程参考，第四阶段正式数据必须放 `r8_1_human_eval/controlled/`）。
>
> **第四阶段新增工具（2026-12-19）**：
> - `replay_audio_r8_1.py`：任务 G 同一固定 WAV 的 A/E 真实链路只读回放（原文件 SHA256 校验、非交互、单独报告）；
> - `import_human_scripts_r8_1.py`：将正式对照稿 S1/S2 导入实验服务并生成 script_id 清单；
> - `flow_check_annotation_r8_1_human.py`：Chromium 实际载入合成 WAV 的标注工具流程检查；
> - `annotation_r8_1.html` / `annotate_r8_1.py` / `r8_1_common.py` 扩展：`simulated_stall/emphasis_pause/thinking_pause`、每事件 `event_type/self_report/participant_id/session_id/annotator/gold_version`、自然/模拟忘词分层与 `--sanitize` 脱敏输出、按参与者配对汇总。

## 0. 文件一览

| 文件 | 作用 |
|---|---|
| `experiment_server_r8_1.py` | 启动 A/E 独立实验进程（显式环境变量、独立端口/数据目录、默认 `script` LLM、自动写 `server_config.json`） |
| `preflight_r8_1.py` | 实验前设备与配置检查：真实 ASR/VAD/TTS、策略 A/E、Barge-in 默认、TTS 预览、数据目录可写、可选录音校验 |
| `run_smoke_matrix_r8_1.py` | 依次启动 A/E 服务、执行设备检查与合成音频真实链路冒烟、自动停止服务 |
| `smoke_real_chain_r8_1.py` | 合成 TTS 音频经真实 ASR/VAD/对齐/策略/录音/WS 链路冒烟（禁止 DummyEngine） |
| `verify_recording_r8_1.py` | 原始录音只读完整性验证（manifest、分片 sha256/连续性、WAV 参数与帧数、缺口/丢弃/写错误） |
| `export_timeline_r8_1.py` | 导出统一时间线 JSON/CSV（音频 offset、ASR、对齐、策略决策、播放、resume 事件） |
| `annotate_r8_1.py` | 演讲者事后自报 / 第二标注者人工标注 CLI（与 HTML 工具共用 JSON 格式） |
| `annotation_r8_1.html` | 离线标注工具：盲标模式隐藏系统提示；保存自报后才进入第二标注者复核并显示系统提示 |
| `metrics_r8_1.py` | A/E 指标计算（P/R/F1、误提示率、漏检率、延迟 P50/P95、恢复取消延迟、重复提示、每分钟错误打扰、鲁棒性） |
| `export_anonymized_r8_1.py` | 本地匿名化导出：移除直接标识符、默认剥离转写/备注与原始音频，输出 zip + sha256 清单 |
| `sample_resources_r8_1.ps1` | Windows 本地资源采样（python 进程 CPU%/工作集/私有内存 CSV + summary） |
| `browser_check_r8_1.py` | Chromium 检查：设置页麦克风自检（fake media fixture）与离线标注页 |
| `r8_1_common.py` | 公共库：录音校验、时间线归并、标注校验、分层指标口径、脱敏与匿名化 |
| `replay_audio_r8_1.py` | 任务 G 固定音频只读回放对照（真实 ASR/VAD/对齐/策略，不创建录音、不模拟用户交互） |
| `import_human_scripts_r8_1.py` | 导入正式实验稿件 S1/S2 并校验返回 script_id（每套策略数据目录各自导入） |
| `flow_check_annotation_r8_1_human.py` | Playwright Chromium 标注工具流程检查（载入合成 WAV + 新 schema 保存/校验） |

## 1. 环境与降级说明

- 实时/单测 Python：`D:\my-coding-projects\语音大作业\EarWhisper\.venv\Scripts\python.exe`（Windows PowerShell）。
- 模型目录：脚本优先复用 ASCII 兼容路径 `D:\my-coding-projects\earwhisper-models`（自动查找），也可 `--models-dir` 指定。
- 本机已核实的真实模型：流式 Zipformer ASR `zipformer-zh-14M`、Silero VAD、Piper 本地神经 TTS（`xiaoya`）、
  拼音/热词对齐能力、`SessionRecorder` 录音链路。
- 本机**缺失/未启用**（脚本只记录 warning，不下载）：第二遍离线 Paraformer、3D-Speaker 声纹门控模型、
  `bge-small-zh-v1.5` 语义兜底（同时缺 `torch`）、本地 LLM。实验记录必须保留这些降级说明，不能把基础链路结果
  说成完整声纹门控/语义链路结果。

## 2. A/E 实验策略切换与回滚

**原则**：不改源码默认值，不改 `.env` 默认；用独立进程环境变量显式选择，并让 A/E 使用各自独立的数据目录与端口。

在 `EarWhisper` 目录下：

```powershell
# 实验组 A（固定基线）：独立端口 8010，独立数据目录
.\.venv\Scripts\python.exe -X utf8 tools\r8_1\experiment_server_r8_1.py `
  --policy A --port 8010 `
  --data-dir ..\earwhisper-round8_1\human_data\policy_A\data `
  --log-dir  ..\earwhisper-round8_1\human_data\policy_A\logs

# 实验组 E（候选）：另开一个终端，独立端口 8011，独立数据目录
.\.venv\Scripts\python.exe -X utf8 tools\r8_1\experiment_server_r8_1.py `
  --policy E --port 8011 `
  --data-dir ..\earwhisper-round8_1\human_data\policy_E\data `
  --log-dir  ..\earwhisper-round8_1\human_data\policy_E\logs
```

启动器行为：
- 固定 `EARWHISPER_STALL_POLICY=A|E`、`EARWHISPER_BARGE_POLICY=r53_b_vad_confirm`、`EAR_LLM_MODE=script`、
  `EAR_LLM_PREWARM=0`，默认开启 `EARWHISPER_WS_EVENT_LOG=1`（只写本地会话目录，可 `--no-ws-event-log` 关闭）；
- 服务就绪后写入 `log-dir\server_config.json`（实际生效策略、Barge-in、模型状态、命令、数据目录）；若实际策略与预期不符会停止服务；
- **回滚/恢复默认**：停止实验进程即可；正常启动（不设 `EARWHISPER_STALL_POLICY`）仍是默认 A；
  `EARWHISPER_BARGE_POLICY` 不设置时仍是 `r53_b_vad_confirm`；回滚 Barge-in 仍可用 `joint_c3` / `r51`。
- 不授权默认 E：A/E 对照与人工审批完成前，不得把 `EARWHISPER_STALL_POLICY=E` 写入 `.env` 或源码默认值。

## 3. 实验前设备检查

1. 启动实验服务后运行预检（A/E 各一次）：

```powershell
.\.venv\Scripts\python.exe -X utf8 tools\r8_1\preflight_r8_1.py `
  --server http://127.0.0.1:8010 --expect-policy A `
  --data-dir ..\earwhisper-round8_1\human_data\policy_A\data `
  --out ..\earwhisper-round8_1\human_data\policy_A\logs\device_check_A.json
```

2. 在浏览器打开实验服务页面，进入「设置 → 麦克风与耳机路由」：
   - 选择本次实验使用的麦克风与耳机；
   - 点击「**测试麦克风（2 秒，不保存）**」，确认显示「麦克风正常」且电平合理（不削波、不无声）；
   - 该测试仅在浏览器内计算 RMS/峰值，不保存也不上传音频。
3. 采集环境记录：设备型号/耳机、浏览器版本、屏幕分辨率、房间噪声主观描述、网络不涉及（全本地）。
4. 可选资源采样（另开终端）：

```powershell
powershell -ExecutionPolicy Bypass -File tools\r8_1\sample_resources_r8_1.ps1 `
  -ProcessName python -DurationSec 300 -OutFile ..\earwhisper-round8_1\human_data\policy_A\logs\resource_A.csv
```

## 4. 真人 A/E 对照实验 SOP（须先获授权）

前置条件（缺一不可，未满足时不要录音）：
- 用户明确确认参与者已招募、成年、取得书面/可核验知情同意；按 `CONSENT_TEMPLATE_R8_1.md` 单独保存在本机授权目录；
- 每位参与者分配匿名编号（`p01`, `p02`, ...），同意书与匿名录音分目录保存；
- 建议 3–5 位参与者，每人分别完成 A/E 两段 3–5 分钟演讲；A/E 顺序随机或交替平衡，控制稿件、设备、环境一致；
- 每场开始前完成预检、清空/隔离输出目录，确认 `server_config.json` 中策略正确。

单场流程：
1. 启动对应策略服务（A 或 E），按第 3 节预检；打开浏览器 `http://127.0.0.1:<port>/#/studio?sample=sample-defense`。
2. 页面「答辩会话」区域：勾选「我已获得答辩场所录音授权」→ 勾选「开启全程录音」→ 点击「开始答辩」。
3. 参与者按同一稿件完成 3–5 分钟演讲；期间不要人为提示或干预（除非安全/设备故障需记录）。
4. 结束后点击完成/停止，等待 `defense_state.ended`，确认 `recording_status=completed`。
5. 立刻停止服务，记录 `server_config.json`；从实验数据目录复制/记录 `session_id`（不要改名覆盖录音）。
6. 运行完整性校验与时间线导出：

```powershell
.\.venv\Scripts\python.exe -X utf8 tools\r8_1\verify_recording_r8_1.py `
  --data-dir ..\earwhisper-round8_1\human_data\policy_A\data --session-id <sid> `
  --out ..\earwhisper-round8_1\human_data\policy_A\logs\integrity_<sid>.json

.\.venv\Scripts\python.exe -X utf8 tools\r8_1\export_timeline_r8_1.py `
  --data-dir ..\earwhisper-round8_1\human_data\policy_A\data --session-id <sid> `
  --out ..\earwhisper-round8_1\human_data\policy_A\exports\timeline_<sid>.json
```

### 4.1 演讲者事后自报（盲标）
- 打开 `tools/r8_1/annotation_r8_1.html`（可在 Chromium/Edge 本地打开），只加载**原始录音**与空白草稿，**不要加载系统时间线**；
- 演讲者回放原声，标记正常换气/强调停顿/思考/真正忘词/句中卡壳/句末卡壳/被他人插话/重复/跳稿/ASR 异常等区间；
- `true_stall` 必须 `should_prompt=true` 并给出语义依据与允许提示窗口；`normal_pause` 等必须 `should_prompt=false`；
- 点击「保存自报并进入第二标注者复核」生成含 `speaker_self_report` 的 JSON；
- 标注纪律：不得把“静音超过 2 秒”直接当金标，不得根据系统是否提示反推真实标签。

### 4.2 第二标注者复核与金标冻结
- 由第二标注者（`annotator=a01`）在复核模式加载 timeline JSON（可见系统提示），独立核验语义、边界与允许窗口；
- 递增 `gold_version`，保存最终标注；有争议的场次保留逐例说明；
- 保存后不再修改金标；如需修订必须递增版本并记录原因，不能覆盖原版本。

### 4.3 指标计算

```powershell
.\.venv\Scripts\python.exe -X utf8 tools\r8_1\metrics_r8_1.py `
  --annotations ..\earwhisper-round8_1\human_data\annotations `
  --timelines   ..\earwhisper-round8_1\human_data\exports `
  --out ..\earwhisper-round8_1\human_data\metrics_human_A_E.json `
  --csv ..\earwhisper-round8_1\human_data\metrics_human_A_E.csv
```

口径（脚本输出内亦写明）：
- TP=落在 `true_stall` 允许提示窗口内的首个提示；窗口外提示、正常停顿上的提示、未匹配提示计 FP；
- 没有窗口内提示的 `true_stall` 计 FN（漏检率 = FN / true_stall 总数）；**漏检不进入延迟 P50/P95 分布**；
- 触发延迟 = 首个窗口内提示的实际出声时间（`play_started`，缺省退回 `whisper` 下发）− 人工 `stall_onset_s`；
- 恢复取消延迟 = `resume` 到 `play_cancelled`/`whisper_cancel` 的音频时间轴差（或同源墙钟差）；
- 正常停顿误提示率 = 至少出现 1 次提示的非提示事件数 / 非提示事件总数；
- 每分钟错误打扰次数 = FP 总数 / 会话总分钟数；
- 重复提示率 = 重复提示数 / 总提示数；
- 按 `dataset_type` 分层输出，真人、合成、规则数据**绝不混合成一个总体准确率**；真人记录校验 `consent_confirmed=true` 与人工/自报来源。

### 4.4 匿名化导出（仅本地）

```powershell
.\.venv\Scripts\python.exe -X utf8 tools\r8_1\export_anonymized_r8_1.py `
  --annotation ..\earwhisper-round8_1\human_data\annotations\annotation_p01_s01_A.json `
  --timeline ..\earwhisper-round8_1\human_data\policy_A\exports\timeline_<sid>.json `
  --out-dir ..\earwhisper-round8_1\human_data\exports\anon `
  --names "参与者姓名" "标注者姓名"
```
默认不打包原始音频、剥离转写原文/提示文本/自由备注，仅保留时间、标签、策略事件与哈希；只有显式 `--include-audio --audio-path ...`
才会把语音放入 zip（仍属敏感个人语音，仅本地授权范围保存，不得上传）。同意书原件不进入匿名包，仅保留 `consent_confirmed` 与同意记录哈希。

## 5. 无真人真实链路冒烟（复现第三阶段）

```powershell
.\.venv\Scripts\python.exe -X utf8 tools\r8_1\run_smoke_matrix_r8_1.py `
  --base-port 8860 --root ..\earwhisper-round8_1\eval
```

- 脚本依次启动 A/E 独立实验服务，先跑 `preflight_r8_1.py`，再跑 `smoke_real_chain_r8_1.py`；
- 测试素材来自本机真实 Piper TTS（`/api/tts/cue/sample-defense/0|1`），明确标记 `synthetic_audio`；经真实 WS、真实 ASR、VAD、
  对齐、策略与录音链路；**不使用 DummyEngine，不冒充真人测试**；
- 结果写入 `eval\smoke_matrix_result.json`、`eval\smoke_{A,E}\result.json`、`timeline_*.json/csv`、`recording_integrity.json`、
  `eval\smoke_data\{A,E}\defense\<sid>\recording.wav` 等；服务日志在 `logs\smoke_server_{A,E}\`。

## 6. 故障排查与边界

- 服务启动失败：检查端口是否占用、模型目录是否存在、`logs\server_stdout.log`；不要下载模型或切换默认策略来“修”问题。
- 策略不一致：确认启动器 `server_config.json` 的 `policy_ok` 与 `/api/stall/status`；停止错误进程后重新启动。
- 录音完整性失败：保留原目录不覆盖，按 `recording_integrity.json` 的 issues 记录（缺口/丢弃/分片哈希）；
  该场数据不得计入指标。
- `EARWHISPER_WS_EVENT_LOG` 默认关闭；不开启时 `ws_events.jsonl` 不存在，时间线导出会自动退回 defense DB 事件，
  此时缺少逐条 ASR/对齐事件，需在报告中注明。
- 真实验证边界：合成清洁 TTS 音频不能证明真实噪声、口音、插话、ASR 误识别下表现；synthetic 指标不得与 human_speech 混合。