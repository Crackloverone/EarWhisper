# 真人双人答辩录音与智能复盘端到端验收准备方案

> 日期：2026-12-20  
> 阶段性质：环境审计 + 验收准备方案。**本阶段未修改核心代码、未下载新模型、未删除任何数据、未切换默认策略、未进入大规模重构。**

## 1. 审计结论摘要

- 现有 Round 5–7 代码与接口完整，离线转写、CAM++ 匿名聚类与人工角色确认、术语纠错、`ReviewPanel` 答辩复盘均已接入同一个转写工作台。
- 当前独立离线环境与模型文件就绪，实际读取 `OfflineManager.capability()` 得到：`available=true`、`code=ok`、`fake_adapter=false`，模型版本 `earwhisper-r5-funasr1.2.6-cpu-57c83987035c`，配置摘要 `cc4ea5c1332b69a82d78db9da1500bd99d891843c2e748cfd7b1b5bdd92ba720`。
- 本轮自动化回归抽检 `tests/test_offline.py`、`tests/test_correction_r6.py`、`tests/test_review_r7.py`：**32 passed，1 条第三方弃用警告，25.53s**。
- 当前前端构建 `frontend/dist/assets/index-DcgZk6PC.js` 已包含“转写工作台 / 项目术语库 / 生成答辩复盘”等 Round 5–7 界面。
- **尚未存在真人双人答辩录音**；此前 R8.1 是单人演讲提词实验，Round 5 是双人合成语音，Round 7 是规则构造数据加合成 ASR 冒烟，均不能替代本轮真实双人答辩端到端验收。
- 未发现缺模型、缺 worker Python 或前端缺失的硬阻断；但实际开跑前需处理内存与端口条件，并接受一轮真实双人录音—转写—复盘—导出的真机验证。

## 2. 当前环境与功能审计

| 项目 | 当前状态 | 结论 |
| --- | --- | --- |
| 仓库 | `D:\my-coding-projects\语音大作业\EarWhisper`；基线 HEAD `3de1831`；原有未提交修改保留 | 可用，不动核心代码 |
| 实时/服务环境 | `.venv`：Python 3.13.5、fastapi 0.138.0、pypinyin 0.55.0、jieba 0.42.1 | 可用 |
| 独立离线环境 | `C:\ProgramData\anaconda3\envs\paraformer\python.exe`：Python 3.12.14、funasr 1.2.6、torch 2.6.0+cpu、numpy 2.5.3、soundfile 0.14.0 | 可用，CPU 推理 |
| 离线模型根 | `D:\my-coding-projects\earwhisper-models\funasr` | 就绪 |
| Paraformer-large | `paraformer-zh\model.pt` 880,502,012 B，配套 config/tokens 存在 | 文件就绪 |
| FSMN-VAD | `speech_fsmn_vad_zh-cn-16k-common-pytorch\model.pt` 1,721,366 B | 文件就绪 |
| CT-Punc | `punc_ct-transformer_zh-cn-common-vocab272727-pytorch\model.pt` 291,979,892 B | 文件就绪；目录有历史 `model.pt.incomplete` 残留，不删除，首次真实加载时观察日志 |
| CAM++ | `campplus\campplus_cn_common.bin` 28,036,335 B（torch `.bin`，不是 ONNX） | 文件就绪 |
| 后端离线能力 | `available=true`、`fake_adapter=false`、worker Python 与 4 个模型检查均通过 | 就绪 |
| 转写工作台 | `TranscriptWorkbench.jsx` + 离线 REST/任务队列/版本/取消重试/导出/人工修订 | 代码与测试通过 |
| 声纹聚类 | CAM++ 嵌入 + 聚类（阈值 0.70）；人工改名、设 `student/teacher/other`、合并、撤销 | 代码与测试通过；无学生参考声纹自动识别，角色需人工确认 |
| 术语纠错 | `project_terms` 术语库、多路召回、风险/受保护词、接受/拒绝/撤销、三层导出 | 代码与测试通过；默认不联网、不调用 LLM |
| 答辩复盘 | `ReviewPanel.jsx` + 确定性规则 v1；问答配对、追问、漏答、老师明确修改意见、AI 推导建议、证据校验/原声回跳/确认拒绝撤销/改配/版本/导出 | 代码与测试通过；未接 LLM（`llm_used=false`） |
| 当前数据库 | `data/defense/sessions.db` 有 13 个历史会话、8 个离线 run；尚无 `review_runs` 表 | 首启时 `ensure_schema` 会增量建表；验收时核对启动日志与 `/api/review/status`，不手改旧库 |
| 当前运行服务 | 8000 未监听；旧 Round 8.1 A 服务 `127.0.0.1:8010`（PID 33260）、E 服务 `127.0.0.1:8011`（PID 23696）、标注服务 `127.0.0.1:8020` 仍在 | 新验收另起 8000；旧服务不用于双人答辩验收 |

## 3. 当前阻断、前置条件与风险

**硬阻断：未发现。** 模型文件、离线 Python、依赖导入、前端构建均存在；不下载新模型。

必须先处理或明确记录的条件：

1. **内存风险（首要）**：本机总内存 16 GB，当前空闲物理内存约 1.99 GB；旧 A/E 服务各占约 1.95 GB 私有提交内存。Paraformer + CAM++ 离线 worker 峰值可能超过 3 GB，直接同机运行有 OOM/严重换页风险。建议经技术负责人同意后停掉不再需要的 8010/8011 服务再跑离线转写；不要与实时答辩录音并发跑离线任务。
2. **8000 服务尚未启动**：需按第 4.2 节启动真实后端；不要设置 `EARWHISPER_OFFLINE_TEST_FAKE=1`。
3. **真实双人数据为空**：目前没有双人答辩 WAV，所有结论只能作为准备方案，不能提前宣称端到端已通过。
4. **旧库首次迁移**：当前库缺少 `review_runs/review_items/review_actions`，由服务启动时幂等补表；若启动报 schema 错误再单独处置，不手工删库。
5. **已知规则边界**：Round 7 HOLDOUT 存在 `hold_consecutive_teacher_questions` 误判（“第二个问题，你的评价指标有哪些？”被 `^第二` 误判成追问）；作为已知失败保留并记录，本阶段不改规则。
6. **界面/真机链路未实测**：Round 7 浏览器验收使用独立测试数据与 Dummy 引擎；本轮必须在真实浏览器、真实麦克风、真实 Paraformer/CAM++ 服务下重走一遍。
7. **双人共麦限制**：两人共用一个麦克风时重叠说话可能被标记 `possible_mixed_speakers` 或影响 CAM++ 聚类；首轮验收采用自然轮流发言、减少抢话，角色人工确认后留映射表。

## 4. 端到端验收执行方案

### 4.1 数据口径与目录隔离

所有报告固定四类标签，不得混算：

- `single_speaker_human`：R8.1 四轮有效单人演讲（P01/P02，A/E）及两场无效归档；只作单人实时提词历史数据。
- `dual_human_defense`：本轮新录制的真人双人模拟答辩；只有此类数据可用于“双人答辩端到端验收”结论。
- `synthetic_audio`：Round 5 的 `ds_r5_two_speaker_03`（SAPI 双声线合成语音）；只作声纹/转写链路冒烟与回归。
- `rule_constructed`：Round 7 DEV/HOLDOUT 规则用例及合成 ASR 冒烟；只作复盘规则回归，不代表真实声学和真人对话效果。

建议新建独立数据目录 `D:\my-coding-projects\语音大作业\earwhisper-dual-defense\`：
`data/`（服务库与录音）、`controlled/`（原始 WAV/manifest/事件/只读副本与 SHA256）、`logs/`（服务启动与验收日志）、`reports/`、`annotations/`。不覆盖 `EarWhisper/data` 和 `earwhisper-round8_1` 的既有真人数据。

### 4.2 启动真实服务与离线模型

在仓库根目录新开 PowerShell（旧 A/E 服务按批准情况先停）：

```powershell
$env:EAR_DATA_DIR = "D:\my-coding-projects\语音大作业\earwhisper-dual-defense\data"
$env:EAR_MODELS_DIR = "D:\my-coding-projects\earwhisper-models"
$env:EARWHISPER_MODELS_DIR = "D:\my-coding-projects\earwhisper-models\funasr"
$env:EARWHISPER_CORRECTION_LLM = "0"
Remove-Item Env:EARWHISPER_OFFLINE_TEST_FAKE -ErrorAction SilentlyContinue
Set-Location "D:\my-coding-projects\语音大作业\EarWhisper"
.\.venv\Scripts\python.exe -X utf8 -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

启动后核对：

- `GET http://127.0.0.1:8000/api/health` 返回 `ok=true`，保留完整启动日志。
- `GET http://127.0.0.1:8000/api/offline/capability`：`available=true`、`fake_adapter=false`、worker Python 与 4 个模型 `exists=true`。
- `GET http://127.0.0.1:8000/api/review/status`：`enabled=true`、`llm_used=false`、`algorithm=deterministic_rules_plus_confirmed_roles_and_segment_evidence`。
- 离线 worker 由后端自动调用 `C:\ProgramData\anaconda3\envs\paraformer\python.exe`；失败时保留 stderr、任务 `error_code` 和日志，不用假适配器替代。

### 4.3 录制一场真实双人模拟答辩

1. 浏览器打开 `http://127.0.0.1:8000`；设置中确认关闭“演示模式”，选择真实麦克风并测试输入电平，使用耳机或合理摆位减少外放回声。
2. 选定一份答辩稿（或新建明确标注 `DUAL-HUMAN-ACCEPTANCE` 的演练稿）；两位同学分别固定扮演学生（主讲）和老师（提问/追问/提修改意见）。
3. 在 Console 进入答辩流程，确认会话标题包含 `DUAL-HUMAN-R1`，点击开始答辩并确认录音指示与电平变化；学生完成 3–5 分钟陈述。
4. 老师提出不少于 3 个问题，其中至少 1 个追问、至少 1 条明确的修改要求；可包含 1 个学生未回答的问题。问答脚本/真值由主试单独保存，不提前录入系统。
5. 点击结束答辩，等待录音落盘。确认页面显示完成与 WAV 可下载，再通过“打开转写工作台”/顶部“答辩记录”进入转写工作台。
6. 结束即封存：复制 WAV、manifest、事件记录，生成 SHA256 与只读副本；运行已有录音完整性检查。**上一轮 WAV、事件与哈希校验成功后才允许开始离线转写或下一轮。**

### 4.4 真实离线转写与角色确认

1. 在转写工作台选择该会话，点击“开始离线转写”；观察阶段依次经过 VAD/ASR/标点/声纹，记录耗时、RTF、峰值内存与异常标记。
2. 检查转写段文本、时间轴和 `wav_start_ms/wav_end_ms` 均落在 WAV 时长内；导出 JSON 留档。
3. 在 SpeakerPanel 对照原声回放确认匿名簇：先试听 `spk_0/spk_1` 的若干段，再把实际老师簇设为 `teacher`、学生簇设为 `student`（必要时改名/合并/撤销）；记录角色映射表与 `role_source=manual/verified`。
4. 验证点：未确认角色时复盘不得把匿名簇当成老师；确认后角色在刷新页面后保持；错误聚类可用合并与撤销修正。

### 4.5 术语纠错接受 / 拒绝 / 撤销

1. 在项目术语库中添加 3–5 个本次答辩真实术语（含 1 个别名/易错写法，另设 1 个数字或否定词保护用例），确保来源为本地授权资料或人工录入。
2. 生成纠错建议：逐条检查 `raw_text`、建议文本、召回依据、风险等级；高风险建议应折叠且接受需 `confirm_fact_change=true`。
3. 对一条普通建议执行“接受”，核对 `confirmed_text` 变更而 `raw_text` 不变；对一条执行“拒绝”，核对文本不变；对已接受项执行“撤销”，核对回到修订前状态。
4. 核对保护词、数字、否定词的自动修改率必须为 0；刷新后修订与撤销状态仍保留。

### 4.6 生成复盘、验证问答/追问/意见与音频证据

1. 在 `ReviewPanel` 点击“生成答辩复盘”，记录版本号；对照人工真值逐项核对：`questions`、`followups`、`answers` 配对、`unanswered_question`、`teacher_opinions` 与独立 `ai_suggestions`。
2. 逐条点击“原声回听”或证据段“回听”：确认播放从 `wav_start_ms` 开始并在 `wav_end_ms` 附近停止（允许浏览器 `timeupdate` 带来的约 0.25–0.5 s 过冲），且内容与引用文本一致。
3. 核对每条结论都有 `segment_id`、角色为已人工确认、引用文本与分段文本一致；抽查非法/越界证据由后端拒绝（422），不在 UI 伪造引用。
4. 对每条复盘项依次执行确认、拒绝、撤销、修改确认文本、重问/改配，再点击“重跑新版本”：旧版本和人工结果不丢失，刷新页面及重启服务后状态保持。
5. 导出复盘 JSON 与 Markdown：检查版本号、条目状态、确认文本、时间范围和来源 WAV 字段完整，导出内容与页面一致。

### 4.7 人工真值与评测指标

最低人工标注集（主试 + 独立复核，分歧留记录；复核者不参考系统提示）：

1. 说话人与时间：每段起止时间、说话人簇/角色，老师/学生切换点，重叠片段。
2. 文本：规范化逐字转写（标点、空白处理规则固定），用于 CER。
3. 对话结构：老师问题列表、追问关系、学生回答配对、未回答问题、老师明确修改意见（原话与时间范围）。
4. 术语：应纠正术语、别名/易错写法、受保护数字/否定词、可接受/应拒绝建议。
5. 复盘：每条系统结论的事实正确性、是否老师原话、证据段与 WAV 区间是否命中、人工确认/拒绝理由。

指标（小样本仅描述性报告，不做显著性/泛化宣称）：

- 转写：CER；说话人分段纯度或简化 DER；角色确认准确率；簇数误差。
- 纠错：建议精确率/召回率/F1、接受率、误建议率、受保护内容自动修改率（目标 0）、`raw_text` 不变率。
- 复盘：问题/追问/修改意见/漏答的 P/R/F1；问答配对准确率；无证据结论率；AI 建议被误当老师原话次数（目标 0）。
- 证据：引用有效率、角色匹配率、证据段与人工时间区间重叠/起止误差、回听停点误差。
- 工程：离线转写耗时、RTF、峰值内存；复盘生成耗时；刷新/重启持久化通过率；JSON/MD 导出完整率。

## 5. 验收通过标准（建议）

- 真实双人 WAV 完整性校验通过，且 SHA256 与封存记录一致。
- `/api/offline/capability` 为真实适配器；离线转写产出合法分段与说话人簇，无伪造适配器标记。
- 人工确认学生/老师后，复盘能区分老师原话、老师明确修改意见与 AI 推导建议；证据回听可定位到正确原声范围。
- 纠错接受/拒绝/撤销与 `raw_text` 不变性质全部通过；刷新和服务重启后复盘版本、修订与导出结果一致。
- 报告逐项标注数据口径，坏例附会话 ID、条目、WAV 时间区间和原因；未使用 LLM 时不得写成 LLM 复盘。

## 6. 本轮未执行事项

- 未启动 8000 真实后端，未实际跑一轮真实 Paraformer + CAM++ 离线推理（当前空闲内存仅约 1.99 GB，先控内存再跑）。
- 未录制真实双人答辩，未在浏览器中完成真实录音→转写→复盘→导出闭环。
- 未改动任何代码、模型、数据目录、默认策略或 Round 8.1 产物。