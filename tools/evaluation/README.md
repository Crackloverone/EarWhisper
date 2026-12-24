# X EarWhisper 自动化评测基准

本目录提供可重复运行的离线/仿真评测，用于量化“多证据融合的流式讲稿跟踪与自适应提词决策”的当前基线，并作为后续算法迭代的回归护栏。

## 目录

- `tools/evaluation/benchmark.py`：评测入口与指标计算、Markdown/JSON 报告渲染。
- `tools/evaluation/reports/baseline.md`：当前基线报告（2026-12-23，含本地 `qwen2.5:3b` 精炼关键词基线）。
- `tools/evaluation/reports/baseline.json`：当前基线的机器可读明细（逐场景/逐用例指标）。
- `tests/test_evaluation_benchmark.py`：评测脚本冒烟测试。

## 运行方式

在项目根目录执行：

```powershell
# 对齐器 + 会话仿真（不依赖模型，几秒内完成）
py -3.10 tools/evaluation/benchmark.py --out tools/evaluation/reports/baseline.md --json tools/evaluation/reports/baseline.json

# 追加本地 Ollama/API 的「精炼关键词」质量评测
py -3.10 tools/evaluation/benchmark.py --with-llm --llm-timeout 120 --out tools/evaluation/reports/baseline.md --json tools/evaluation/reports/baseline.json

# 只评测指定稿本
py -3.10 tools/evaluation/benchmark.py --scripts zh_lecture,en_speech

# 评测冒烟测试（注意必须显式指定 tests 目录，避免根目录收集 _scratch/gui_dist）
py -3.10 -m pytest tests/test_evaluation_benchmark.py -q
```

## 当前覆盖范围与指标

### 1. 对齐器离线回放（`ScriptAligner.update()`）

数据集内置 4 类稿本：`zh_lecture`（演讲中文）、`zh_defense`（答辩中文）、`en_speech`（英文演讲）、`mixed_tech`（中英混合技术稿）。

场景类型：

- `clean`：逐句干净顺读；
- `asr_noise`：确定性模拟近音错字、漏字、语气词插入；
- `filler_repeat`：句首语气词 + 句首重复；
- `skip_cue`：讲完第 1 句后跳过第 2 句直接讲第 3 句；
- `backtrack_hold`：讲完第 1 句和第 2 句一半后又说回第 1 句前半；产品语义是“自动对齐不回跳、重来由手动/语音指令触发”，因此评测“重复旧内容不误跳、保持原位”。

指标：

- `cue_accuracy`：对齐输出所在句与期望句一致的比例；
- `pos_accuracy`：位置误差在场景容差内的比例；
- `pos_mae`：规范化字符坐标的平均绝对误差；
- `align_ms_p50/p95`：单步对齐耗时。

### 2. 会话级虚拟时钟仿真（`CoachSession`）

使用 `VirtualClock` 替换 `session._now`，手动步进 `_tick()` 驱动真实 `CoachSession`，不依赖真实等待、麦克风与模型；耳语链路使用即时原句替身，验证卡顿→耳语决策状态机。

用例：

- `fluent`：顺读、句间停顿 0.5s（小于默认阈值 1.2s），要求 0 次误触发；
- `stall_mid`：句内讲到约 35% 后停顿，要求触发且提示该句剩余；
- `stall_after_cue`：讲完第 1 句后停顿，要求提示下一句；
- `threshold_precision`：阈值前 0.2s 不应触发，越过阈值后立即触发；
- `repeat_limit`：`repeat_limit=1`，同一轮停顿只提醒一次；
- `resume_after_whisper`：提示后讲者接上剩余内容，不应重复触发；
- `skip_then_stall`（4 句及以上稿本）：跳句后停顿，要求提示下一句。

指标：

- `stall_trigger_recall`：预期触发场景中实际触发的比例；
- `false_whisper_rate`：不应触发场景中发生误触发的比例；
- `target_accuracy`：已触发场景中提示目标句/文本正确的比例；
- `extra_whisper_cases`：实际提醒次数超过预期次数的场景数；
- `trigger_latency_ms_p50/p95`：从停顿开始到耳语事件送达的虚拟时钟延迟。

### 3. LLM 精炼关键词（可选 `--with-llm`）

复用 `LLMService.prepare_condensed_hints()`，逐稿本统计：

- `coverage`：通过原稿子序列/长度/格式校验的句子数 / 总句数；
- `compression_ratio`：关键词规范化长度 / 原句规范化长度；
- `seconds`：批量生成耗时。

## 基线发现（2026-12-23）

- 对齐器：4 稿本、20 场景、54 步；整体句级准确率 98.2%，位置 MAE 0.722 字，单步对齐 p95 约 16 ms。`mixed_tech:backtrack_hold` 出现 12 字的小幅前移（仍停留在同一句），提示中英混合稿本的“重复旧内容保持原位”还有可优化空间。
- 会话耳语链路：24 个用例，卡顿触发召回 100%，顺读误触发 0%，目标句正确率 100%，虚拟时钟延迟稳定在阈值 1200 ms；说明卡顿状态机当前基线稳定，可用来防止后续算法改动引入回归。
- 本地 `qwen2.5:3b` 精炼关键词基线（14 句）：有效覆盖 8 句（57.1%），平均压缩率约 0.49，总耗时 3.29 s；其中 `zh_lecture` 100%、`zh_defense` 75%、`en_speech` 50%、`mixed_tech` 0%。诊断显示主要失败原因：英文稿本中模型把 `listens→listen`、`tracks→track`、`whispers→whisper` 做了词形归一，未通过“原词子序列”校验；中英混合稿本中 `PyQt5`、`BGE-M3` 被原稿规范化展开为 `pyqtfive`、`bgemthree`，叠加中文分支 `max_len=18` 的字符上限，导致技术词较长的提示被拒。这是后续「可信 LLM 提示生成」的重点优化方向（更严格的子序列约束提示、词形保持 few-shot、混合稿本按语言/词数放宽长度并保留数字原文映射，以及失败重试）。

> 注：LLM 指标受本地模型版本与采样影响，会随模型/提示词调整波动；对齐器与会话仿真结果是确定性的，适合做回归基线。

## 后续扩展方向

1. **多证据融合跟踪**：在 `build_alignment_scenarios` 中增加语义检索/声纹证据注入接口，比较纯对齐、对齐+语义、对齐+语义+声纹的句级准确率与位置 MAE。
2. **自适应提词决策**：在会话用例中扩展更复杂状态（跳稿后接停顿、连续跳句、提示中打断、重复提醒上限=2、阈值敏感度），统计触发延迟/误触发/提示命中率。
3. **可信 LLM 提示评测**：在 `run_llm_hint_benchmark` 中增加非法/回退率、半句切片正确率、人工可读性评分或成对基线对比（原句 vs 精炼关键词）。
4. **答辩多说话人**：增加声纹判别仿真桩，评测老师提问/学生回答归属、声纹拒绝率与误拒率。

## 设计约束

- 评测脚本自带 `EvalEngine` / `EvalTTS` / `EvalLLM` 轻量桩，不导入 `tests.conftest`，避免外部运行时的模块解析冲突。
- 会话阈值下限为 1.0s，虚拟时钟用于免等待批量回归；延迟指标是“决策延迟基线”，不替代真实音频链路端到端实测。
- 运行全量项目测试时请使用 `py -3.10 -m pytest tests -q`。