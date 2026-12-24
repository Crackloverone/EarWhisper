# X EarWhisper 自动化评测基线报告

- 生成时间：2026-12-23T10:32:23
- 运行环境：Windows-10-10.0.22621-SP0 / Python 3.10.10

## 1. 对齐器离线回放

- 稿本数：4，场景数：20，步骤数：54
- 句级准确率：**98.2%**，位置容差内准确率：**98.2%**，位置 MAE：**0.722** 字
- 单步对齐耗时：p50 **8.593 ms** / p95 **16.621 ms**

| 场景类型 | 步骤 | 句级准确率 | 位置容差内 | 位置 MAE | p95 耗时(ms) |
|---|---:|---:|---:|---:|---:|
| asr_noise | 14 | 92.9% | 100.0% | 0.071 | 16.633 |
| backtrack_hold | 8 | 100.0% | 87.5% | 1.5 | 15.329 |
| clean | 14 | 100.0% | 100.0% | 0.0 | 18.37 |
| filler_repeat | 14 | 100.0% | 100.0% | 1.857 | 15.569 |
| skip_cue | 4 | 100.0% | 100.0% | 0.0 | 8.252 |

## 2. 会话级虚拟时钟仿真（卡顿→耳语）

- 场景数：24；预期触发场景：22；不应触发场景：2
- 卡顿触发召回率：**100.0%**；顺读误触发率：**0.0%**；目标句正确率：**100.0%**
- 触发延迟（虚拟时钟）：p50 **1200.0 ms** / p95 **1200.0 ms**；超量重复提醒场景：0

| 用例 | 预期 | 实际 | 触发/行为符合 | 目标正确 | 延迟(ms) |
|---|---:|---:|---|---|---:|
| zh_lecture:fluent | 0 | 0 | ✓ | ✓ | - |
| zh_lecture:stall_mid | 1 | 1 | ✓ | ✓ | 1200.0 |
| zh_lecture:stall_after_cue | 1 | 1 | ✓ | ✓ | 1200.0 |
| zh_lecture:threshold_precision | 1 | 1 | ✓ | ✓ | 1200.0 |
| zh_lecture:repeat_limit | 1 | 1 | ✓ | ✓ | 1200.0 |
| zh_lecture:resume_after_whisper | 1 | 1 | ✓ | ✓ | 1200.0 |
| zh_defense:stall_mid | 1 | 1 | ✓ | ✓ | 1200.0 |
| zh_defense:stall_after_cue | 1 | 1 | ✓ | ✓ | 1200.0 |
| zh_defense:threshold_precision | 1 | 1 | ✓ | ✓ | 1200.0 |
| zh_defense:repeat_limit | 1 | 1 | ✓ | ✓ | 1200.0 |
| zh_defense:resume_after_whisper | 1 | 1 | ✓ | ✓ | 1200.0 |
| zh_defense:skip_then_stall | 1 | 1 | ✓ | ✓ | 1200.0 |
| en_speech:fluent | 0 | 0 | ✓ | ✓ | - |
| en_speech:stall_mid | 1 | 1 | ✓ | ✓ | 1200.0 |
| en_speech:stall_after_cue | 1 | 1 | ✓ | ✓ | 1200.0 |
| en_speech:threshold_precision | 1 | 1 | ✓ | ✓ | 1200.0 |
| en_speech:repeat_limit | 1 | 1 | ✓ | ✓ | 1200.0 |
| en_speech:resume_after_whisper | 1 | 1 | ✓ | ✓ | 1200.0 |
| en_speech:skip_then_stall | 1 | 1 | ✓ | ✓ | 1200.0 |
| mixed_tech:stall_mid | 1 | 1 | ✓ | ✓ | 1200.0 |
| mixed_tech:stall_after_cue | 1 | 1 | ✓ | ✓ | 1200.0 |
| mixed_tech:threshold_precision | 1 | 1 | ✓ | ✓ | 1200.0 |
| mixed_tech:repeat_limit | 1 | 1 | ✓ | ✓ | 1200.0 |
| mixed_tech:resume_after_whisper | 1 | 1 | ✓ | ✓ | 1200.0 |

## 3. LLM 精炼关键词评测（可选）

- 句子数：14；有效关键词覆盖：8（57.1%）；平均压缩率：0.4878；总耗时：3.29 s

| 稿本 | 句数 | 有效 | 覆盖率 | 平均压缩率 | 模型 | 耗时(s) |
|---|---:|---:|---:|---:|---|---:|
| zh_lecture | 3 | 3 | 100.0% | 0.4958 | qwen2.5:3b | 0.82 |
| zh_defense | 4 | 3 | 75.0% | 0.4711 | qwen2.5:3b | 0.95 |
| en_speech | 4 | 2 | 50.0% | 0.5008 | qwen2.5:3b | 0.8 |
| mixed_tech | 3 | 0 | 0.0% | None | - | 0.73 |

## 指标说明

- 对齐器评测直接驱动 `ScriptAligner.update()`，位置为规范化字符坐标；`pos_mae` 越小越接近真实讲稿位置。
- 会话评测用虚拟时钟驱动真实 `CoachSession._tick()`，不依赖真实麦克风与大模型，结果可复现；延迟为虚拟时钟从当前时刻到耳语事件送达的耗时。
- LLM 关键词评测复用 `LLMService.prepare_condensed_hints()`，覆盖率=通过原稿子序列校验的句子数/总句数，压缩率=关键词规范化长度/原句规范化长度。

