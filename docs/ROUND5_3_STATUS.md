# Round 5.3 状态文档｜Barge-in 延迟优化与默认策略切换

**更新日期**：2026-12-19
**当前状态**：技术负责人已批准并完成默认策略切换。**无环境变量时默认 Barge-in 策略为 `r53_b_vad_confirm`**；`joint_c3`（Round 5.2）与 `r51`（Round 5.1）保留为显式回滚策略；**不采用 `r53_c_two_stage`**。默认 3 tick、现有 VAD/ASR/TTS 模型、R5.1 陈旧证据清除修复、R5.2 联合证据判定机制均保留。未启动 Round 6 代码开发。

## 默认与回滚配置

| 环境变量 `EARWHISPER_BARGE_POLICY` | 生效策略 | 来源/行为 |
|---|---|---|
| 未设置 | `r53_b_vad_confirm` | 代码默认；`/api/health` 的 `barge_policy.source=default` |
| `joint_c3` | `joint_c3` | Round 5.2 回滚；`source=env` |
| `r51` | `r51` | Round 5.1 历史兼容回滚；`source=env`（仍存在旧版误取消） |
| 未知值 | `r53_b_vad_confirm` | `source=env_invalid_fallback`，`requested_env` 记录原值 |

优先级：系统环境变量 > `.env`（`config._load_dotenv` 不覆盖已存在环境变量）> 代码默认值；修改后需重启后端。启动日志输出 `Barge-in 策略：<name>（来源：<source>）`；`/api/health` 返回 `barge_policy: {name, default, source, requested_env, env_var}`。配置文档已更新至 `EarWhisper/README.md` 与 `EarWhisper/.env.example`。

## 切换后回归结果（真实 Chromium+WS+流式 ASR/VAD，合成/TTS 音频）

证据目录：`earwhisper-round5/r5_3_switch_eval/`（`runs/` 原始逐帧 trace、`switch_timeline.json/.csv`、`switch_summary.json`、`health_*.json`、`logs/`）。

| 模式 | R5.1 八场景 | DEV 15 | 新验收集 19* | 正常不同内容 stop P50 |
|---|---:|---:|---:|---:|
| **默认（无 env，`r53_b_vad_confirm`）** | **8/8** | **15/15** | **18/19**（仅 `nv_halluc_two_late`） | **834.9ms**（跨套件 9 例，760–1064ms） |
| 显式 `joint_c3` 回滚 | 8/8 | 15/15 | 18/19（仅 `nv_halluc_two_late`） | 1024.1ms |
| 显式 `r51` 回滚 | 5/8 | 7/15 | 10/19（旧版误取消，历史兼容） | —（不可作为保护基线） |

\* 19 场景已参与 Round 5.3 候选选择，**不再称为独立冻结验收集**；后续验收需另建未参与调参的独立集。

- 默认运行未出现新增严重误取消或正常打断回归；与 R5.3 原始 `r53_b_vad_confirm` 候选结果相比，三套件通过数完全一致（8/8、15/15、18/19），正常不同内容 stop P50 822.9→834.9ms（+12ms 运行间时序波动），单场景毫秒差异属 ASR partial 到达时刻波动，详见《Round 5.3 默认策略切换确认报告》。
- 自动化：Barge-in 专项 **27 passed**；全量 pytest **151 passed**；离线专项 **12 passed**；前端构建成功。日志位于 `r5_3_switch_eval/logs/`。
- 启动日志与健康字段已验证：default/joint_c3/r51 分别输出对应 `Barge-in 策略` 行，`/api/health` 的 `barge_policy` 与场景 `server_timing.policy` 一致。

## 必须保留的已知风险（未因切换而修复）

1. **`nv_halluc_two_late` 两字 ASR 输出误取消仍未解决**：默认策略约 1106ms 经 `vad_confirm_c_timeout` 误取消；两字真实语音 vs 两字幻觉/噪声的 C 超时边界仍不可靠区分。
2. **前缀重合场景仍可能出现约 3 秒打断延迟**：本次默认运行 `dev_user_partial_overlap` 2968ms、`dev_prefix_then_other` 2995ms、`nv_user_prefix_short` 2670ms、`nv_user_prefix_long` 2998ms、`nv_user_prefix_q80` 2368ms。
3. **同文复述与回声无法仅凭 ASR 文本可靠区分**：无扬声器声学参考信号；`nv_user_exact_repeat` 继续按回声保护自然播完，不宣称算法已解决。
4. **真实麦克风与物理停声延迟尚未验证**：当前全部为合成/TTS 音频经真实 Chromium+WS+流式 ASR/VAD；`physical_audio_output_stopped=not_measured`，浏览器 `stop()` 时间不等于物理停声时间。
5. `r53_c_two_stage` 未采用、未启用；其历史原型证据保留在 `earwhisper-round5/r5_3_eval/`，默认链路不涉及两阶段暂停。

## 进入 Round 6

默认切换回归通过、回滚验证通过、无新增严重误取消/正常打断回归：**具备进入 Round 6 的前置条件**。当前未自行启动 Round 6 代码开发，等待下一份正式任务书；上述已知风险不得在后续文档中标记为已修复。

## 相关交付物

- 《Round 5.3 默认策略切换确认报告》：`EARWHISPER_ROUND5_3_DEFAULT_SWITCH_CONFIRMATION.md`
- Round 5.3 开发与验收报告（历史候选对照）：`EARWHISPER_OPTIMIZATION_ROUND5_3.md`
- 切换回归证据与时间线：`earwhisper-round5/r5_3_switch_eval/`
- 原始候选对照与延迟分解：`earwhisper-round5/r5_3_eval/analysis/`