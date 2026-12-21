# EarWhisper Round 5 阶段状态与运行手册（ROUND5_STATUS）

> **最后更新**：2026-12-19
> **当前阶段**：R5C 交付完成（真实离线链路、多人归属与人工确认、纵向评测、回归与报告均已落盘；未测项见下）
> **关联文档**：`../../EARWHISPER_OPTIMIZATION_ROUND5.md`、`../../ROUND4_EVIDENCE_ADDENDUM.md`、`../../EARWHISPER_ROUND5_MODEL_REQUEST.md`

---

## 1. 阶段完成情况

| 阶段 | 状态 | 已完成内容 | 证据 |
|---|---|---|---|
| R5-0 口径修正 | ✅ 完成（部分实测待补） | 跳段 P/R/F1 重算（F1 0.9189/0.9474）、601s/942s 重定性为 0.639× 慢放、barge-in 219ms 文档订正、`audio_offset` 定义澄清、录音器 manifest/缺号/重连种子修复 | `earwhisper-round5/r5_0_stat_correction/` |
| R5A 单人真实离线转写 | ✅ 完成 | 4 个本地模型接入 conda 子进程；VAD→Paraformer→标点→CAM++；REST 任务/版本/取消/重试/历史/导出；可回听映射；显式 fake 适配器仅测试 | `r5a_real_test/short_result7.json`（7.2s 逐字正确，推理 RTF 0.3175）；`r5a_eval/api_v1_transcript.json` |
| R5B 多人归属与人工确认 | ✅ 完成（浏览器实操未做） | 聚类阈值 0.70；无停顿换人拆段（块质心 + 能量谷底细化 + 左右重跑 ASR）；人工角色确认/改名/文本修订/单段改归属/合并/撤销/导出/重跑保留修订；工作台前端构建通过 | `r5a_eval/api_v1_revision_steps.json`、`api_v1_export.json/.md`、`post_rerun_check.json`、`pytest_full_r5_final.txt` |
| R5C 纵向评测与回归 | ✅ 完成（如实标注未测项） | 任务书 §5 样本 61.85s/9 轮/无停顿交接；CER 0.88%、purity 1.0、段准 9/9、DER 9.95%（collar 4.51%）、交接切点 +5ms；click issues=0；135 passed；前端 build 成功 | `r5a_eval/round5_metrics.json`、`click_playback_evidence.json`、`capability_final.json` |

## 2. 当前关键标识

- 服务：`http://127.0.0.1:8000`（工作目录 `EarWhisper`，`.venv\Scripts\python.exe -X utf8 -m uvicorn backend.app:app --host 127.0.0.1 --port 8000`）
- 能力：`available=true, fake_adapter=false, model_revision=earwhisper-r5-funasr1.2.6-cpu-57c83987035c, config_digest=cc4ea5c1332b69a82d78db9da1500bd99d891843c2e748cfd7b1b5bdd92ba720`
- 最终验收会话：`ds_r5_two_speaker_03`（61.8517s 合成双人样本，SAPI Yaoyao×Huihui Desktop）
  - v1：`run_ba79ee62e9d9` / `job_3a0d11b70b4d` / DB `version_no=4`（推理 RTF 0.3947，wall 62.244s，peak 3392.5MB）
  - v2 强制重跑：`run_930bc61fb589` / `job_0251f6c4ecc6` / DB `version_no=5`（推理 RTF 0.9215，wall 95.109s，peak 3392.4MB）
  - DB 中 `version_no=1..3` 为开发探索版本（旧无拆段/半毫秒舍入），保留未删，不用于最终指标。
- 模型目录：`D:\my-coding-projects\earwhisper-models\funasr\`（Paraformer-large 880,502,012B；FSMN-VAD 1,721,366B；CT-Punc 291,979,892B；CAM++ `campplus\campplus_cn_common.bin` 28,036,335B，Apache-2.0，实际为 torch state_dict 非 ONNX）
- 离线环境：`C:\ProgramData\anaconda3\envs\paraformer\python.exe`（Python 3.12.14 / funasr 1.2.6 / torch 2.6.0+cpu）；实时环境 `.venv` Python 3.13.5 未改。

## 3. 验证命令（当前可复现）

```powershell
cd D:\my-coding-projects\语音大作业\EarWhisper
# 全量测试（最近：135 passed, 1 warning in 75.48s）
.\.venv\Scripts\python.exe -X utf8 -m pytest -q
# 离线专项（12 passed）
.\.venv\Scripts\python.exe -X utf8 -m pytest tests\test_offline.py -q
# 前端构建（最近 11.40s）
cd frontend; npm run build
# 能力核对
Invoke-RestMethod http://127.0.0.1:8000/api/offline/capability | ConvertTo-Json -Depth 6
# 评测重算
cd D:\my-coding-projects\语音大作业\EarWhisper
.\.venv\Scripts\python.exe -X utf8 tools\evaluation\eval_round5.py --eval-dir D:\my-coding-projects\语音大作业\earwhisper-round5\r5a_eval --out D:\my-coding-projects\语音大作业\earwhisper-round5\r5a_eval\round5_metrics.json
```

重新发起一次真实任务（注意：会新增版本并覆盖 `api_v1_*`/`api_v2_*` 证据文件）：
```powershell
cd D:\my-coding-projects\语音大作业\earwhisper-round5\r5a_eval
D:\my-coding-projects\语音大作业\EarWhisper\.venv\Scripts\python.exe -X utf8 .\run_transcribe_once.py ds_r5_two_speaker_03 api_v1 force
```

## 4. 阻塞点与未完成项（如实）

- **浏览器实操未做**：前端仅完成构建与代码接入；未人工点击回听/编辑/导出/删除，未录屏；点击回听证据是 API + WAV 半开采样切片（`click_playback_evidence.json` + `click_playback_seg1.wav`）。
- **可选学生参考声纹未实现**：离线侧 CAM++ 只做匿名聚类，角色由人工确认；没有学生参考声纹录取/比对界面。
- **RTF 不稳定**：v2 0.9215 > 0.5（CPU 负载波动）；冷启动 boot 24–26s，历史曾 125s。未完成 10 分钟真实音频复测。
- **无停顿拆段仅验证 1 例**（9.3s 混合段、两套 SAPI 声线）；短交接/三人/重叠/远场/回声未验证；失败时回退 `possible_mixed_speakers`。
- **双人合成数据，非真人**：不报告真人 CER/DER；SAPI Kangkang 与 Yaoyao 输出逐字节相同，样本改用 Huihui Desktop。
- **R5-0/实时遗留待测**：30 分钟 1× WS 持续测试未跑满；60s 校准未单独留档（仅 15s 1× 证据）；600s 真 1× 实时录音复测未做；Barge-in 是否改 4 tick≈300ms 待技术负责人决策；尾帧丢失不可检测、前端自动带原 session_id 重连未完成。
- **任务/异常人工手测**：取消/重试/重启恢复/缺模型/空录音/损坏分片有自动化与 API 证据，但未在真实服务逐项人工操作；实时答辩与离线并行排队仅单测覆盖。
- **模型文件名**：CAM++ 实际为 torch `.bin` 非申请表中的 ONNX；许可仍 Apache-2.0，加载方式不同已写入主报告。

## 5. 下一条命令（建议）

1. 浏览器人工验收：启动服务并打开前端，打开 `ds_r5_two_speaker_03` 的“转写与回听”，逐项点击回听/改名/角色/编辑/撤销/导出并留证（补足本轮浏览器未测项）。
2. 若需性能达标复测：关闭其他占用 CPU 的进程，在服务重启后对 `ds_r5_two_speaker_03` 再跑 3 次并记录 RTF 分布；考虑确认是否允许提高 worker CPU 线程数（当前 `num_threads=4`）。
3. 实时遗留：按 `ROUND4_EVIDENCE_ADDENDUM.md` §2/§5 执行 60s 校准 + 30 分钟 1× WS 持续测试 + 600s 真 1× 实时录音复测；请技术负责人决定 barge-in 3 tick/4 tick。