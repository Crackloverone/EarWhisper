# EarWhisper 评测工具（tools/evaluation）

可脱离开发者绝对路径运行的项目内评测脚本。所有脚本：

- 项目根目录自动推导（`tools/evaluation/` 的上级上级），可用环境变量 `EAR_WHISPER_ROOT` 覆盖；
- 输出到 `benchmarks/results/*.json|jsonl`（已 gitignore，不入库）；
- 固定随机种子（`--seed`，默认 42），可复现。

## 脚本

| 脚本 | 用途 | 依赖 |
|---|---|---|
| `eval_aligner.py` | 对齐器定位/跳段/重讲/改写，拼音开关 A/B | 无模型，秒级 |
| `eval_session.py` | 卡壳状态机 10 场景 + decision_ms 分布 | 无模型，约 45s |
| `eval_loopback_cer.py` | TTS→ASR 环路 CER（合成语音，非真人） | 需模型：`EAR_MODELS_DIR`（默认项目 `models/`，中文路径时需指向纯英文兼容目录） |
| `eval_ws_e2e.py` | 端到端回放（合成/真人录音），耳语 decision_ms、resume、对齐 | 需后端运行：`--server http://127.0.0.1:8000` |

## 复现步骤（本机验证环境）

```powershell
cd 项目目录
# 启动后端（中文路径时自动寻找兼容模型目录）
.\start.ps1 -NoBrowser

# 1) 离线评测（无需服务）
.venv\Scripts\python.exe tools\evaluation\eval_aligner.py --seed 42
.venv\Scripts\python.exe tools\evaluation\eval_session.py
.venv\Scripts\python.exe tools\evaluation\eval_loopback_cer.py

# 2) 端到端评测（需服务；--cues 3 合成回放，--wav 可回放真人录音）
.venv\Scripts\python.exe tools\evaluation\eval_ws_e2e.py --cues 3 --threshold 2.0
```

## 环境版本锁定

见各轮报告附录与 `earwhisper-round*/baseline/versions.txt`。真人敏感录音与大型模型一律不入 Git（见 .gitignore）。
