# -*- coding: utf-8 -*-
"""R8.1 A/E 对照实验启动器（本地独立数据目录，不改默认策略）。

示例（实验组 E，独立端口与数据目录）：
    .venv\\Scripts\\python.exe tools\\r8_1\\experiment_server_r8_1.py --policy E --port 8011 ^
        --data-dir ..\\..\\..\\earwhisper-round8_1\\human_data\\policy_E\\data ^
        --log-dir ..\\..\\..\\earwhisper-round8_1\\human_data\\policy_E\\logs

说明：
- 仅显式选择 A/E，进程级环境变量 EARWHISPER_STALL_POLICY 生效；不写 .env、不改源码默认值；
- Barge-in 固定为默认 r53_b_vad_confirm；LLM 默认 script 模式避免改写差异；
- 默认开启 EARWHISPER_WS_EVENT_LOG=1 以采集完整 ASR/对齐/决策/播放事件时间线（只写本地会话目录）；
- 服务就绪后把实际 health/stall/barge 状态写入 log-dir/server_config.json 供实验记录；
- Ctrl+C 停止子进程；结束后默认配置仍为 A，可用 `--policy A` 作为对照。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[2]  # EarWhisper/
r81_common_dir = Path(__file__).resolve().parent
sys.path.insert(0, str(r81_common_dir))
from r8_1_common import utc_now  # noqa: E402


def find_compat_models(root: Path) -> Path | None:
    cur = root
    for _ in range(5):
        parent = cur.parent
        if parent == cur:
            break
        cur = parent
        if all(ord(ch) < 128 for ch in str(cur)):
            cand = cur / "earwhisper-models"
            if (cand / "silero_vad.onnx").exists():
                return cand
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True, choices=["A", "E"])
    ap.add_argument("--port", type=int, default=8010)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--log-dir", required=True)
    ap.add_argument("--models-dir", default="")
    ap.add_argument("--llm-mode", default="script", choices=["script", "auto"])
    ap.add_argument("--no-ws-event-log", action="store_true")
    ap.add_argument("--wait-seconds", type=float, default=60.0)
    args = ap.parse_args()

    data_dir = Path(args.data_dir).resolve()
    log_dir = Path(args.log_dir).resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    models_dir = Path(args.models_dir).resolve() if args.models_dir else None
    if models_dir is None and os.getenv("EAR_MODELS_DIR"):
        models_dir = Path(os.environ["EAR_MODELS_DIR"])
    if models_dir is None:
        models_dir = find_compat_models(ROOT) or (ROOT / "models")

    env = os.environ.copy()
    env.update({
        "EAR_MODELS_DIR": str(models_dir),
        "EAR_DATA_DIR": str(data_dir),
        "EAR_LLM_MODE": args.llm_mode,
        "EAR_LLM_PREWARM": "0",
        "EARWHISPER_STALL_POLICY": args.policy,
        "EARWHISPER_BARGE_POLICY": "r53_b_vad_confirm",
    })
    if args.no_ws_event_log:
        env.pop("EARWHISPER_WS_EVENT_LOG", None)
    else:
        env["EARWHISPER_WS_EVENT_LOG"] = "1"

    cmd = [sys.executable, "-X", "utf8", "-m", "uvicorn", "backend.app:app",
           "--host", args.host, "--port", str(args.port)]
    server_url = f"http://{args.host}:{args.port}"
    print(f"[R8.1] 启动实验服务：policy={args.policy} url={server_url} data_dir={data_dir}", flush=True)
    print(f"[R8.1] EAR_MODELS_DIR={models_dir}", flush=True)
    proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env)
    config_snapshot = None
    try:
        deadline = time.time() + args.wait_seconds
        health = None
        while time.time() < deadline:
            if proc.poll() is not None:
                print(f"[R8.1] 服务进程提前退出 code={proc.returncode}", flush=True)
                return 1
            time.sleep(0.4)
            try:
                r = httpx.get(f"{server_url}/api/health", timeout=2)
                if r.status_code == 200:
                    health = r.json()
                    break
            except Exception:
                continue
        if health is None:
            print("[R8.1] 等待服务就绪超时", flush=True)
            proc.terminate()
            return 1
        stall = httpx.get(f"{server_url}/api/stall/status", timeout=5).json()
        actual = (health.get("stall_policy") or {}).get("name")
        barge = (health.get("barge_policy") or {}).get("name")
        config_snapshot = {
            "tool_version": "r8.1",
            "started_at": utc_now(),
            "expected_policy": args.policy,
            "actual_stall_policy": actual,
            "stall_policy": health.get("stall_policy"),
            "stall_status": stall,
            "barge_policy": health.get("barge_policy"),
            "actual_barge_policy": barge,
            "llm_mode": args.llm_mode,
            "ws_event_log": bool(env.get("EARWHISPER_WS_EVENT_LOG")),
            "data_dir": str(data_dir),
            "models_dir": str(models_dir),
            "server_url": server_url,
            "command": cmd,
            "policy_ok": actual == args.policy,
            "barge_ok": barge == "r53_b_vad_confirm",
            "models": {
                "asr": health.get("models", {}).get("asr"),
                "vad": health.get("models", {}).get("vad"),
                "tts": {k: health.get("models", {}).get("tts", {}).get(k)
                        for k in ("available", "engine", "voices", "error")},
                "speaker": {k: health.get("models", {}).get("speaker", {}).get(k)
                            for k in ("available", "error")},
                "semantic": {k: health.get("models", {}).get("semantic", {}).get(k)
                             for k in ("available", "error")},
            },
            "defaults": health.get("defaults"),
            "pid": proc.pid,
        }
        (log_dir / "server_config.json").write_text(
            json.dumps(config_snapshot, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[R8.1] 服务就绪 policy={actual} barge={barge} config={log_dir / 'server_config.json'}", flush=True)
        if not config_snapshot["policy_ok"]:
            print("[R8.1] 警告：实际策略与预期不一致，停止服务", flush=True)
            proc.terminate()
            return 2
        return proc.wait()
    except KeyboardInterrupt:
        print("\n[R8.1] 收到中断，正在停止服务……", flush=True)
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except Exception:
            proc.kill()
        return 0
    finally:
        if proc.poll() is None:
            proc.terminate()


if __name__ == "__main__":
    raise SystemExit(main())