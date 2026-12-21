# -*- coding: utf-8 -*-
"""依次启动 A/E 两个独立实验服务并执行真实链路合成音频冒烟测试。

每个策略使用独立端口、独立数据目录、独立日志；测试结束自动停止服务进程树。
不采集真人音频，不使用 DummyEngine，不修改默认策略或任何算法阈值。

用法：
    python run_smoke_matrix_r8_1.py --base-port 8860 \
        --root ..\\..\\..\\earwhisper-round8_1\\eval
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

HERE = Path(__file__).resolve().parent
ROOT_PKG = HERE.parents[1]  # EarWhisper/


def kill_tree(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        proc.terminate()
    try:
        proc.wait(timeout=8)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-port", type=int, default=8860)
    ap.add_argument("--root", default=str(ROOT_PKG.parents[1] / "earwhisper-round8_1" / "eval"))
    ap.add_argument("--policies", nargs="+", default=["A", "E"])
    ap.add_argument("--models-dir", default="")
    args = ap.parse_args()
    root = Path(args.root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    results = {}
    for i, policy in enumerate(args.policies):
        port = args.base_port + i
        data_dir = root / "smoke_data" / policy
        out_dir = root / f"smoke_{policy}"
        log_dir = root.parent / "logs" / f"smoke_server_{policy}"
        for d in (data_dir, out_dir, log_dir):
            d.mkdir(parents=True, exist_ok=True)
        cfg_path = log_dir / "server_config.json"
        if cfg_path.exists():
            cfg_path.unlink()
        cmd = [sys.executable, "-X", "utf8", str(HERE / "experiment_server_r8_1.py"),
               "--policy", policy, "--port", str(port), "--data-dir", str(data_dir),
               "--log-dir", str(log_dir)]
        if args.models_dir:
            cmd += ["--models-dir", args.models_dir]
        log_f = open(log_dir / "server_stdout.log", "w", encoding="utf-8")
        proc = subprocess.Popen(cmd, cwd=str(ROOT_PKG), stdout=log_f, stderr=subprocess.STDOUT)
        try:
            deadline = time.time() + 75
            server_cfg = None
            while time.time() < deadline:
                if proc.poll() is not None:
                    break
                if cfg_path.exists():
                    try:
                        server_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                        if server_cfg.get("policy_ok"):
                            break
                    except Exception:
                        pass
                time.sleep(0.4)
            if not server_cfg or not server_cfg.get("policy_ok"):
                results[policy] = {"ok": False, "error": "实验服务未就绪", "log": str(log_dir / "server_stdout.log")}
                continue
            preflight_out = root / f"preflight_{policy}.json"
            preflight_cmd = [sys.executable, "-X", "utf8", str(HERE / "preflight_r8_1.py"),
                             "--server", f"http://127.0.0.1:{port}", "--expect-policy", policy,
                             "--data-dir", str(data_dir), "--out", str(preflight_out)]
            with open(log_dir / "preflight.log", "w", encoding="utf-8") as pf:
                pcp = subprocess.run(preflight_cmd, cwd=str(ROOT_PKG), stdout=pf, stderr=subprocess.STDOUT, timeout=90)
            smoke_cmd = [sys.executable, "-X", "utf8", str(HERE / "smoke_real_chain_r8_1.py"),
                         "--server", f"http://127.0.0.1:{port}", "--policy", policy,
                         "--data-dir", str(data_dir), "--out-dir", str(out_dir),
                         "--server-pid", str(server_cfg.get("pid") or 0)]
            with open(log_dir / "smoke.log", "w", encoding="utf-8") as sf:
                cp = subprocess.run(smoke_cmd, cwd=str(ROOT_PKG), stdout=sf, stderr=subprocess.STDOUT, timeout=180)
            res_file = out_dir / "result.json"
            smoke_res = json.loads(res_file.read_text(encoding="utf-8")) if res_file.exists() else None
            results[policy] = {
                "ok": bool(cp.returncode == 0 and smoke_res and smoke_res.get("all_passed") and pcp.returncode == 0),
                "returncode": cp.returncode,
                "preflight_ok": pcp.returncode == 0,
                "preflight": str(preflight_out),
                "server_config": str(cfg_path),
                "result": str(res_file),
                "smoke_summary": (smoke_res or {}).get("summary"),
                "failed_checks": [c for c in (smoke_res or {}).get("checks", []) if not c.get("ok")],
            }
        finally:
            kill_tree(proc)
            log_f.close()
            time.sleep(0.8)
    summary = {
        "tool_version": "r8.1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "test_type": "synthetic_audio_real_model_chain",
        "policies": results,
        "all_passed": all(v.get("ok") for v in results.values()) if results else False,
    }
    out = root / "smoke_matrix_result.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"结果: {out}")
    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())