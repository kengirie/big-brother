"""
Minimal RunPod controller for big-brother with a hard budget cap.

  .venv-runpod/bin/python scripts/runpod/pod.py gpus            # list GPU types & prices
  .venv-runpod/bin/python scripts/runpod/pod.py up [GPU_TYPE]   # create a pod (refuses if budget is used up)
  .venv-runpod/bin/python scripts/runpod/pod.py status          # pod info + estimated spend
  .venv-runpod/bin/python scripts/runpod/pod.py ssh             # print the ssh command
  .venv-runpod/bin/python scripts/runpod/pod.py watchdog        # terminate when spend >= cap or max hours
  .venv-runpod/bin/python scripts/runpod/pod.py down            # terminate the pod (deletes its disk)

The API key is read from the RUNPOD_API_KEY environment variable and never printed.
Spend is tracked locally in outputs/runpod_ledger.json (cost/hour x wall-clock time,
conservatively rounded up). The prepaid balance on the RunPod account is the
second, independent cap.
"""

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import runpod

BUDGET_USD = float(os.environ.get("BB_RUNPOD_BUDGET_USD", "20"))
MAX_HOURS = float(os.environ.get("BB_RUNPOD_MAX_HOURS", "24"))
LEDGER = Path("outputs/runpod_ledger.json")
SSH_KEY = Path.home() / ".ssh" / "runpod_bigbrother"
# RunPod's official PyTorch image (CUDA). Models are downloaded from official HF orgs on the pod.
IMAGE = os.environ.get("BB_RUNPOD_IMAGE", "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04")


def _key() -> str:
    k = os.environ.get("RUNPOD_API_KEY")
    if not k:
        sys.exit("RUNPOD_API_KEY is not set (set it in your shell; do not paste it into chat).")
    runpod.api_key = k
    return k


def load_ledger() -> dict:
    if LEDGER.exists():
        return json.loads(LEDGER.read_text())
    return {"budget_usd": BUDGET_USD, "sessions": [], "active": None}


def save_ledger(ledger: dict) -> None:
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    LEDGER.write_text(json.dumps(ledger, indent=1))


def spent(ledger: dict, now: float | None = None) -> float:
    now = now or time.time()
    total = sum(s["usd"] for s in ledger["sessions"])
    a = ledger.get("active")
    if a:
        hours = (now - a["start"]) / 3600
        total += math.ceil(hours * 60) / 60 * a["cost_per_hr"]  # round up to the minute
    return total


def ensure_ssh_key() -> str:
    if not SSH_KEY.exists():
        subprocess.run(["ssh-keygen", "-t", "ed25519", "-N", "", "-C", "big-brother-runpod", "-f", str(SSH_KEY)], check=True)
    return (SSH_KEY.with_suffix(".pub")).read_text().strip()


def cmd_gpus():
    _key()
    for g in runpod.get_gpus():
        print(json.dumps(g))


def cmd_up(gpu_type: str = "NVIDIA GeForce RTX 4090"):
    _key()
    ledger = load_ledger()
    if ledger.get("active"):
        sys.exit(f"a pod is already active: {ledger['active']['id']}")
    remaining = BUDGET_USD - spent(ledger)
    if remaining <= 1.0:
        sys.exit(f"budget exhausted: spent ~${spent(ledger):.2f} of ${BUDGET_USD:.2f}")
    pub = ensure_ssh_key()
    pod = runpod.create_pod(
        name="big-brother",
        image_name=IMAGE,
        gpu_type_id=gpu_type,
        cloud_type="SECURE",
        start_ssh=True,
        gpu_count=1,
        container_disk_in_gb=120,
        volume_in_gb=0,  # no persistent volume: everything is deleted on terminate
        ports="22/tcp",
        env={"PUBLIC_KEY": pub},
    )
    pod_id = pod.get("id")
    cost = float(pod.get("cost") or pod.get("costPerHr") or pod.get("adjustedCostPerHr") or 0) or None
    if cost is None:
        info = runpod.get_pod(pod_id) or {}
        cost = float(info.get("cost") or info.get("costPerHr") or info.get("adjustedCostPerHr") or 0) or 1.0
    ledger["active"] = {"id": pod_id, "gpu": gpu_type, "cost_per_hr": cost, "start": time.time()}
    save_ledger(ledger)
    print(f"created pod {pod_id} ({gpu_type}) at ${cost:.3f}/h; budget remaining ~${remaining:.2f} "
          f"(~{remaining / cost:.1f} h)")


def _ssh_target(info: dict) -> tuple[str, int] | None:
    # Accept both REST and GraphQL shapes.
    ip = info.get("publicIp")
    ports = info.get("portMappings") or {}
    if ip and "22" in {str(k) for k in ports}:
        return ip, int(ports.get("22") or ports.get(22))
    rt = info.get("runtime") or {}
    for p in rt.get("ports") or []:
        # REST v2: {"ip", "private", "public", "type"}; GraphQL: {"ip", "privatePort", "publicPort", "isIpPublic"}
        priv = p.get("private", p.get("privatePort"))
        pub = p.get("public", p.get("publicPort"))
        if priv == 22 and pub and p.get("type", "tcp") == "tcp" and p.get("isIpPublic", True):
            return p["ip"], int(pub)
    return None


def cmd_status():
    _key()
    ledger = load_ledger()
    print(f"spent ~${spent(ledger):.2f} of ${BUDGET_USD:.2f}")
    a = ledger.get("active")
    if not a:
        print("no active pod"); return
    info = runpod.get_pod(a["id"]) or {}
    print(json.dumps({k: info.get(k) for k in ("id", "cloud", "cost", "image")}, indent=1))
    t = _ssh_target(info)
    print("ssh:", f"ssh -i {SSH_KEY} -p {t[1]} root@{t[0]}" if t else "(not ready yet)")


def cmd_ssh():
    _key()
    a = load_ledger().get("active")
    if not a:
        sys.exit("no active pod")
    t = _ssh_target(runpod.get_pod(a["id"]) or {})
    if not t:
        sys.exit("ssh not ready")
    print(f"ssh -o StrictHostKeyChecking=accept-new -i {SSH_KEY} -p {t[1]} root@{t[0]}")


def cmd_down():
    _key()
    ledger = load_ledger()
    a = ledger.get("active")
    if not a:
        print("no active pod"); return
    runpod.terminate_pod(a["id"])
    now = time.time()
    hours = math.ceil((now - a["start"]) / 60) / 60
    ledger["sessions"].append({**a, "end": now, "hours": hours, "usd": hours * a["cost_per_hr"]})
    ledger["active"] = None
    save_ledger(ledger)
    print(f"terminated {a['id']}; this session ~${hours * a['cost_per_hr']:.2f}; total ~${spent(ledger):.2f}")


def cmd_watchdog(poll: int = 60):
    _key()
    while True:
        ledger = load_ledger()
        a = ledger.get("active")
        if not a:
            print("no active pod; watchdog exits"); return
        s = spent(ledger)
        hours = (time.time() - a["start"]) / 3600
        # Stop a bit before the cap (one poll interval of margin).
        if s + a["cost_per_hr"] * poll / 3600 >= BUDGET_USD or hours >= MAX_HOURS:
            print(f"budget/time limit reached (spent ~${s:.2f}, {hours:.1f} h): terminating", flush=True)
            cmd_down(); return
        time.sleep(poll)


if __name__ == "__main__":
    cmd, *rest = sys.argv[1:] or ["status"]
    {"gpus": cmd_gpus, "up": cmd_up, "status": cmd_status, "ssh": cmd_ssh,
     "down": cmd_down, "watchdog": cmd_watchdog}[cmd](*rest)
