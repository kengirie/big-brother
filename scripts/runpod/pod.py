"""
Minimal RunPod controller for big-brother with a hard budget cap; several pods may run at once.

  .venv-runpod/bin/python scripts/runpod/pod.py gpus                 # list GPU types & prices
  .venv-runpod/bin/python scripts/runpod/pod.py up [GPU_TYPE] [NAME] # create a pod (refuses near the cap)
  .venv-runpod/bin/python scripts/runpod/pod.py status               # all pods + estimated spend
  .venv-runpod/bin/python scripts/runpod/pod.py ssh [NAME|ID]        # print the ssh command (default: only pod)
  .venv-runpod/bin/python scripts/runpod/pod.py watchdog             # terminate ALL pods when spend nears the cap
  .venv-runpod/bin/python scripts/runpod/pod.py down [NAME|ID|all]   # terminate pod(s) (deletes their disks)

The API key is read from the RUNPOD_API_KEY environment variable and never printed.
Spend is tracked locally in outputs/runpod_ledger.json (cost/hour x wall-clock time per pod,
rounded up to the minute). The prepaid balance on the RunPod account is the second cap.
"""

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import runpod

BUDGET_USD = float(os.environ.get("BB_RUNPOD_BUDGET_USD", "200"))
MAX_HOURS = float(os.environ.get("BB_RUNPOD_MAX_HOURS", "36"))  # per pod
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
        led = json.loads(LEDGER.read_text())
    else:
        led = {"sessions": [], "active": []}
    a = led.get("active")
    if a is None:
        led["active"] = []
    elif isinstance(a, dict):  # old single-pod format
        led["active"] = [{**a, "name": a.get("name", "pod1")}]
    led["budget_usd"] = BUDGET_USD
    return led


def save_ledger(ledger: dict) -> None:
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    tmp = LEDGER.with_suffix(".tmp")
    tmp.write_text(json.dumps(ledger, indent=1))
    tmp.replace(LEDGER)


def _pod_cost(a: dict, now: float) -> float:
    return math.ceil((now - a["start"]) / 60) / 60 * a["cost_per_hr"]  # round up to the minute


def spent(ledger: dict, now: float | None = None) -> float:
    now = now or time.time()
    return sum(s["usd"] for s in ledger["sessions"]) + sum(_pod_cost(a, now) for a in ledger["active"])


def burn_rate(ledger: dict) -> float:
    return sum(a["cost_per_hr"] for a in ledger["active"])


def ensure_ssh_key() -> str:
    if not SSH_KEY.exists():
        subprocess.run(["ssh-keygen", "-t", "ed25519", "-N", "", "-C", "big-brother-runpod", "-f", str(SSH_KEY)],
                       check=True)
    return (SSH_KEY.with_suffix(".pub")).read_text().strip()


def _find(ledger: dict, which: str | None) -> dict:
    act = ledger["active"]
    if not act:
        sys.exit("no active pod")
    if which is None:
        if len(act) > 1:
            sys.exit(f"several pods are active; name one of: {[a['name'] for a in act]}")
        return act[0]
    for a in act:
        if which in (a["id"], a["name"]):
            return a
    sys.exit(f"no active pod named {which!r}; active: {[a['name'] for a in act]}")


def cmd_gpus():
    _key()
    for g in runpod.get_gpus():
        print(json.dumps(g))


def cmd_up(gpu_type: str = "NVIDIA GeForce RTX 4090", name: str | None = None):
    _key()
    ledger = load_ledger()
    names = {a["name"] for a in ledger["active"]}
    name = name or next(f"pod{i}" for i in range(1, 100) if f"pod{i}" not in names)
    if name in names:
        sys.exit(f"a pod named {name!r} is already active")
    remaining = BUDGET_USD - spent(ledger)
    # keep at least one hour of the new total burn rate in reserve
    if remaining <= max(1.0, burn_rate(ledger) + 1.0):
        sys.exit(f"budget nearly exhausted: spent ~${spent(ledger):.2f} of ${BUDGET_USD:.2f} "
                 f"with {len(ledger['active'])} pod(s) running")
    pub = ensure_ssh_key()
    pod = runpod.create_pod(
        name=f"big-brother-{name}",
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
    ledger["active"].append({"id": pod_id, "name": name, "gpu": gpu_type, "cost_per_hr": cost, "start": time.time()})
    save_ledger(ledger)
    rate = burn_rate(ledger)
    print(f"created pod {name} ({pod_id}, {gpu_type}) at ${cost:.3f}/h; {len(ledger['active'])} pod(s) running at "
          f"${rate:.2f}/h; budget remaining ~${remaining:.2f} (~{remaining / rate:.1f} h at this rate)")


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
    print(f"spent ~${spent(ledger):.2f} of ${BUDGET_USD:.2f}; {len(ledger['active'])} pod(s) at "
          f"${burn_rate(ledger):.2f}/h")
    now = time.time()
    for a in ledger["active"]:
        info = runpod.get_pod(a["id"]) or {}
        t = _ssh_target(info)
        print(f"- {a['name']} {a['id']} {a['gpu']} ${a['cost_per_hr']:.2f}/h, "
              f"{(now - a['start']) / 3600:.1f} h, ~${_pod_cost(a, now):.2f}; "
              + (f"ssh -i {SSH_KEY} -p {t[1]} root@{t[0]}" if t else "ssh not ready"))


def cmd_ssh(which: str | None = None):
    _key()
    a = _find(load_ledger(), which)
    t = _ssh_target(runpod.get_pod(a["id"]) or {})
    if not t:
        sys.exit("ssh not ready")
    print(f"ssh -o StrictHostKeyChecking=accept-new -i {SSH_KEY} -p {t[1]} root@{t[0]}")


def _terminate(ledger: dict, a: dict) -> None:
    runpod.terminate_pod(a["id"])
    now = time.time()
    hours = math.ceil((now - a["start"]) / 60) / 60
    ledger["sessions"].append({**a, "end": now, "hours": hours, "usd": hours * a["cost_per_hr"]})
    ledger["active"] = [x for x in ledger["active"] if x["id"] != a["id"]]
    save_ledger(ledger)
    print(f"terminated {a['name']} ({a['id']}); this pod ~${hours * a['cost_per_hr']:.2f}; total ~${spent(ledger):.2f}")


def cmd_down(which: str | None = None):
    _key()
    ledger = load_ledger()
    if not ledger["active"]:
        print("no active pod")
        return
    targets = list(ledger["active"]) if which == "all" else [_find(ledger, which)]
    for a in targets:
        _terminate(ledger, a)
    # confirm with the API that the pods are gone
    alive = {p.get("id") for p in (runpod.get_pods() or [])}
    left = [a["id"] for a in targets if a["id"] in alive]
    if left:
        print(f"WARNING: still listed by the API: {left}")


def cmd_watchdog(poll: int = 60):
    _key()
    poll = int(poll)
    while True:
        ledger = load_ledger()
        if not ledger["active"]:
            print("no active pod; watchdog exits")
            return
        now = time.time()
        s = spent(ledger, now)
        # stop a bit before the cap (one poll interval of margin at the current burn rate)
        if s + burn_rate(ledger) * poll / 3600 >= BUDGET_USD:
            print(f"budget limit reached (spent ~${s:.2f}): terminating all pods", flush=True)
            for a in list(ledger["active"]):
                _terminate(ledger, a)
            return
        for a in list(ledger["active"]):
            if (now - a["start"]) / 3600 >= MAX_HOURS:
                print(f"{a['name']} ran {MAX_HOURS} h: terminating", flush=True)
                _terminate(ledger, a)
        time.sleep(poll)


if __name__ == "__main__":
    cmd, *rest = sys.argv[1:] or ["status"]
    {"gpus": cmd_gpus, "up": cmd_up, "status": cmd_status, "ssh": cmd_ssh,
     "down": cmd_down, "watchdog": cmd_watchdog}[cmd](*rest)
