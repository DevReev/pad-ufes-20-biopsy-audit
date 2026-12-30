#!/usr/bin/env python3
"""Refresh runs/paper0/p0-r1a/progress.json from the running Colab session (VM side)."""
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone

SESSION = os.environ.get("P0R1A_SESSION", "p0r1a-g")
OUT = "./medcv/runs/paper0/p0-r1a/progress.json"
LAUNCH_EPOCH = float(os.environ.get("P0R1A_LAUNCH_EPOCH", 1798562522))  # 16:42:02Z
SESSION_START_EPOCH = float(os.environ.get("P0R1A_SESSION_START_EPOCH", 1798562500))
PRIOR_GPU_H = float(os.environ.get("P0R1A_PRIOR_GPU_H", "0.62"))
TOTAL = 32231
N_SHARDS = 65

POLL = r'''
import json, os, glob
out = {}
for name, path in [("pilot","/content/r1a_all/pilot_projection.json"),("status","/content/r1a_out_all/status.json"),("boot","/content/r1a_all/bootstrap_publish.json"),("proof","/content/r1a_all/resume_proof_synthetic.json")]:
    try: out[name] = json.loads(open(path).read())
    except Exception: pass
shards = sorted(glob.glob('/content/r1a_all/shards/shard_*.npz'))
out['n_shards'] = len(shards)
out['last_done_epoch'] = max([os.path.getmtime(p) for p in shards], default=None)
try:
    out['publog'] = json.loads(open('/content/r1a_all/publish_log.json').read())[-2:]
except Exception: out['publog'] = []
try:
    out['checks_present'] = [os.path.basename(p) for p in glob.glob('/content/r1a_out_all/check_*.json')]
except Exception: out['checks_present'] = []
try: out['tail'] = open('/content/r1a_out_all/run.log','rb').read()[-600:].decode('utf-8','replace')
except Exception: pass
print('POLL ' + json.dumps(out, sort_keys=True, default=str))
'''


def main():
    import shutil
    exe = shutil.which("colab") or "~/.local/bin/colab"
    r = subprocess.run([exe, "exec", "-s", SESSION, "--timeout", "30"], input=POLL,
                       capture_output=True, text=True, timeout=90)
    line = next((l for l in (r.stdout or "").splitlines() if l.startswith("POLL ")), None)
    if not line:
        print("no POLL:", (r.stdout or "")[-300:], (r.stderr or "")[-300:])
        sys.exit(1)
    d = json.loads(line[5:])
    now = time.time()
    n_shards = int(d.get("n_shards", 0))
    # shard n images: 500 each except last shard 64 has 231
    done_img = min(TOTAL, n_shards * 500) if n_shards < N_SHARDS else TOTAL
    last = d.get("last_done_epoch") or (LAUNCH_EPOCH + 160)
    elapsed = max(1.0, last - LAUNCH_EPOCH)
    rate = done_img / elapsed if done_img else 0.0
    remaining = TOTAL - done_img
    eta_s = remaining / rate if rate > 0 else None
    now_utc = datetime.fromtimestamp(now, tz=timezone.utc)
    prog = {
        "updated_utc": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "task": "p0-r1a",
        "session": SESSION,
        "images_done": done_img,
        "images_total": TOTAL,
        "shards_done": n_shards,
        "shards_total": N_SHARDS,
        "encoders_done_images": {
            "dinov2ref": done_img, "clip": done_img, "convnext": done_img},
        "images_per_second": round(rate, 4),
        "shard_seconds_recent": (d.get("pilot") or {}).get("pilot_seconds"),
        "expected_finish_utc": (now_utc + timedelta(seconds=eta_s)).strftime(
            "%Y-%m-%dT%H:%M:%SZ") if eta_s is not None else None,
        "minutes_to_finish_extraction": round(eta_s / 60.0, 1) if eta_s is not None else None,
        "gpu_h": {
            "current_session_wall_h": round((now - SESSION_START_EPOCH) / 3600.0, 3),
            "prior_sessions_wall_h": PRIOR_GPU_H,
            "used_total_h": round(PRIOR_GPU_H + (now - SESSION_START_EPOCH) / 3600.0, 3),
            "budget_h": 7.0,
        },
        "placement": {
            "shards_0_64": "Colab session %s (T4 High-RAM, 8 vCPU); single running extraction job"
                           % SESSION,
            "kaggle": "queued >10 min; own kernels cancelled (deleted) per rule; no Kaggle shards running",
            "second_machine": "second Colab GPU session refused for high-mem T4, L4 and A100 (allocation refused); Kaggle GPU kernel queued >10 min and was deleted; Kaggle CPU helpers c1-c3 failed to publish (despite CPU check pass) and were deleted",
        },
        "pilot": d.get("pilot"),
        "recent_publish": d.get("publog"),
        "checks_present": d.get("checks_present"),
        "final_status": d.get("status"),
        "note": "Publish occurs after combine + alignment; then checks in the same script as built",
    }
    tmp = OUT + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(prog, fh, indent=2, sort_keys=True)
        fh.write("\n")
    os.replace(tmp, OUT)
    print(json.dumps({k: prog[k] for k in ("updated_utc", "images_done", "images_per_second",
                                          "minutes_to_finish_extraction",
                                          "expected_finish_utc", "gpu_h")}))


if __name__ == "__main__":
    main()
