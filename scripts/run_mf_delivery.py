"""Multi-floor learned delivery.  usage: run_mf_delivery.py N seed out.json [trajdir]"""
import sys, json; sys.path.insert(0, ".")
import numpy as np, torch
from robocare.learn.mf_pipeline import *
from robocare.learn.lift_env import G1Lift
from robocare.learn.ppo import AC
N, seed, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; trajdir = sys.argv[4] if len(sys.argv) > 4 else None
def load(p): a = AC(G1Lift.obs_dim, G1Lift.act_dim); a.load_state_dict(torch.load(p)["model"]); a.eval(); return a
P = dict(lift=load("checkpoints/liftfree3/lift_v3.pt"), carry=load("checkpoints/carry3/ckpt.pt"), place=load("checkpoints/place7/place_v7.pt"), retract=load("checkpoints/retract2/ckpt.pt"))
LEGS = AC(64, 12); LEGS.load_state_dict(torch.load("checkpoints/walk5/ckpt.pt")["model"]); LEGS.eval()
def policy(phase, o, env):
    with torch.no_grad(): return P[phase].pi(torch.as_tensor(o)).numpy()
rng = np.random.default_rng(seed); env = MF(seed); maps = [MFMap(env, 0), MFMap(env, 1)]
R0 = ["supply_room", "pharmacy", "storage_g", "laboratory", "or_supply", "linen_room"]; R1 = [f"room_{n}" for n in (201, 202, 203, 204, 205, 206, 207, 208, 209)]
import os
if os.environ.get("NEAR"): R0 = ["housekeeping_g", "storage_g"]; R1 = ["room_206", "med_closet_1"]
res = []
for ep in range(N):
    rec = {"qpos": [], "car": []}; R = run_mf_delivery(env, maps, str(rng.choice(R0)), str(rng.choice(R1)), policy, LEGS, rng, rec)
    R = {k: (v if not isinstance(v, (np.floating, np.integer, tuple)) else (list(map(float, v)) if isinstance(v, tuple) else float(v))) for k, v in R.items()}; res.append(R)
    print(ep, "OK" if R["ok"] else R["reason"], R["room1"], "->", R["room2"], "stage", R["stage"], "place_err", R.get("place_err_m"), "secs", round(R.get("secs", 0)), flush=True)
    if trajdir: import os; os.makedirs(trajdir, exist_ok=True); np.savez_compressed(f"{trajdir}/ep{ep}.npz", qpos=np.array(rec["qpos"], np.float32), car=np.array(rec["car"], np.float32), ok=R["ok"])
json.dump(res, open(out, "w"), indent=1); from collections import Counter
print("multi-floor learned delivery:", sum(r["ok"] for r in res), "/", len(res), Counter(r["reason"] for r in res if not r["ok"]))
