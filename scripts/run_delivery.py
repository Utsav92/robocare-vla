"""Measured end-to-end learned delivery (RL experts) in the NVIDIA-hospital collision world.
usage: run_delivery.py N seed out.json walker.pt lift.pt carry.pt place.pt retract.pt carrylegs.pt [trajdir]"""
import sys, json, os; sys.path.insert(0, ".")
import numpy as np, torch
from collections import Counter
from robocare.learn.mission_env import Mission
from robocare.learn.lift_env import G1Lift
from robocare.learn.navnv import NVMap
from robocare.learn.pipeline import run_mission
from robocare.learn.ppo import AC
N, seed, out, walker, lift_p, carry_p, place_p, retr_p, legs_p = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], *sys.argv[4:10]; trajdir = sys.argv[10] if len(sys.argv) > 10 else None
def load(p): a = AC(G1Lift.obs_dim, G1Lift.act_dim); a.load_state_dict(torch.load(p)["model"]); a.eval(); return a
P = dict(lift=load(lift_p), carry=load(carry_p), place=load(place_p), retract=load(retr_p)); LEGS = AC(64, 12); LEGS.load_state_dict(torch.load(legs_p)["model"]); LEGS.eval()
def policy(phase, o, env):
    with torch.no_grad(): return P[phase].pi(torch.as_tensor(o)).numpy()
M = NVMap(); pairs = M.sample_stations(N, np.random.default_rng(seed), 8.0, 20.0); env = Mission(0, walker=walker, lift_ckpt=lift_p); res = []
for ep, (s1, s2) in enumerate(pairs):
    traj = [] if trajdir else None; R = run_mission(env, M, s1, s2, policy, traj=traj, carry_legs=LEGS); R["ep"] = ep; res.append(R)
    print(ep, "OK" if R["ok"] else R["reason"], f"path {R.get('path_len', 0):.1f} m  place err {R.get('place_err_m', float('nan')):.3f}  coll {R.get('collisions')}  {R.get('secs', 0):.0f}s", flush=True)
    if trajdir: os.makedirs(trajdir, exist_ok=True); np.savez_compressed(f"{trajdir}/ep{ep}.npz", qpos=np.array(traj), s1=np.array(s1), s2=np.array(s2), ok=R["ok"])
json.dump(res, open(out, "w"), indent=1)
ok = sum(r["ok"] for r in res); print(f"\nlearned delivery: {ok}/{len(res)} fully succeeded"); print(Counter(r["reason"] for r in res if not r["ok"]))
