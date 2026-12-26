"""Evaluate the learned-skill chain (RL experts) on full deliveries; records failure reason, path length and times.
usage: eval_expert.py N seed out.json dmin dmax lift carry place retract legs [walker]"""
import sys, json; sys.path.insert(0, ".")
import numpy as np, torch
from robocare.learn.mission_env import Mission
from robocare.learn.lift_env import G1Lift
from robocare.learn.navnv import NVMap
from robocare.learn.pipeline import run_mission
from robocare.learn.ppo import AC
N, seed, out, dmin, dmax, lift_p, carry_p, place_p, retr_p, legs_p = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], float(sys.argv[4]), float(sys.argv[5]), *sys.argv[6:11]
walker = sys.argv[11] if len(sys.argv) > 11 else "checkpoints/walk3/walker_v3.pt"
def load(p): a = AC(G1Lift.obs_dim, G1Lift.act_dim); a.load_state_dict(torch.load(p)["model"]); a.eval(); return a
P = dict(lift=load(lift_p), carry=load(carry_p), place=load(place_p), retract=load(retr_p)); LEGS = AC(64, 12); LEGS.load_state_dict(torch.load(legs_p)["model"]); LEGS.eval()
def policy(phase, o, env):
    with torch.no_grad(): return P[phase].pi(torch.as_tensor(o)).numpy()
M = NVMap(); rng = np.random.default_rng(seed); env = Mission(0, walker=walker, lift_ckpt=lift_p); res = []
pairs = M.sample_stations(N, rng, dmin, dmax)
for ep, (s1, s2) in enumerate(pairs):
    R = run_mission(env, M, s1, s2, policy, carry_legs=LEGS); R["ep"] = ep; res.append(R)
    print(ep, "OK" if R["ok"] else R["reason"], f"path {R.get('path_len', 0):.1f} steps {R.get('steps')} err {R.get('place_err_m')}", flush=True); json.dump(res, open(out, "w"), indent=1, default=float)
from collections import Counter; print(f"{sum(r['ok'] for r in res)}/{len(res)}", Counter(r['reason'] for r in res if not r['ok']))
