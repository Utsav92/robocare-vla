"""Full deliveries where each phase uses either the BC MLP or the RL expert.  usage: run_hybrid.py N seed out.json EXPERT_PHASES(comma list, e.g. carry or lift,carry,place,retract or none) [carry_ckpt] [trajdir]"""
import sys, json, os; sys.path.insert(0, ".")
import numpy as np, torch
from collections import Counter
from robocare.learn.mission_env import Mission
from robocare.learn.lift_env import G1Lift
from robocare.learn.navnv import NVMap
from robocare.learn.pipeline import run_mission
from robocare.vla.model import VLA
from robocare.learn.ppo import AC
N, seed, out, ex = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]; ex = set(ex.split(",")) - {"none"}
carry_ck = sys.argv[5] if len(sys.argv) > 5 else "checkpoints/carry4/ckpt.pt"; trajdir = sys.argv[6] if len(sys.argv) > 6 else None
def load(p): a = AC(G1Lift.obs_dim, G1Lift.act_dim); a.load_state_dict(torch.load(p)["model"]); a.eval(); return a
EXP = dict(lift=load("checkpoints/liftfree3/lift_v3.pt"), carry=load(carry_ck), place=load("checkpoints/place7/ckpt.pt"), retract=load("checkpoints/retract2/ckpt.pt"))
C = torch.load("checkpoints/vla/bc.pt"); bc = VLA(use_image=False, use_text=False, prop_dim=C["prop_dim"]); bc.load_state_dict(C["model"]); bc.eval(); tk = torch.zeros(1, 1).long()
LEGS = AC(64, 12); LEGS.load_state_dict(torch.load("checkpoints/walk5/ckpt.pt")["model"]); LEGS.eval()
def policy(phase, o, e):
    with torch.no_grad():
        if phase in ex: return EXP[phase].pi(torch.as_tensor(o)).numpy()
        return bc(torch.zeros(1, 3, 64, 64), tk, torch.as_tensor(o)[None])[0][0].numpy()
M = NVMap(); pairs = M.sample_stations(N, np.random.default_rng(seed), 8.0, 20.0); env = Mission(0, walker="checkpoints/walk3/walker_v3.pt", lift_ckpt="checkpoints/liftfree3/lift_v3.pt"); res = []
for ep, (s1, s2) in enumerate(pairs):
    R = run_mission(env, M, s1, s2, policy, carry_legs=LEGS); R["ep"] = ep; res.append(R)
    print(ep, "OK" if R["ok"] else R["reason"], f"place err {R.get('place_err_m', float('nan')):.3f} {R.get('secs', 0):.0f}s", flush=True)
json.dump(res, open(out, "w"), indent=1); print(f"\nexpert={sorted(ex)}: {sum(r['ok'] for r in res)}/{len(res)}", Counter(r["reason"] for r in res if not r["ok"]))
