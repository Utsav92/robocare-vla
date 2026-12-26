"""Run full deliveries with a behaviour-cloned policy (BC / VLA) controlling the arms+fingers; A* planner + frozen learned walker as before.
usage: run_delivery_vla.py N seed out.json ckpt.pt walker lift_ckpt legs.pt [trajdir]"""
import sys, json, os; sys.path.insert(0, ".")
import numpy as np, torch
from collections import Counter
from robocare.learn.mission_env import Mission
from robocare.learn.navnv import NVMap
from robocare.learn.pipeline import run_mission
from robocare.vla.model import VLA, PROP_IDX, tok, INSTRUCTIONS
from robocare.vla.data import Ego
from robocare.learn.ppo import AC
N, seed, out, ck, walker, lift_p, legs_p = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6], sys.argv[7]; trajdir = sys.argv[8] if len(sys.argv) > 8 else None
C = torch.load(ck); mode = C["mode"]; bc = mode == "bc"
model = VLA(use_image=mode in ("vla", "vla_notext"), use_text=mode in ("vla", "vla_noimg"), prop_dim=C["prop_dim"]); model.load_state_dict(C["model"]); model.eval()
LEGS = AC(64, 12); LEGS.load_state_dict(torch.load(legs_p)["model"]); LEGS.eval(); M = NVMap()
import json as _j
from scipy import ndimage as _nd
_R = _j.load(open('/Users/utsav/nvidia_assets_private/derived/floor_rects.json')); _in = np.zeros(M.inf.shape, bool)
for r in _R:
    i0, j0 = M.to_cell(r[0], r[1]); i1, j1 = M.to_cell(r[2], r[3]); _in[max(i0, 0):i1 + 1, max(j0, 0):j1 + 1] = True
_out = ~_in; M.inf = M.inf | _out; M.free_fine = M.free_fine & ~_out; M.dist = _nd.distance_transform_edt(~M.inf) * M.res
pairs = M.sample_stations(N, np.random.default_rng(seed), 8.0, 20.0); env = Mission(0, walker=walker, lift_ckpt=lift_p); ego = Ego(env); res = []
for ep, (s1, s2) in enumerate(pairs):
    instr = INSTRUCTIONS[ep % len(INSTRUCTIONS)]; tk = torch.as_tensor([tok(instr)]).long()
    def policy(phase, o, e):
        im = torch.as_tensor(ego()).permute(2, 0, 1)[None].float().div(255) if model.use_image else torch.zeros(1, 3, 64, 64)
        pr = torch.as_tensor(o)[None] if bc else torch.as_tensor(o[PROP_IDX])[None]
        with torch.no_grad(): return model(im, tk, pr)[0][0].numpy()
    traj = [] if trajdir else None; R = run_mission(env, M, s1, s2, policy, traj=traj, carry_legs=LEGS); R["ep"] = ep; R["instr"] = instr; res.append(R)
    print(ep, "OK" if R["ok"] else R["reason"], f"place err {R.get('place_err_m', float('nan')):.3f}  {R.get('secs', 0):.0f}s", flush=True)
    if trajdir: os.makedirs(trajdir, exist_ok=True); np.savez_compressed(f"{trajdir}/ep{ep}.npz", qpos=np.array(traj), s1=np.array(s1), s2=np.array(s2), ok=R["ok"])
json.dump(res, open(out, "w"), indent=1); ok = sum(r["ok"] for r in res); print(f"\n{mode} delivery: {ok}/{len(res)}"); print(Counter(r["reason"] for r in res if not r["ok"]))
