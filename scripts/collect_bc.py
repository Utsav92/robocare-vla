"""Expert iteration data: roll out the current state-only BC policy (plus small action noise), keep each skill's samples only if that skill succeeded in the episode.
usage: collect_bc.py N seed out.npz bc.pt noise [dmin dmax]"""
import sys; sys.path.insert(0, ".")
import numpy as np, torch
from robocare.learn.mission_env import Mission
from robocare.learn.navnv import NVMap
from robocare.learn.pipeline import run_mission
from robocare.learn.ppo import AC
from robocare.vla.model import VLA, PHASES
N, seed, out, bc_p, noise = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4], float(sys.argv[5]); dmin = float(sys.argv[6]) if len(sys.argv) > 6 else 8.0; dmax = float(sys.argv[7]) if len(sys.argv) > 7 else 20.0
import os; STRICT = bool(os.environ.get("STRICT")); C = torch.load(bc_p); bc = VLA(use_image=False, use_text=False, prop_dim=C["prop_dim"]); bc.load_state_dict(C["model"]); bc.eval(); tk = torch.zeros(1, 1).long()
LEGS = AC(64, 12); LEGS.load_state_dict(torch.load("checkpoints/walk5/ckpt.pt")["model"]); LEGS.eval(); rng = np.random.default_rng(seed + 999)
def policy(phase, o, e):
    with torch.no_grad(): a = bc(torch.zeros(1, 3, 64, 64), tk, torch.as_tensor(o)[None])[0][0].numpy()
    return np.clip(a + rng.normal(0, noise, a.shape), -1, 1) if noise > 0 else a
M = NVMap(); pairs = M.sample_stations(N, np.random.default_rng(seed), dmin, dmax); env = Mission(0, walker="checkpoints/walk3/walker_v3.pt", lift_ckpt="checkpoints/liftfree3/lift_v3.pt")
D = dict(obs=[], act=[], phase=[], ep=[]); kept = 0; reasons = {}
for t, (s1, s2) in enumerate(pairs):
    buf = []; cnt = [0]
    def on_step(phase, o, a, e):
        cnt[0] += 1
        if cnt[0] % 4 == 0 or phase != "carry" and cnt[0] % 2 == 0: buf.append((o.copy(), np.clip(a, -1, 1).astype(np.float32), PHASES.index(phase)))
    R = run_mission(env, M, s1, s2, policy, on_step=on_step, carry_legs=LEGS); kept += R["ok"]; reasons[R["reason"]] = reasons.get(R["reason"], 0) + 1
    good = {k: bool(R["ok"]) for k in range(4)} if STRICT else {0: R["stage"] in ("carry", "place"), 1: "stop_err_m" in R, 2: bool(R.get("released")), 3: bool(R["ok"])}
    for o, a, ph in buf:
        if good.get(ph): D["obs"].append(o); D["act"].append(a); D["phase"].append(ph); D["ep"].append(seed * 1000 + t)
    print(t, "OK" if R["ok"] else R["reason"], f"kept {kept}", flush=True)
np.savez_compressed(out, **{k: np.array(v) for k, v in D.items()}, tried=len(pairs), kept=kept); print("saved", len(D["act"]), "samples;", kept, "/", len(pairs), reasons)
