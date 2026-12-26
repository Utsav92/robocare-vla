"""Collect demonstrations: run the RL experts through full deliveries; keep only the SUCCESSFUL episodes.
usage: collect_demos.py N seed out.npz walker lift carry place"""
import sys; sys.path.insert(0, ".")
import numpy as np, torch
from robocare.learn.mission_env import Mission
from robocare.learn.lift_env import G1Lift
from robocare.learn.navnv import NVMap
from robocare.learn.pipeline import run_mission
from robocare.learn.ppo import AC
from robocare.vla.data import Ego
from robocare.vla.model import INSTRUCTIONS, tok, PHASES
N, seed, out, walker, lift_p, carry_p, place_p, retr_p, legs_p = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], *sys.argv[4:10]
def load(p): a = AC(G1Lift.obs_dim, G1Lift.act_dim); a.load_state_dict(torch.load(p)["model"]); a.eval(); return a
P = dict(lift=load(lift_p), carry=load(carry_p), place=load(place_p), retract=load(retr_p)); LEGS = AC(64, 12); LEGS.load_state_dict(torch.load(legs_p)["model"]); LEGS.eval()
def policy(phase, o, env):
    with torch.no_grad(): return P[phase].pi(torch.as_tensor(o)).numpy()
M = NVMap(); rng = np.random.default_rng(seed); env = Mission(0, walker=walker, lift_ckpt=lift_p); ego = Ego(env); D = dict(img=[], obs=[], act=[], phase=[], ep=[], instr=[]); kept = tried = 0
while tried < N:
    pair = M.sample_stations(1, rng, 8.0, 20.0)[0]; tried += 1; buf = []; instr = int(rng.integers(len(INSTRUCTIONS))); cnt = [0]
    def on_step(phase, o, a, e):
        cnt[0] += 1
        if cnt[0] % 4 == 0 or phase != "carry" and cnt[0] % 2 == 0: buf.append((ego(), o.copy(), np.clip(a, -1, 1).astype(np.float32), PHASES.index(phase)))
    R = run_mission(env, M, pair[0], pair[1], policy, on_step=on_step, carry_legs=LEGS)
    print(f"try {tried}: {'OK' if R['ok'] else R['reason']}  kept {kept}", flush=True)
    good = {0: R["stage"] in ("carry", "place"), 1: "stop_err_m" in R, 2: bool(R.get("released")), 3: bool(R["ok"])}       # keep a skill's samples only if that skill SUCCEEDED in this episode
    n0 = len(D["act"])
    for im, o, a, ph in buf:
        if good.get(ph): D["img"].append(im); D["obs"].append(o); D["act"].append(a); D["phase"].append(ph); D["ep"].append(tried); D["instr"].append(instr)
    kept += R["ok"]; stats = D.setdefault("_", {})
D.pop("_", None); np.savez_compressed(out, **{k: np.array(v) for k, v in D.items()}, tried=tried, kept=kept); print("saved", len(D["act"]), "samples from", tried, "expert episodes; full expert successes", kept, "; per-phase counts", np.bincount(np.array(D["phase"]), minlength=4))
