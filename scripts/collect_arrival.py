"""Collect REAL place/retract start states from full expert deliveries (robot standing at the destination table after the learned carry + A* approach).
usage: collect_arrival.py N seed out.npz"""
import sys; sys.path.insert(0, ".")
import numpy as np, torch
from robocare.learn.mission_env import Mission
from robocare.learn.lift_env import G1Lift
from robocare.learn.navnv import NVMap
from robocare.learn.pipeline import run_mission
from robocare.learn.ppo import AC
N, seed, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
def load(p): a = AC(G1Lift.obs_dim, G1Lift.act_dim); a.load_state_dict(torch.load(p)["model"]); a.eval(); return a
P = dict(lift=load("checkpoints/liftfree3/lift_v3.pt"), carry=load("checkpoints/carry4/ckpt.pt"), place=load("checkpoints/place7/ckpt.pt"), retract=load("checkpoints/retract2/ckpt.pt"))
LEGS = AC(64, 12); LEGS.load_state_dict(torch.load("checkpoints/walk5/ckpt.pt")["model"]); LEGS.eval()
M = NVMap(); pairs = M.sample_stations(N, np.random.default_rng(seed), 8.0, 20.0); env = Mission(0, walker="checkpoints/walk3/walker_v3.pt", lift_ckpt="checkpoints/liftfree3/lift_v3.pt")
KEYS = ("qpos", "qvel", "arm_t", "fing", "last_a", "wlast", "wphase", "s2", "tw")
S = {ph: {k: [] for k in KEYS} for ph in ("place", "retract")}; seen = set()
def snap(phase, e):
    d = S[phase]; d["qpos"].append(e.d.qpos.copy()); d["qvel"].append(e.d.qvel.copy()); d["arm_t"].append(e.arm_t.copy()); d["fing"].append([e.fing_l, e.fing_r]); d["last_a"].append(e.last_a.copy())
    d["wlast"].append(e.wlast.copy()); d["wphase"].append(e.wphase); d["s2"].append(np.array(e.s2, float)); d["tw"].append(e.tw.copy())
for ep, (s1, s2) in enumerate(pairs):
    seen.clear()
    def policy(phase, o, e):
        with torch.no_grad(): return P[phase].pi(torch.as_tensor(o)).numpy()
    def on_step(phase, o, a, e):
        if phase in S and phase not in seen: seen.add(phase); snap(phase, e)
    R = run_mission(env, M, s1, s2, policy, on_step=on_step, carry_legs=LEGS, max_carry=7200)
    print(ep, "OK" if R["ok"] else R["reason"], "snaps", {k: len(v["qpos"]) for k, v in S.items()}, flush=True)
np.savez_compressed(out, **{f"{ph}_{k}": np.array(v) for ph, d in S.items() for k, v in d.items()})
