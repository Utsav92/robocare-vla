"""Diagnose box drops: log phase, env.t, box z, finger contacts around the lift->carry hand-over. usage: dbg_drop.py N seed [bc.pt]"""
import sys, json; sys.path.insert(0, ".")
import numpy as np, torch
from robocare.learn.mission_env import Mission, TZ
from robocare.learn.navnv import NVMap
from robocare.learn.pipeline import run_mission
from robocare.vla.model import VLA
from robocare.learn.ppo import AC
N, seed = int(sys.argv[1]), int(sys.argv[2]); ck = sys.argv[3] if len(sys.argv) > 3 else "checkpoints/vla/bc.pt"
C = torch.load(ck); model = VLA(use_image=False, use_text=False, prop_dim=C["prop_dim"]); model.load_state_dict(C["model"]); model.eval()
LEGS = AC(64, 12); LEGS.load_state_dict(torch.load("checkpoints/walk5/ckpt.pt")["model"]); LEGS.eval()
M = NVMap(); pairs = M.sample_stations(N, np.random.default_rng(seed), 8.0, 20.0)
env = Mission(0, walker="checkpoints/walk3/walker_v3.pt", lift_ckpt="checkpoints/liftfree3/lift_v3.pt")
tk = torch.zeros(1, 1).long()
for ep, (s1, s2) in enumerate(pairs):
    log = []
    def policy(phase, o, e):
        with torch.no_grad(): a = model(torch.zeros(1, 3, 64, 64), tk, torch.as_tensor(o)[None])[0][0].numpy()
        c = e._contacts(); log.append((phase, e.t, float(e.d.xpos[e.box][2]), int(c["L"]), int(c["R"]), float(np.abs(a).max()), float(e.d.qpos[2])))
        return a
    R = run_mission(env, M, s1, s2, policy, carry_legs=LEGS)
    ph = [l[0] for l in log]; first_carry = ph.index("carry") if "carry" in ph else -1
    print(f"ep{ep} {R['reason'] or 'OK'} total_policy_calls={len(log)} first_carry_idx={first_carry}", flush=True)
    if R["reason"] == "box_dropped_during_carry":
        for l in log[max(first_carry - 3, 0):first_carry + 1] + log[-60::6]: print("   ", l[0], l[1], f"boxz={l[2]:.3f} L={l[3]} R={l[4]} |a|max={l[5]:.2f} pelz={l[6]:.2f}")
