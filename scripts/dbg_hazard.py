"""Log contacts/cmd/box height during expert-carry deliveries to see what precedes a drop. usage: dbg_hazard.py N seed out.npz"""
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
M = NVMap(); pairs = M.sample_stations(N, np.random.default_rng(seed), 8.0, 20.0); env = Mission(0, walker="checkpoints/walk3/walker_v3.pt", lift_ckpt="checkpoints/liftfree3/lift_v3.pt"); D = {}
for ep, (s1, s2) in enumerate(pairs):
    log = []
    def policy(phase, o, e):
        with torch.no_grad(): a = P[phase].pi(torch.as_tensor(o)).numpy()
        if phase == "carry":
            c = e._contacts(); x, y, yaw = e.pose(); R_ = e.d.xmat[e.pel].reshape(3, 3)
            log.append([e.t, c["L"], c["R"], e.d.xpos[e.box][2], e.cmd[0], e.cmd[2], x, y, e.d.qpos[2], R_[2, 2]])
        return a
    R = run_mission(env, M, s1, s2, policy, carry_legs=LEGS); D[f"ep{ep}"] = np.array(log); D[f"r{ep}"] = np.array([R["reason"] or "OK"])
    L = np.array(log); dist = float(np.sum(np.hypot(np.diff(L[:, 6]), np.diff(L[:, 7])))) if len(L) > 2 else 0
    print(ep, R["reason"] or "OK", "carry steps", len(L), "dist walked %.1f of %.1f m" % (dist, R.get("path_len", 0)), flush=True)
np.savez(out, **D)
