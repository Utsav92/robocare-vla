import sys; sys.path.insert(0, ".")
import numpy as np, torch
from robocare.learn.mission_place import MissionPlace
from robocare.learn.lift_env import G1Lift
from robocare.learn.ppo import AC
env = MissionPlace(0, randomize=False, arrivals="results/fix/arrivals_all.npz", phase="place", walker="checkpoints/walk3/walker_v3.pt", lift_ckpt="checkpoints/liftfree3/lift_v3.pt")
ac = AC(G1Lift.obs_dim, G1Lift.act_dim); ac.load_state_dict(torch.load(sys.argv[1])["model"]); ac.eval()
for ep in range(6):
    o = env.reset(); print("--- ep", ep, "pelvis-to-station fwd/lat:", end=" ")
    p = env.d.xpos[env.pel]; R = env.d.xmat[env.pel].reshape(3, 3); s2 = env.s2; dirv = np.array([np.cos(s2[2]), np.sin(s2[2])]); rel = p[:2] - s2[:2]; print(round(float(rel @ dirv), 3), round(float(rel @ [-dirv[1], dirv[0]]), 3), "yaw err", round(float(np.arctan2(R[1,0],R[0,0]) - s2[2]), 2), "tw rel", np.round(env._rel(env.tw), 2), "box rel", np.round(env._rel(env.d.xpos[env.box]), 2))
    for t in range(250):
        with torch.no_grad(): a = ac.pi(torch.as_tensor(o)).numpy()
        o, r, d, i = env.step(a)
        if t % 10 == 0 or d:
            c = env._contacts(); b = env.d.xpos[env.box]; print(f"  t{t:3d} box_dz={b[2]-env.rest:+.3f} dxy={np.linalg.norm(b[:2]-env.tw[:2]):.3f} L={c['L']} R={c['R']} pelz={env.d.qpos[2]:.2f} tilt={np.degrees(np.arccos(np.clip(env.d.xmat[env.pel][8],-1,1))):.0f} fing={env.fing_l:.2f},{env.fing_r:.2f}")
        if d: print("  done fell/lost", i["fell"]); break
