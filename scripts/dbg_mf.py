import sys; sys.path.insert(0, ".")
import numpy as np, torch
from robocare.learn.mf_pipeline import *
from robocare.learn.lift_env import G1Lift
from robocare.learn.ppo import AC
rng = np.random.default_rng(3); env = MF(3); maps = [MFMap(env, 0), MFMap(env, 1)]
s1 = sample_station(maps[0], "or_supply", rng); print("s1", s1)
o = env.reset_multi(s1, 0, box=True); print("pose", env.pose(), "z", env.d.qpos[2], "relg", env._rel_g(), "down", env.robot_down(), "box", env.d.xpos[env.box])
lift = AC(G1Lift.obs_dim, G1Lift.act_dim); lift.load_state_dict(torch.load("checkpoints/liftfree3/lift_v3.pt")["model"]); lift.eval()
for i in range(5):
    with torch.no_grad(): a = lift.pi(torch.as_tensor(o)).numpy()
    o = env.advance(a); print(i, "z", round(float(env.d.qpos[2]), 3), "relg", round(float(env._rel_g()), 2), "box", np.round(env.d.xpos[env.box], 2), "held", env.held(), "ncon", env.d.ncon)
print("---- pipeline")
s2 = sample_station(maps[1], "room_201", rng); print("s2", s2)
o = env.reset_multi(s1, 0, box=True, table2=s2, table2_floor=1); print("z", env.d.qpos[2], "down", env.robot_down(), "fz", env.fz)
for i in range(3):
    with torch.no_grad(): a = lift.pi(torch.as_tensor(env._o)).numpy()
    env._o = env.advance(np.clip(a, -1, 1)); print(i, round(float(env.d.qpos[2]), 3), env.robot_down(), round(float(env._rel_g()), 2), "box z", round(float(env.d.xpos[env.box][2]), 2))
print("---- full lift loop")
env.reset_multi(s1, 0, box=True, table2=s2, table2_floor=1); env.goal = np.array([0.30, 0.0, 0.30]); hold_n = 0
for i in range(250):
    with torch.no_grad(): a = lift.pi(torch.as_tensor(env._o)).numpy()
    env._o = env.advance(np.clip(a, -1, 1)); hl, gd = env.held(); hold_n = hold_n + 1 if (hl and gd < 0.08) else 0
    if i % 25 == 0 or env.robot_down(): print(i, "z", round(float(env.d.qpos[2]), 3), "down", env.robot_down(), "relg", round(float(env._rel_g()), 2), "held", hl, round(float(gd), 3), "hold", hold_n)
    if env.robot_down() or hold_n >= 30: break
