import sys; sys.path.insert(0, ".")
import numpy as np, torch, mujoco
import robocare.learn.multifloor as mf
from robocare.learn.lift_env import G1Lift
from robocare.learn.ppo import AC
variant = sys.argv[1]
orig = mf.add_hospital
def _nh(spec, L, props=False, gap=0.02):
    b = spec.worldbody.add_body(name="elevator", pos=[30, 30, 0]); b.add_joint(name="elev_z", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1]); g = b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.1, 0.1, 0.05], mass=1); g.contype = 0; g.conaffinity = 0
if variant == "nohosp": mf.add_hospital = _nh
if variant == "noexcl":
    pass
env = mf.MF(3); s1 = (-2.65, 3.46, 4.712)
lift = AC(G1Lift.obs_dim, G1Lift.act_dim); lift.load_state_dict(torch.load("checkpoints/liftfree3/lift_v3.pt")["model"]); lift.eval()
for trial in range(3):
    env.reset_multi(s1, 0, box=True); env.goal = np.array([0.30, 0.0, 0.30]); hold_n = 0; res = "timeout"
    for i in range(250):
        with torch.no_grad(): a = lift.pi(torch.as_tensor(env._o)).numpy()
        env._o = env.advance(np.clip(a, -1, 1)); hl, gd = env.held(); hold_n = hold_n + 1 if (hl and gd < 0.08) else 0
        if env.robot_down(): res = "fell"; break
        if hold_n >= 30: res = "held"; break
    print(variant, trial, res, i, flush=True)
