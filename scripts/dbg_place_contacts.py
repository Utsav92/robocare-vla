import sys; sys.path.insert(0, ".")
import numpy as np, torch, mujoco
from robocare.learn.mission_place import MissionPlace
from robocare.learn.lift_env import G1Lift
from robocare.learn.ppo import AC
env = MissionPlace(0, randomize=False, arrivals="results/fix/arrivals_all.npz", phase="place", walker="checkpoints/walk3/walker_v3.pt", lift_ckpt="checkpoints/liftfree3/lift_v3.pt")
ac = AC(G1Lift.obs_dim, G1Lift.act_dim); ac.load_state_dict(torch.load(sys.argv[1])["model"]); ac.eval(); m = env.m
for ep in range(8):
    o = env.reset()
    for t in range(120):
        with torch.no_grad(): a = ac.pi(torch.as_tensor(o)).numpy()
        o, r, d, i = env.step(a)
    if ep < 2: continue
    b = env.d.xpos[env.box]; Rb=env.d.xmat[env.box].reshape(3,3); print("box tilt deg", round(float(np.degrees(np.arccos(np.clip(Rb[2,2],-1,1)))),1), "box yaw rel table", round(float(np.degrees(np.arctan2(Rb[1,0],Rb[0,0])-env.s2[2])),1)); print("ep", ep, "box", np.round(b, 3), "rest", round(env.rest, 3), "tw", np.round(env.tw, 3))
    s2 = env.s2; print(" table mocap", np.round(env.d.mocap_pos[env.mb[1]], 3), " station", np.round(s2, 3), "pelvis", np.round(env.d.xpos[env.pel], 3))
    names = {}
    for k in range(env.d.ncon):
        c = env.d.contact[k]
        if m.geom_bodyid[c.geom1] == env.box or m.geom_bodyid[c.geom2] == env.box:
            other = c.geom2 if m.geom_bodyid[c.geom1] == env.box else c.geom1
            nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[other]); names[nm] = names.get(nm, 0) + 1
    print(" box contacts by body:", names)
