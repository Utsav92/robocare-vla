import sys; sys.path.insert(0, ".")
import numpy as np, torch, mujoco
from robocare.learn.place_env import G1CarryLong
from robocare.learn.ppo import AC
from robocare.learn.lift_env import G1Lift
G1CarryLong.T = 7000; env = G1CarryLong(5, free=True, walker="checkpoints/walk3/walker_v3.pt", carry_legs="checkpoints/walk5/ckpt.pt", tz=0.69, lift_ckpt="checkpoints/liftfree3/lift_v3.pt")
ac = AC(G1Lift.obs_dim, G1Lift.act_dim); ac.load_state_dict(torch.load("checkpoints/carry3/ckpt.pt")["model"]); ac.eval(); f6 = np.zeros(6)
for ep in range(3):
    o = env.reset(); log = []
    for t in range(7000):
        with torch.no_grad(): a = ac.pi(torch.as_tensor(o)).numpy()
        o, r, d, i = env.step(a)
        FL = FR = 0.0
        for k in range(env.d.ncon):
            c = env.d.contact[k]; gs = {c.geom1, c.geom2}
            if env.bg in gs:
                mujoco.mj_contactForce(env.m, env.d, k, f6); o_g = (gs - {env.bg}).pop()
                if o_g in env.hand_geoms["L"]: FL += abs(f6[0])
                if o_g in env.hand_geoms["R"]: FR += abs(f6[0])
        if t % 1000 == 0: log.append((t, round(FL, 1), round(FR, 1)))
        if d: break
    print("ep", ep, "ended at", t, "fell" if i["fell"] else "ok", log[:10], flush=True)
