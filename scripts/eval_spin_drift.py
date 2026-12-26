import sys; sys.path.insert(0, ".")
import numpy as np, torch
from robocare.learn.place_env import G1CarryLong
from robocare.learn.ppo import AC
from robocare.learn.lift_env import G1Lift
import robocare.learn.mission_env as me
G1CarryLong.pose = me.Mission.pose
G1CarryLong.T = 600; sg = float(sys.argv[1]); G1CarryLong._newcmd = lambda self: setattr(self, "cmd", np.array([0.0, 0.0, sg * 0.4]))
env = G1CarryLong(9, free=True, walker="checkpoints/walk3/walker_v3.pt", carry_legs="checkpoints/walk5/ckpt.pt", tz=0.69, lift_ckpt="checkpoints/liftfree3/lift_v3.pt")
ac = AC(G1Lift.obs_dim, G1Lift.act_dim); ac.load_state_dict(torch.load("checkpoints/carry3/ckpt.pt")["model"]); ac.eval()
for ep in range(6):
    o = env.reset(); p0 = env.d.xpos[env.pel][:2].copy(); y0 = env.pose()[2]; tr = []
    for t in range(450):
        with torch.no_grad(): a = ac.pi(torch.as_tensor(o)).numpy()
        o, r, d, i = env.step(a); R_ = env.d.xmat[env.pel].reshape(3, 3); tr.append(env.d.xpos[env.pel][:2] - p0)
        if d: break
    x, y, yw = env.pose(); tr = np.array(tr); print("spin", sg, "ep", ep, "turned", round(float(np.degrees(((yw - y0 + np.pi) % (2*np.pi)) - np.pi)), 0) if False else round(float(yw - y0), 2), "rad; drift end", np.round(tr[-1], 2), "max |drift|", round(float(np.abs(tr).max()), 2), "steps", t + 1, flush=True)
