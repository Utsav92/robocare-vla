import sys; sys.path.insert(0, ".")
import numpy as np, torch
from robocare.learn.lift_env import G1Lift
from robocare.learn.ppo import AC
ck = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/liftfree3/lift_v3.pt"; N = int(sys.argv[2]) if len(sys.argv) > 2 else 50
ac = AC(G1Lift.obs_dim, G1Lift.act_dim); ac.load_state_dict(torch.load(ck)["model"]); ac.eval()
env = G1Lift(321, free=True, walker="checkpoints/walk3/walker_v3.pt", tz=0.69); succ = 0; drops = 0; peak = []; ts = []
for ep in range(N):
    o = env.reset(); mz = 0
    while True:
        with torch.no_grad(): a = ac.pi(torch.as_tensor(o)).numpy()
        o, r, d, info = env.step(a); mz = max(mz, env.d.xpos[env.box][2] - (0.74 + 0.09))
        if d: break
    ok = env.hold >= 50; succ += ok; drops += info["fell"]; peak.append(mz); ts.append(env.t)
print(f"{ck}: episodes {N} success(held at carry pose 50 steps, both hands, friction only) {succ} ({100*succ/N:.0f}%) box-lost-or-fell {drops} mean peak lift {np.mean(peak)*100:.1f} cm")
