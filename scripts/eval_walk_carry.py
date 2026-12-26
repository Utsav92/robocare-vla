import sys; sys.path.insert(0, ".")
import numpy as np, torch
from robocare.learn.walk_env import G1Walk
from robocare.learn.ppo import AC
ck = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/walk/ckpt.pt"; N = int(sys.argv[2]) if len(sys.argv) > 2 else 40
ac = AC(G1Walk.obs_dim, G1Walk.act_dim); ac.load_state_dict(torch.load(ck)["model"]); ac.eval()
env = G1Walk(123, carry_poses=sys.argv[3] if len(sys.argv) > 3 else None, carry_prob=1.0); falls = 0; errs = []; lens = []
for ep in range(N):
    env.level = 1; o = env.reset(); env.cmd = np.array([np.random.uniform(0.2, 0.6), 0.0, np.random.uniform(-0.3, 0.3)]); n = 0
    while True:
        with torch.no_grad(): a = ac.pi(torch.as_tensor(o)).numpy()
        o, r, d, info = env.step(a); n += 1
        if n > 100: errs.append(abs(info["vx"] - env.cmd[0]))
        if d: break
    falls += info["fell"]; lens.append(n)
print(f"{ck}: episodes {N} falls {falls} ({100*falls/N:.0f}%) mean len {np.mean(lens):.0f}/750 mean |vx err| {np.mean(errs):.3f} m/s")
