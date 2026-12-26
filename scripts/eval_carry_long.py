"""Long flat-ground carry: usage eval_carry_long.py arms.pt legs.pt T n seed   (lift with walker v3, then carry with random commands, deterministic policies)"""
import sys; sys.path.insert(0, ".")
import numpy as np, torch
from robocare.learn.place_env import G1CarryLong
from robocare.learn.ppo import AC
from robocare.learn.lift_env import G1Lift
arms, legs, T, n, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
G1CarryLong.T = T; env = G1CarryLong(seed, free=True, walker="checkpoints/walk3/walker_v3.pt", carry_legs=legs, tz=0.69, lift_ckpt="checkpoints/liftfree3/lift_v3.pt")
ac = AC(G1Lift.obs_dim, G1Lift.act_dim); ac.load_state_dict(torch.load(arms)["model"]); ac.eval(); res = []
for ep in range(n):
    o = env.reset()
    if not env.hold_ok: continue
    for t in range(T):
        with torch.no_grad(): a = ac.pi(torch.as_tensor(o)).numpy()
        o, r, d, i = env.step(a)
        if d: break
    res.append(t + 1 if i["fell"] else T)
print(f"RESULT {arms} {legs} T={T}: survived full {sum(x >= T for x in res)}/{len(res)}, mean steps {np.mean(res):.0f}", flush=True)
