"""Deterministic eval of a carry-gait legs policy with the frozen learned carry-arm policy: usage eval_carrylegs.py ckpt N"""
import sys; sys.path.insert(0, ".")
import numpy as np, torch
from robocare.learn.place_env import G1CarryLegs
from robocare.learn.ppo import AC
ck, N = sys.argv[1], int(sys.argv[2])
env = G1CarryLegs(909, free=True, walker="checkpoints/walk3/walker_v3.pt", tz=0.69, lift_ckpt="checkpoints/liftfree3/lift_v3.pt", carry_ckpt="checkpoints/carry3/ckpt.pt")
ac = AC(64, 12); ac.load_state_dict(torch.load(ck)["model"]); ac.eval(); ok = 0; n = 0; dist = []
for ep in range(N):
    o = env.reset()
    if not env.hold_ok: continue
    n += 1; p0 = env.d.xpos[env.pel][:2].copy()
    for t in range(600):
        with torch.no_grad(): a = ac.pi(torch.as_tensor(o)).numpy()
        o, r, d, i = env.step(a)
        if d: break
    ok += not i["fell"]; dist.append(np.linalg.norm(env.d.xpos[env.pel][:2] - p0))
print(f"{ck}: {n} episodes of 12 s with random walking commands, held the box and stayed upright in {ok} ({100*ok/n:.0f}%), mean distance walked {np.mean(dist):.1f} m")
