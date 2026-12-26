"""usage: eval_skill.py carry|place ckpt N  -- deterministic policy, chained from the learned free-base lift end state, frozen learned walker legs."""
import sys; sys.path.insert(0, ".")
import numpy as np, torch
from robocare.learn.place_env import G1Place, G1Carry
from robocare.learn.ppo import AC
which, ck, N = sys.argv[1], sys.argv[2], int(sys.argv[3]); C = G1Carry if which == "carry" else G1Place
env = C(555, free=True, walker="checkpoints/walk3/walker_v3.pt", tz=0.69, lift_ckpt="checkpoints/liftfree3/lift_v3.pt")
ac = AC(C.obs_dim, C.act_dim); ac.load_state_dict(torch.load(ck)["model"]); ac.eval(); ok = fail = 0; skipped = 0; extra = []
for ep in range(N):
    o = env.reset()
    if not env.hold_ok: skipped += 1; continue
    while True:
        with torch.no_grad(): a = ac.pi(torch.as_tensor(o)).numpy()
        o, r, d, info = env.step(a)
        if d: break
    ok += info["vx"] > 0.5; fail += info["fell"]
    if which == "place": extra.append(np.linalg.norm(env.d.xpos[env.box][:2] - env.tw[:2]))
n = N - skipped
print(f"{which} {ck}: {n} episodes (skipped {skipped} where the lift could not pick the box) success {ok} ({100*ok/max(n,1):.0f}%) failed/dropped/fell {fail}" + (f" mean final xy error {np.mean(extra)*100:.1f} cm" if extra else ""))
