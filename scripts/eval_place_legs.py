"""Place skill alone from stored post-carry states (pipeline's 'released' criterion): legs = carry-gait (walk5) vs main walker (v3).
usage: eval_place_legs.py N seed place.pt legs(carry|v3) [snaps.npz]"""
import sys; sys.path.insert(0, ".")
import numpy as np, torch
from collections import Counter
from robocare.learn.place_env import G1Place, released
from robocare.learn.lift_env import G1Lift
from robocare.learn.ppo import AC
N, seed, ck, legs = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]; snaps = sys.argv[5] if len(sys.argv) > 5 else "checkpoints/postcarry_states.npz"
env = G1Place(seed, False, free=True, walker="checkpoints/walk3/walker_v3.pt", tz=0.69, lift_ckpt="checkpoints/liftfree3/lift_v3.pt", post_carry=("checkpoints/carry3/ckpt.pt", "checkpoints/walk5/ckpt.pt"), snaps=snaps)
ac = AC(G1Lift.obs_dim, G1Lift.act_dim); ac.load_state_dict(torch.load(ck)["model"]); ac.eval(); out = []; err = []
for ep in range(N):
    o = env.reset()
    if legs == "v3": env._ac = env._ac0
    res = "timeout"; k = 0
    for t in range(250):
        with torch.no_grad(): a = ac.pi(torch.as_tensor(o)).numpy()
        o, r, d, i = env.step(a); k = k + 1 if released(env) else 0
        if k >= 10: res = "released"; break
        if d and not i["timeout"]: res = "robot_fell" if (env.d.qpos[2] < 0.45 or env._rel_g() > -0.5) else "box_lost"; break
    out.append(res)
    if res == "released": err.append(float(np.linalg.norm(env.d.xpos[env.box][:2] - env.tw[:2])))
print(f"legs={legs} {ck}: {dict(Counter(out))} mean err cm {np.mean(err)*100 if err else float('nan'):.1f}", flush=True)
