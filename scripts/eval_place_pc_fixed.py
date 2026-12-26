"""Place policy evaluated from POST-CARRY states: usage eval_place_pc.py ckpt N"""
import sys; sys.path.insert(0, ".")
import numpy as np, torch
from collections import Counter
from robocare.learn.place_env import G1Place, released
from robocare.learn.ppo import AC
e = G1Place(31, randomize=False, free=True, walker="checkpoints/walk3/walker_v3.pt", tz=0.69, lift_ckpt="checkpoints/liftfree3/lift_v3.pt", post_carry=("checkpoints/carry3/ckpt.pt", "checkpoints/walk5/ckpt.pt"), snaps="checkpoints/postcarry_states.npz")
ac = AC(G1Place.obs_dim, G1Place.act_dim); ac.load_state_dict(torch.load(sys.argv[1])["model"]); ac.eval(); out = []; err = []
for ep in range(int(sys.argv[2])):
    o = e.reset(); res = "timeout"; k = 0
    for t in range(250):
        with torch.no_grad(): a = ac.pi(torch.as_tensor(o)).numpy()
        o, r, d, i = e.step(a); k = k + 1 if released(e) else 0
        if k >= 10: res = "released"; break
        if d and not i["timeout"]: res = "robot_fell" if (e.d.qpos[2] < 0.45 or e._rel_g() > -0.5) else "box_lost"; break
    out.append(res)
    if res == "released": err.append(float(np.linalg.norm(e.d.xpos[e.box][:2] - e.tw[:2])))
print(sys.argv[1], dict(Counter(out)), "mean xy err cm", round(float(np.mean(err)) * 100, 1) if err else None)
