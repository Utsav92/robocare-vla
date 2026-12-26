"""Place (or retract) policy from REAL arrival states.  usage: eval_place_arr.py N seed ckpt arrivals.npz [phase]"""
import sys; sys.path.insert(0, ".")
import numpy as np, torch
from collections import Counter
from robocare.learn.mission_place import MissionPlace
from robocare.learn.place_env import G1Place, released
from robocare.learn.lift_env import G1Lift
from robocare.learn.ppo import AC
N, seed, ck, arr = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]; phase = sys.argv[5] if len(sys.argv) > 5 else "place"
env = MissionPlace(seed, randomize=False, arrivals=arr, phase=phase, walker="checkpoints/walk3/walker_v3.pt", lift_ckpt="checkpoints/liftfree3/lift_v3.pt")
ac = AC(G1Lift.obs_dim, G1Lift.act_dim); ac.load_state_dict(torch.load(ck)["model"]); ac.eval(); out = []; err = []; hz = []
for ep in range(N):
    o = env.reset(); res = "timeout"; k = 0
    for t in range(250):
        with torch.no_grad(): a = ac.pi(torch.as_tensor(o)).numpy()
        o, r, d, i = env.step(a)
        if phase == "retract":
            if i["vx"] > 0.5: res = "retracted"; break
            if d and not i["timeout"]: res = "robot_fell" if (env.d.qpos[2] < 0.45 or env._rel_g() > -0.5) else "box_lost"; break
            continue
        k = k + 1 if released(env) else 0
        if k >= 10: res = "released"; break
        if d and not i["timeout"]: res = "robot_fell" if (env.d.qpos[2] < 0.45 or env._rel_g() > -0.5) else "box_lost"; hz.append(float(env.d.xpos[env.box][2] - env.rest)); break
    out.append(res)
    if res in ("released", "retracted"): err.append(float(np.linalg.norm(env.d.xpos[env.box][:2] - env.tw[:2])))
print(ck, phase, dict(Counter(out)), "mean xy err cm", round(float(np.mean(err)) * 100, 1) if err else None, flush=True)
