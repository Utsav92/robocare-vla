"""Randomised multi-floor tours with the learned walker. usage: eval_tours.py seed n out.json"""
import sys, json, time; sys.path.insert(0, ".")
import numpy as np
from robocare.learn.multifloor import *
seed, n, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; rng = np.random.default_rng(seed)
env = MF(seed); maps = [MFMap(env, 0), MFMap(env, 1)]
R0 = [r.name for r in L.rooms if r.floor == 0]; R1 = [r.name for r in L.rooms if r.floor == 1]; res = []
for ep in range(n):
    pts0 = [(nm, room_stop(maps[0], nm)) for nm in rng.choice(R0, 3, replace=False)]; pts1 = [(nm, room_stop(maps[1], nm)) for nm in rng.choice(R1, 3, replace=False)]
    sx = float(rng.uniform(-19, -15)); sy = float(rng.uniform(-0.8, 0.8)); env.reset_multi((sx, sy, float(rng.uniform(-0.5, 0.5))), 0); hold(env, 50)
    plan = [(0, p, nm) for nm, p in pts0 if p] + [("lift", 1, "up")] + [(1, p, nm) for nm, p in pts1 if p] + [("lift", 0, "down")]
    done = 0; why = None; t0 = time.time()
    for st in plan:
        if st[0] == "lift": ok, why = ride_elevator(env, maps, st[1])
        else:
            x, y, _ = env.pose(); p = maps[st[0]].plan((x, y), st[1]); ok, why = (False, "no_path") if p is None else walk_path(env, p)
        if not ok: x, y, yw = env.pose(); why = f"{st[2]}:{why} {getattr(env, 'dbg_last', '')} at ({x:.2f},{y:.2f},yaw {yw:.2f}) z {env.d.qpos[2]:.2f} car {env.car_z:.2f} goal {st[1]}"; break
        done += 1
    res.append(dict(ep=ep, stops=len(plan), done=done, ok=done == len(plan), why=why, collisions=int(env.collisions), sim_s=env.t / 50)); print(res[-1], flush=True)
json.dump(res, open(out, "w"), indent=1)
