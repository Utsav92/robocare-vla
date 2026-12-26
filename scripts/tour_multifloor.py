"""Learned walker tours the 2-floor hospital: rooms on floor 0 -> elevator -> rooms on floor 1.  usage: tour_multifloor.py out.json [trajfile.npz]"""
import sys, json, time; sys.path.insert(0, ".")
import numpy as np
from robocare.learn.multifloor import *
out = sys.argv[1]; trajf = sys.argv[2] if len(sys.argv) > 2 else None
env = MF(0); maps = [MFMap(env, 0), MFMap(env, 1)]; rec = {"qpos": [], "car": []}
def on_step(e): rec["qpos"].append(e.d.qpos.copy()); rec["car"].append(e.car_z)
def go(floor, xy, tag, **k):
    x, y, _ = env.pose(); p = maps[floor].plan((x, y), xy)
    if p is None: return False, "no_path"
    return walk_path(env, p, on_step=on_step, **k)
ROOM = lambda n: L.room(n)
names0 = [("supply_room", 0), ("reception", 0), ("linen_room", 0)]; names1 = [("room_205", 1), ("room_203", 1), ("room_208", 1), ("rehab_1", 1)]
stops = [(0, (-18, 0.0), "start")] + [(f, room_stop(maps[f], n), n) for n, f in names0] + [("lift", 1, "elevator up")] + [(f, room_stop(maps[f], n), n) for n, f in names1] + [("lift", 0, "elevator down"), (0, (-18, 0.0), "home")]
print([s_[2] + str(s_[1]) for s_ in stops])
res = []; env.reset_multi((-18, 0, 0.0), 0); hold(env, 50, on_step); t0 = time.time()
for st in stops[1:]:
    if st[0] == "lift": ok, why = ride_elevator(env, maps, st[1], on_step)
    else: ok, why = go(st[0], st[1], st[2])
    x, y, _ = env.pose(); res.append(dict(stop=st[2], ok=bool(ok), why=why, xy=[round(float(x), 2), round(float(y), 2)], z=round(float(env.d.qpos[2]), 2), collisions=int(env.collisions))); print(res[-1], flush=True)
    if not ok: break
json.dump(dict(stops=res, secs=time.time() - t0, sim_s=len(rec["qpos"]) / 50), open(out, "w"), indent=1)
if trajf: np.savez_compressed(trajf, qpos=np.array(rec["qpos"], np.float32), car=np.array(rec["car"], np.float32))
print("completed stops:", sum(r["ok"] for r in res), "/", len(stops) - 1, " sim seconds", len(rec["qpos"]) / 50)
