import sys; sys.path.insert(0, ".")
from robocare.learn.multifloor import *
for acc, vmax in [(0.5, 0.6), (0.3, 0.5)]:
    for fl in (0, 1):
        env = MF(0); maps = [MFMap(env, 0), MFMap(env, 1)]; env.car_acc = acc; env.car_vmax = vmax
        env.reset_multi((18.5, 0.0, 0.0), fl); hold(env, 50)
        ok, why = ride_elevator(env, maps, 1 - fl); print("acc", acc, "vmax", vmax, "from floor", fl, ok, why, "z", round(float(env.d.qpos[2]), 2), flush=True)
