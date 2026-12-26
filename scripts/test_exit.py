import sys, os; sys.path.insert(0, ".")
import numpy as np
import robocare.learn.multifloor as mf
from robocare.learn.multifloor import *
variant = sys.argv[1]; n = int(sys.argv[2]); rng = np.random.default_rng(7); env = MF(0); maps = [MFMap(env, 0), MFMap(env, 1)]; fails = []
src = open("robocare/learn/multifloor.py").read()
for i in range(n):
    env.reset_multi((float(rng.uniform(15.5, 17.5)), float(rng.uniform(-0.6, 0.6)), float(rng.uniform(-0.3, 0.3))), 0); hold(env, 50)
    if variant == "slowaccel": env.car_acc = 0.25; env.car_vmax = 0.4
    ok, why = ride_elevator(env, maps, 1); x, y, yw = env.pose()
    if variant == "exitfast" and False: pass
    fails.append((ok, why, round(float(x), 2), round(float(y), 2), round(float(yw), 2))); print(variant, i, fails[-1], flush=True)
print(variant, "ok", sum(f[0] for f in fails), "/", n)
