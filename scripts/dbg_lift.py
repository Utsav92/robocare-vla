import sys; sys.path.insert(0, ".")
from robocare.learn.multifloor import *
env = MF(0); maps = [MFMap(env, 0), MFMap(env, 1)]; env.car_acc = 0.3; env.car_vmax = 0.5
env.reset_multi((18.5, 0.0, 0.0), 1); hold(env, 50)
log = []
def st(e):
    if int(e.t) % 25 == 0: log.append((e.t, round(e.car_z, 2), round(e.car_v, 2), round(float(e.d.qpos[2] - e.car_z), 3), round(float(e._rel_g()), 2), round(float(e.d.qpos[0]), 2), round(float(e.d.qpos[1]), 2), e.collisions))
print(ride_elevator(env, maps, 0, st)); [print(l) for l in log[-40:]]
