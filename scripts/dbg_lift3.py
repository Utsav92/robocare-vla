import sys; sys.path.insert(0, ".")
from robocare.learn.multifloor import *
env = MF(0); maps = [MFMap(env, 0), MFMap(env, 1)]; env.car_acc = 0.3; env.car_vmax = 0.5
env.reset_multi((18.5, 0.0, 0.0), 1); hold(env, 50); m = env.m
def st(e):
    if e.t >= 585 and e.t % 3 == 0:
        R = e.d.xmat[e.pel].reshape(3, 3); fl = e.d.xpos[m.body("left_ankle_roll_link").id][2] - e.car_z; fr = e.d.xpos[m.body("right_ankle_roll_link").id][2] - e.car_z
        print(e.t, round(e.car_z, 3), "pel-car", round(float(e.d.qpos[2] - e.car_z), 3), "vz", round(float(e.d.qvel[2]), 2), "ankles", round(float(fl), 3), round(float(fr), 3), "tilt", round(float(e._rel_g()), 2), "w", np.round(e.d.qvel[3:6], 2), "ncon", e.d.ncon)
print(ride_elevator(env, maps, 0, st))
