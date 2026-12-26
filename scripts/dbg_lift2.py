import sys; sys.path.insert(0, ".")
from robocare.learn.multifloor import *
env = MF(0); maps = [MFMap(env, 0), MFMap(env, 1)]; env.car_acc = 0.3; env.car_vmax = 0.5
env.reset_multi((18.5, 0.0, 0.0), 1); hold(env, 50); m = env.m
def st(e):
    if e.car_z < 3.4 and e.car_z > 3.0 and int(e.t) % 4 == 0:
        names = set()
        for k in range(e.d.ncon):
            c = e.d.contact[k]; a, b = c.geom1, c.geom2
            for x, y in ((a, b), (b, a)):
                if m.geom_bodyid[x] in e.robot_bodies and m.body_weldid[m.geom_bodyid[y]] == 0 or (m.geom_bodyid[x] in e.robot_bodies and y == m.geom("gmt1").id): names.add((m.body(m.geom_bodyid[x]).name, m.geom(y).name or m.body(m.geom_bodyid[y]).name))
        print(e.t, round(e.car_z, 2), sorted(names)[:6], flush=True)
print(ride_elevator(env, maps, 0, st))
