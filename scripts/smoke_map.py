import sys, time; sys.path.insert(0, '.')
import numpy as np
from robocare.sim import HospitalSim, LIDAR_RANGE
from robocare.nav import *
s = HospitalSim(); s.people_active = False
omap = OccMap()
t = time.time()
poses = [(x, y) for x in np.arange(-19, 20, 2.0) for y in (0.0,)]
for r in s.L.rooms:
    if r.floor == 0:
        cx, cy = r.centre
        poses += [(cx, cy), (r.door_xy[0], r.door_xy[1] + (0.7 if r.side == 'S' else -0.7))]
for (x, y) in poses:
    s.pose[:2] = (x, y)
    for yaw in (0, np.pi/2):
        s.pose[2] = yaw
        r, a = s.lidar(); omap.integrate(0, s.pose, r, a, LIDAR_RANGE)
gt = ground_truth_grid(s, 0)
print('time', time.time() - t, 'IoU', omap.iou(0, gt), 'recall', omap.recall(0, gt), gt.sum(), omap.occupied(0).sum())
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(16, 4)); ax[0].imshow(gt.T, origin='lower'); ax[1].imshow(omap.occupied(0).T, origin='lower'); plt.savefig('results/map_check.png', dpi=80)
