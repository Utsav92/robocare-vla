import sys; sys.path.insert(0, '.')
import mujoco as mj, numpy as np
from PIL import Image
from robocare.sim import HospitalSim
s = HospitalSim()
r = mj.Renderer(s.m, 900, 1800)
opt = mj.MjvOption(); opt.geomgroup[3] = 1; opt.geomgroup[4] = 0
for fl, name in ((0, 'floor0'), (1, 'floor1')):
    cam = mj.MjvCamera(); cam.type = mj.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0.5, 0, fl * 4.0]; cam.distance = 48; cam.azimuth = 90; cam.elevation = -89.9
    r.update_scene(s.d, camera=cam, scene_option=opt)
    Image.fromarray(r.render()).save(f'results/overview_{name}.png')
cam = mj.MjvCamera(); cam.type = mj.mjtCamera.mjCAMERA_FREE
cam.lookat[:] = [-10, -3, 1]; cam.distance = 7; cam.azimuth = 150; cam.elevation = -20
r.update_scene(s.d, camera=cam, scene_option=opt); Image.fromarray(r.render()).save('results/robot_closeup.png')
print('ok', s.pose, s.d.body('pelvis').xpos)
