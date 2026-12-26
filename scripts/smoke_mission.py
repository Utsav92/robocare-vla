import sys, time, json; sys.path.insert(0, '.')
import numpy as np
from robocare.robot import RoboCareAgent
a = RoboCareAgent(seed=0, n_people=0)
t = time.time(); print(a.survey(), 'survey s', time.time() - t)
t = time.time()
r = a.run_instruction("Bring the sealed gloves from the supply cabinet to room 204.")
print({k: v for k, v in r.items() if k not in ('task',)}, 'wall s', time.time() - t)
print(a.sim.collision_log[:5])
