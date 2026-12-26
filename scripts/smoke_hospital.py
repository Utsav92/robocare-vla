import sys; sys.path.insert(0, '.')
import numpy as np, mujoco as mj
from robocare.hospital import *
from robocare import G1_SCENE
L = build_layout()
spec = mj.MjSpec.from_file(str(G1_SCENE))
info = add_hospital(spec, L)
add_people(spec, 3, None)
m = spec.compile(); d = mj.MjData(m)
print("nbody", m.nbody, "ngeom", m.ngeom, "nq", m.nq, info["packages"])
for _ in range(500): mj.mj_step(m, d)
print("pkg z", d.body("pkg_gloves").xpos, "trolley", d.body("trolley_0").xpos)
spec2 = mj.MjSpec(); 
