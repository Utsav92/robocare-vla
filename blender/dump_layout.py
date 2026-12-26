"""Dumps the exact simulation hospital geometry (boxes + body poses) to JSON so Blender assets line up with MuJoCo."""
import sys, json; sys.path.insert(0, '.')
import numpy as np, mujoco as mj
from robocare.sim import HospitalSim
s = HospitalSim(n_people=0); m, d = s.m, s.d
out = {"boxes": [], "trolleys": [], "packages": [], "elevator": list(map(float, s.L.elevator_xy)), "rooms": []}
for g in range(m.ngeom):
    if m.geom_group[g] not in (3, 4) or m.geom_type[g] != 6:
        continue
    b = m.body(m.geom_bodyid[g]).name
    out["boxes"].append(dict(name=m.geom(g).name or f"geom{g}", body=b, pos=d.geom_xpos[g].round(4).tolist(), size=(m.geom_size[g] * 2).round(4).tolist(), rgba=m.geom_rgba[g].round(3).tolist(), group=int(m.geom_group[g])))
for tn in s.info["trolleys"]:
    p, yaw = s.trolley_pose(tn); out["trolleys"].append(dict(name=tn, pos=p.round(3).tolist(), yaw=yaw))
for pk in s.info["packages"]:
    out["packages"].append(dict(name=pk, pos=d.body(pk).xpos.round(3).tolist(), kind=pk[4:]))
for r in s.L.rooms:
    out["rooms"].append(dict(name=r.name, kind=r.kind, floor=r.floor, rect=list(r.rect), number=r.number))
json.dump(out, open("blender/layout.json", "w"))
print(len(out["boxes"]), "boxes", len(out["trolleys"]), "trolleys")
