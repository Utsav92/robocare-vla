"""Export G1 visual meshes (compiled, geom-local frame) + per-geom body names for Blender playback.  Output: blender/g1_geoms.npz"""
import sys, json; sys.path.insert(0, ".")
import numpy as np, mujoco
from robocare import G1_SCENE
m = mujoco.MjModel.from_xml_path(str(G1_SCENE)); out = {}; meta = []
for g in range(m.ngeom):
    if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH: continue
    if m.geom_contype[g] != 0 or m.geom_conaffinity[g] != 0: continue          # visual geoms only
    mid = m.geom_dataid[g]; v0, nv = m.mesh_vertadr[mid], m.mesh_vertnum[mid]; f0, nf = m.mesh_faceadr[mid], m.mesh_facenum[mid]
    body = m.body(m.geom_bodyid[g]).name
    out[f"v{len(meta)}"] = m.mesh_vert[v0:v0 + nv].copy(); out[f"f{len(meta)}"] = m.mesh_face[f0:f0 + nf].copy() - 0
    meta.append(dict(body=body, pos=m.geom_pos[g].tolist(), quat=m.geom_quat[g].tolist(), rgba=m.geom_rgba[g].tolist()))
np.savez_compressed("blender/g1_geoms.npz", **out); json.dump(meta, open("blender/g1_geoms.json", "w"))
print(len(meta), "visual mesh geoms;", sorted(set(x["body"] for x in meta))[:6])
