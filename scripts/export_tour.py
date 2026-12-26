"""MF trajectory npz (qpos + car z per control step) -> per-body world poses for Blender.  usage: export_tour.py traj.npz out.npz"""
import sys, json; sys.path.insert(0, ".")
import numpy as np, mujoco
from robocare.learn.multifloor import MF
traj = np.load(sys.argv[1]); Q = traj["qpos"]; env = MF(0); m, d = env.m, env.d
meta = json.load(open("blender/g1_geoms.json")); names = sorted({g["body"] for g in meta}); bid = [m.body(n).id for n in names]
P = np.zeros((len(Q), len(names), 3), np.float32); Rq = np.zeros((len(Q), len(names), 4), np.float32); B = np.zeros((len(Q), 7), np.float32); T = np.zeros((len(Q), 2, 8), np.float32)
tabs = traj["tables"] if "tables" in traj.files else None
for t, q in enumerate(Q):
    d.qpos[:] = q; mujoco.mj_kinematics(m, d); P[t] = d.xpos[bid]; Rq[t] = d.xquat[bid]; B[t, :3] = d.xpos[env.box]; B[t, 3:] = d.xquat[env.box]
np.savez_compressed(sys.argv[2], names=np.array(names), pos=P, quat=Rq, box=B, car=traj["car"], tables=tabs if tabs is not None else np.zeros((1, 2, 4), np.float32))
print("exported", len(Q), "frames,", len(names), "bodies")
