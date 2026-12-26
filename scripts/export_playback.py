"""trajectory npz (qpos per control step) -> per-body world poses for Blender.  usage: export_playback.py traj.npz out.npz"""
import sys, json; sys.path.insert(0, ".")
import numpy as np, mujoco
from robocare.learn.mission_env import Mission, rot
traj = np.load(sys.argv[1]); Q = traj["qpos"]; s1, s2 = traj["s1"], traj["s2"]
env = Mission(0, walker="checkpoints/walk3/walker_v3.pt", lift_ckpt="checkpoints/liftfree3/lift_v3.pt"); m, d = env.m, env.d
meta = json.load(open("blender/g1_geoms.json")); names = sorted({g["body"] for g in meta}); bid = [m.body(n).id for n in names]
env.reset_mission(tuple(s1), tuple(s2))
P = np.zeros((len(Q), len(names), 3), np.float32); Rq = np.zeros((len(Q), len(names), 4), np.float32); B = np.zeros((len(Q), 7), np.float32)
for t, q in enumerate(Q):
    d.qpos[:] = q; mujoco.mj_kinematics(m, d); P[t] = d.xpos[bid]; Rq[t] = d.xquat[bid]; B[t, :3] = d.xpos[env.box]; B[t, 3:] = d.xquat[env.box]
np.savez_compressed(sys.argv[2], names=np.array(names), pos=P, quat=Rq, box=B, s1=s1, s2=s2, tz=0.69)
print("exported", len(Q), "frames,", len(names), "bodies")
