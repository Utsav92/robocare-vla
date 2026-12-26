"""MuJoCo -> Unreal Engine bridge (recording side).  MuJoCo stays authoritative: this only READS state.
Coordinates: MuJoCo right-handed metres (+X fwd, +Y left, +Z up) -> Unreal left-handed centimetres (x, -y, z)*100;
quaternion (w,x,y,z) -> UE FQuat (x,y,z,w) = (-qx, qy, -qz, qw).
Output: .json.gz trajectory (prerecorded playback).  Real-time WebSocket/UDP streaming and the UE5 project are NOT built yet.
"""
from __future__ import annotations
import gzip, json
import numpy as np

CM = 100.0


def pos_ue(p):
    return [float(p[0] * CM), float(-p[1] * CM), float(p[2] * CM)]


def quat_ue(q):
    w, x, y, z = [float(v) for v in q]
    return [-x, y, -z, w]


class Recorder:
    def __init__(self, agent, every=5, with_bones=True):
        self.a, self.every, self.n, self.frames, self.with_bones = agent, every, 0, [], with_bones
        s = agent.sim
        self.bones = [s.m.body(i).name for i in range(s.m.nbody) if s.m.body(i).name.endswith("_link") or s.m.body(i).name == "pelvis"]
        self.joints = [s.m.joint(j).name for j in range(s.m.njnt) if s.m.jnt_type[j] in (2, 3) and not s.m.joint(j).name.startswith("trolley")]
        self.step_hook = None

    def __call__(self, agent):
        self.n += 1
        if self.n % self.every:
            return
        s = agent.sim; d = s.d
        f = {"t": round(float(d.time), 3), "floor": int(s.floor), "pose": [round(float(v), 3) for v in s.pose],
             "carrying": s.carrying, "collisions": int(s.t_collisions), "elev_z": float(s.elev_z),
             "people": [{"xy": [round(float(v), 3) for v in st["pos"]], "floor": int(st["floor"])} for st in s.people_state] if s.people_active else [],
             "pkgs": {p: [round(float(v), 3) for v in d.body(p).xpos] for p in s.info["packages"]},
             "v": [round(float(agent.vel[0]), 3), round(float(agent.vel[1]), 3)]}
        if self.with_bones:
            f["root_ue"] = {"pos_cm": pos_ue(d.body("pelvis").xpos), "quat": quat_ue(d.body("pelvis").xquat)}
            f["joints"] = {n: round(float(d.joint(n).qpos[0]), 4) for n in self.joints}
            f["bones_ue"] = {n: {"pos_cm": pos_ue(d.body(n).xpos), "quat": quat_ue(d.body(n).xquat)} for n in self.bones}
            f["pkgs_ue"] = {p: {"pos_cm": pos_ue(d.body(p).xpos), "quat": quat_ue(d.body(p).xquat)} for p in s.info["packages"]}
        self.frames.append(f)

    def save(self, path, meta=None):
        with gzip.open(path, "wt") as fh:
            json.dump({"meta": meta or {}, "ue_units": "cm, left-handed", "frames": self.frames}, fh)
