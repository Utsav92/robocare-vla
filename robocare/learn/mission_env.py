"""Delivery mission in the (private, derived) NVIDIA hospital collision world: G1 stands at table 1 holding nothing, must LIFT the box (learned),
CARRY it along an A* path while the learned walker walks (learned carry arms), then PLACE it on table 2 (learned).  No weld, no harness.
Legs are always the frozen learned walker; only the walking command (vx, wz) comes from a classical pure-pursuit planner."""
from __future__ import annotations
import numpy as np, mujoco, torch
from robocare.learn.lift_env import ARM, FING_L, FING_R, BOX_HALF
from robocare.learn.place_env import G1Place
from robocare.learn.nvworld import add_world

TZ = 0.69


def _hook(spec, tz):
    add_world(spec)
    for n in ("mt1", "mt2"):                                   # MOCAP bodies: static geoms cannot be moved after compile (precomputed collision tree)
        b = spec.worldbody.add_body(); b.name = n; b.mocap = True; b.pos = [0, 0, 0]
        t = b.add_geom(); t.name = "g" + n; t.type = mujoco.mjtGeom.mjGEOM_BOX; t.size = [0.30, 0.6, tz / 2]; t.pos = [0, 0, tz / 2]; t.rgba = [0.5, 0.6, 0.7, 1]; t.friction = [1, 0.005, 0.0001]


def rot(yaw): c, s = np.cos(yaw), np.sin(yaw); return np.array([[c, -s], [s, c]])


class Mission(G1Place):
    def __init__(self, seed=0, walker="checkpoints/walk/walker_v1.pt", lift_ckpt="checkpoints/liftfree/ckpt.pt", **kw):
        super().__init__(seed, False, lift_ckpt=lift_ckpt, free=True, walker=walker, tz=TZ, hook=_hook, **kw)
        m = self.m; old = m.geom("table").id; m.geom_contype[old] = 0; m.geom_conaffinity[old] = 0; m.geom_rgba[old, 3] = 0       # the lift env's own table: disabled here
        self.mb = [m.body("mt1").mocapid[0], m.body("mt2").mocapid[0]]
        self.static = set(g for g in range(m.ngeom) if m.geom_bodyid[g] == 0 and g not in (old, self.floor_g()))
        self.robot_bodies = set(range(1, m.nbody)) - {self.box}

    def floor_g(self): return mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, "floor")

    def _put_table(self, k, s):
        x, y, yaw = s; c = np.array([x, y]) + rot(yaw) @ [0.62, 0.0]
        self.d.mocap_pos[self.mb[k]] = [c[0], c[1], 0.0]; self.d.mocap_quat[self.mb[k]] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]

    def reset_mission(self, s1, s2):
        m, d = self.m, self.d; self.s1, self.s2 = s1, s2; mujoco.mj_resetData(m, d)
        self._put_table(0, s1); self._put_table(1, s2)
        x, y, yaw = s1; d.qpos[0:7] = [x, y, 0.80, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        for i, a in enumerate(self.jq): d.qpos[a] = self.q0[i]
        d.ctrl[:] = self.q0; fb = m.jnt_qposadr[m.body_jntadr[self.box]]; bxy = np.array([x, y]) + rot(yaw) @ [0.42, 0.0]
        d.qpos[fb:fb + 3] = [bxy[0], bxy[1], TZ + BOX_HALF[2] + 0.002]; d.qpos[fb + 3:fb + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        self.arm_t = self.arm0.copy(); self.fing_l = self.fing_r = 0.0; self.last_a = np.zeros(16); self.wlast = np.zeros(12); self.cmd = np.zeros(3); self.wphase = 0.0
        self.t = 0; self.hold = 0; self.noc = 0; self.hold_ok = True; self.collisions = 0; self.goal = np.array([0.30, 0.0, 0.30])
        mujoco.mj_forward(m, d)
        for _ in range(75): self._apply(np.zeros(16))
        self.goal = np.array([0.30, 0.0, 0.30]); return self._obs()

    # ---------------- helpers for the phase controller
    def pose(self):
        R = self.d.xmat[self.pel].reshape(3, 3); return self.d.xpos[self.pel][0], self.d.xpos[self.pel][1], float(np.arctan2(R[1, 0], R[0, 0]))

    def robot_down(self): return (self.d.qpos[2] - getattr(self, "fz", 0.0)) < 0.45 or self._rel_g() > -0.5

    def box_lost(self): return self.d.xpos[self.box][2] < TZ + 0.09 - 0.12

    def held(self):
        c = self._contacts(); gd = np.linalg.norm(self._rel(self.d.xpos[self.box]) - np.array([0.30, 0.0, 0.30])); return c["L"] > 0 and c["R"] > 0, gd

    def count_collisions(self):
        for k in range(self.d.ncon):
            a, b = self.d.contact[k].geom1, self.d.contact[k].geom2
            if (a in self.static and self.m.geom_bodyid[b] in self.robot_bodies) or (b in self.static and self.m.geom_bodyid[a] in self.robot_bodies): self.collisions += 1; return

    def advance(self, a):
        self._apply(np.clip(a, -1, 1)); self.last_a = np.clip(a, -1, 1); self.t += 1; self.count_collisions(); return self._obs()
