"""HospitalSim: G1 (harness-supported, base driven by a navigation controller) in the two-floor hospital.

HONEST SCOPE: whole-body balance/walking is NOT learned here.  The pelvis is held by a soft weld to a mocap
anchor (as in RoboDex) that the navigation stack drives as a unicycle; legs are PD-held in the G1 standing
pose and do not step.  Carrying uses a kinematic attach (weld) of the package to the torso, not finger contact.
"""
from __future__ import annotations
import numpy as np
import mujoco as mj
from . import G1_SCENE
from .hospital import build_layout, add_hospital, add_people, FLOOR_H, GRP, X0, Y0, X1, Y1

LIDAR_N = 360
LIDAR_RANGE = 12.0
LIDAR_Z = 0.55          # above pelvis (pelvis z=0.79) -> scan at ~1.0 m above the floor


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class HospitalSim:
    def __init__(self, seed=0, n_people=3, extras=False):
        self.rng = np.random.default_rng(seed)
        self.L = build_layout()
        spec = mj.MjSpec.from_file(str(G1_SCENE))
        spec.option.timestep = 0.002
        spec.stat.extent = 30.0              # explicit: parked people at x=100 would otherwise inflate the scene extent and the camera near-clip plane
        spec.visual.map.znear = 0.001
        spec.visual.map.zfar = 300.0
        wb = spec.worldbody
        # harness anchor (mocap) welded to the pelvis
        a = wb.add_body(name="base_anchor", pos=[0.0, 0.0, 0.79], mocap=True)
        a.add_geom(type=mj.mjtGeom.mjGEOM_SPHERE, size=[0.005], contype=0, conaffinity=0, rgba=[1, 0, 0, 0])
        w = spec.add_equality(name="harness", type=mj.mjtEq.mjEQ_WELD, name1="base_anchor", name2="pelvis", objtype=mj.mjtObj.mjOBJ_BODY)
        w.data[:] = 0; w.data[10] = 1.0
        w.solref = [0.02, 1.0]; w.solimp = [0.9, 0.95, 0.001, 0.5, 2]
        self.extras = extras
        self.info = add_hospital(spec, self.L, self.rng, extras=extras)
        self.people = add_people(spec, n_people, self.rng)
        # package carry weld (activated by grasp())
        for p in self.info["packages"]:
            e = spec.add_equality(name=f"carry_{p}", type=mj.mjtEq.mjEQ_WELD, name1="torso_link", name2=p, objtype=mj.mjtObj.mjOBJ_BODY)
            e.active = False
            e.solref = [0.02, 1.0]
        for tn in self.info["trolleys"]:
            e = spec.add_equality(name=f"push_{tn}", type=mj.mjtEq.mjEQ_WELD, name1="pelvis", name2=tn, objtype=mj.mjtObj.mjOBJ_BODY)
            e.active = False; e.solref = [0.02, 1.0]
        # head RGB-D camera, side camera
        spec.body("torso_link").add_camera(name="head_cam", pos=[0.08, 0, 0.42], xyaxes=[0, -1, 0, 0.55, 0, 0.83], fovy=75)
        spec.visual.global_.offwidth = 1920; spec.visual.global_.offheight = 1080
        self.m = spec.compile()
        self.d = mj.MjData(self.m)
        self.pelvis = self.m.body("pelvis").id
        self.anchor_mocap = self.m.body("base_anchor").mocapid[0]
        self.elev_mocap = self.m.body("elevator").mocapid[0]
        self.person_mocap = [self.m.body(n).mocapid[0] for n in self.people]
        self.hosp_geoms = np.array([i for i in range(self.m.ngeom) if self.m.geom_group[i] == GRP])
        self.robot_bodies = self._descendants(self.pelvis)
        self.pose = np.array([-10.0, -3.0, 0.0])        # x, y, yaw  (world)
        self.floor = 0
        self.elev_z = 0.0
        self.carrying = None; self.pushing = None
        self.kin = {}                  # joint name -> value held every substep (kinematically driven drawer / zipper / fold hinges)
        self.kin_follow = []           # callables run each substep after kin is applied (e.g. an item resting in a drawer follows it)
        self.manip = False
        self.estop = False
        self.t_collisions = 0
        self._col_active = False
        self.collision_log = []
        self.people_state = [dict(wp=None, i=0, pos=np.zeros(2), speed=0.7) for _ in self.people]
        self.reset()

    def _descendants(self, root):
        ids = {root}
        for b in range(self.m.nbody):
            p = b
            while p != 0:
                if p == root:
                    ids.add(b); break
                p = self.m.body_parentid[p]
        return ids

    # ---------------------------------------------------------------- lifecycle
    def reset(self, start=(-10.0, -3.0, 0.0)):
        m, d = self.m, self.d
        mj.mj_resetDataKeyframe(m, d, 0)
        self.pose = np.array(start, float); self.floor = 0; self.elev_z = 0.0; self.carrying = None
        for p in self.info["packages"]:
            d.eq_active[mj.mj_name2id(m, mj.mjtObj.mjOBJ_EQUALITY, f"carry_{p}")] = 0
        for tn in self.info["trolleys"]:
            d.eq_active[mj.mj_name2id(m, mj.mjtObj.mjOBJ_EQUALITY, f"push_{tn}")] = 0
        self.pushing = None; self.kin = {}; self.kin_follow = []
        self._set_anchor()
        d.qpos[0:2] = self.pose[:2]
        d.qpos[3:7] = self._yaw_quat(self.pose[2])
        self._init_people()
        self.step_people(0.0)
        mj.mj_forward(m, d)
        for _ in range(250):
            self._set_anchor(); mj.mj_step(m, d)
        self.t_collisions = 0; self.collision_log = []; self.estop = False
        self.t0 = d.time

    @staticmethod
    def _yaw_quat(yaw):
        return np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])

    def _set_anchor(self):
        d = self.d
        z = 0.79 + (self.elev_z if self.floor == -1 else self.floor * FLOOR_H)
        d.mocap_pos[self.anchor_mocap] = [self.pose[0], self.pose[1], z]
        d.mocap_quat[self.anchor_mocap] = self._yaw_quat(self.pose[2])

    # ---------------------------------------------------------------- people
    def _init_people(self):
        L = self.L
        routes = [                       # pedestrians keep to one lane of the 3 m corridor and walk up/down it
            [(-18, 0.85), (-4, 0.85)],
            [(18, -0.85), (3, -0.85)],
            [(-3, 0.85), (9, 0.85)],
            [(-19, -5), (-12, -5), (-12, -3), (-19, -3)],
        ]
        for i, st in enumerate(self.people_state):
            r = routes[i % len(routes)]
            st["wp"] = [np.array(p, float) for p in r]
            st["i"] = int(self.rng.integers(len(r)))
            st["pos"] = st["wp"][st["i"]].copy() + self.rng.normal(0, 0.3, 2)
            st["speed"] = float(self.rng.uniform(0.5, 1.0))
            st["floor"] = 1 if i == 2 else 0
        self.people_active = True

    def step_people(self, dt):
        for k, st in enumerate(self.people_state):
            if not self.people_active:
                self.d.mocap_pos[self.person_mocap[k]] = [100 + k, 100, 0.9]
                continue
            tgt = st["wp"][st["i"]]
            v = tgt - st["pos"]; dist = np.linalg.norm(v)
            if dist < 0.3:
                st["i"] = (st["i"] + 1) % len(st["wp"]); continue
            # cooperative pedestrian: yields (stops) if the robot is within 0.95 m ahead of it on the same floor
            ref = self.pose[:2] + (1.3 * np.array([np.cos(self.pose[2]), np.sin(self.pose[2])]) if self.pushing else 0)
            rel = ref - st["pos"]
            rf = self.floor if self.floor >= 0 else -1
            if st["floor"] == rf and np.linalg.norm(rel) < 0.95 and np.dot(rel, v) / (np.linalg.norm(rel) * dist + 1e-9) > 0.3:
                continue
            st["pos"] = st["pos"] + v / dist * min(dist, st["speed"] * dt)
            yaw = np.arctan2(v[1], v[0])
            self.d.mocap_pos[self.person_mocap[k]] = [st["pos"][0], st["pos"][1], 0.9 + st["floor"] * FLOOR_H]
            self.d.mocap_quat[self.person_mocap[k]] = self._yaw_quat(yaw)

    def people_xy(self, floor=None):
        if not self.people_active:
            return np.zeros((0, 2))
        fl = self.floor if floor is None else floor
        return np.array([s["pos"] for s in self.people_state if s["floor"] == fl]).reshape(-1, 2)

    # ---------------------------------------------------------------- stepping
    def step(self, v=0.0, w=0.0, dt=0.02):
        """advance by dt applying body-frame velocity (v, w); safety stop overrides."""
        if self.estop:
            v = w = 0.0
        m, d = self.m, self.d
        n = max(1, int(round(dt / m.opt.timestep)))
        yaw = self.pose[2] + 0.5 * w * dt
        self.pose = self.pose + np.array([v * np.cos(yaw) * dt, v * np.sin(yaw) * dt, w * dt])
        self.pose[2] = wrap(self.pose[2])
        self.step_people(dt)
        for _ in range(n):
            self._set_anchor(); self._apply_kin()
            mj.mj_step(m, d)
        self._check_collisions()

    def _apply_kin(self):
        if not self.kin and not self.kin_follow:
            return
        m, d = self.m, self.d
        for jn, v in self.kin.items():
            j = m.joint(jn); d.qpos[j.qposadr[0]] = v; d.qvel[j.dofadr[0]] = 0.0
        for f in self.kin_follow:
            f(self)

    def _check_collisions(self):
        """count robot-vs-hospital/person contacts (excluding feet-on-floor and carried package)"""
        m, d = self.m, self.d
        active = False
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            tb = lambda b: self.pushing is not None and self.m.body(b).name.startswith(self.pushing)
            r1, r2 = (b1 in self.robot_bodies) or tb(b1), (b2 in self.robot_bodies) or tb(b2)
            if r1 == r2:
                continue
            other = c.geom2 if r1 else c.geom1
            ob = m.geom_bodyid[other]
            nm = m.body(ob).name
            if ob == 0 and m.geom_group[other] != GRP:       # ground plane
                continue
            if nm.startswith("pkg_"):
                continue
            if nm.startswith("elevator") or nm == "world":
                continue
            if nm.startswith("trolley"):
                continue
            rb = m.body(b1 if r1 else b2).name
            if ("ankle" in rb or "foot" in rb) and (nm.startswith("slab") or nm.startswith("shell") or nm.startswith("elevator")):
                continue                      # feet standing on a floor slab
            if self.manip and any(k in rb for k in ("hand", "wrist", "elbow", "shoulder", "torso")) and nm in ("furniture", "bag_table", "linen_table", "drawer_carcass", "inv_shelf", "drawer_0", "drawer_1"):
                continue                      # deliberate contact while reaching to a shelf / table
            active = True
            self._last_col = nm + ":" + rb + ":" + (m.geom(other).name or "")
        if active and not self._col_active:
            self.t_collisions += 1
            self.collision_log.append((float(d.time), self._last_col, tuple(np.round(self.pose, 2)), bool(self.manip), self.carrying))
        self._col_active = active

    # ---------------------------------------------------------------- sensing
    def lidar(self, n=LIDAR_N, rng_max=LIDAR_RANGE, low=False):
        """simulated 2D LiDAR at the pelvis; sees only hospital geometry (geom group 3). returns ranges (n,) with rng_max for no-hit"""
        m, d = self.m, self.d
        ang = self.pose[2] + np.linspace(-np.pi, np.pi, n, endpoint=False)
        z = (0.45 if low else 0.79 + LIDAR_Z) + (self.floor * FLOOR_H if self.floor >= 0 else self.elev_z)
        vec = np.stack([np.cos(ang), np.sin(ang), np.zeros(n)], 1).ravel()
        pnt = np.array([self.pose[0], self.pose[1], z])
        dist = np.zeros(n); gid = np.zeros(n, dtype=np.int32); nrm = np.zeros(3 * n)
        gm = np.array([0, 0, 0, 1, 0, 0], dtype=np.uint8)
        mj.mj_multiRay(m, d, pnt, vec, gm, 1, -1, gid, dist, nrm, n, rng_max)
        dist = np.where(dist < 0, rng_max, dist)
        noise = self.rng.normal(0, 0.01, n)
        return np.clip(dist + noise * (dist < rng_max), 0, rng_max), ang

    def depth_image(self, w=64, h=48):
        r = mj.Renderer(self.m, h, w)
        r.update_scene(self.d, camera="head_cam"); r.enable_depth_rendering()
        img = r.render().copy(); r.close()
        return img

    # ---------------------------------------------------------------- elevator
    def elevator_set(self, z):
        self.elev_z = z
        self.d.mocap_pos[self.elev_mocap] = [self.L.elevator_xy[0], self.L.elevator_xy[1], z]

    # ---------------------------------------------------------------- grasp (kinematic attach, labelled)
    def attach(self, pkg):
        m, d = self.m, self.d
        eid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_EQUALITY, f"carry_{pkg}")
        # relpose of pkg in torso frame: hold in front of chest
        t = d.body("torso_link")
        R = t.xmat.reshape(3, 3)
        target = t.xpos + R @ np.array([0.30, 0.0, -0.05])
        d.body(pkg).xpos[:] = target  # visual only; weld pulls to relpose below
        m.eq_data[eid, :] = 0
        m.eq_data[eid, 0:3] = [0.0, 0.0, 0.0]                       # anchor on body2 (package) frame
        m.eq_data[eid, 3:6] = [0.30, 0.0, -0.05]                     # pose of the package in the torso frame: 30 cm ahead of the chest
        m.eq_data[eid, 6:10] = [1, 0, 0, 0]
        d.eq_active[eid] = 1
        self.carrying = pkg

    TROLLEY_AHEAD = 0.9
    def push_attach(self, tn):
        """kinematic grip of the trolley handle: trolley centre held 0.9 m ahead of the pelvis (labelled simplification)"""
        m, d = self.m, self.d
        eid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_EQUALITY, f"push_{tn}")
        yaw = self.pose[2]; z0 = self.floor * FLOOR_H
        c = np.array([self.pose[0] + self.TROLLEY_AHEAD * np.cos(yaw), self.pose[1] + self.TROLLEY_AHEAD * np.sin(yaw)])
        j = m.joint(f"{tn}_free"); a = j.qposadr[0]
        d.qpos[a:a + 3] = [c[0], c[1], z0 + 0.55]; d.qpos[a + 3:a + 7] = self._yaw_quat(yaw)
        d.qvel[j.dofadr[0]:j.dofadr[0] + 6] = 0
        m.eq_data[eid, :] = 0
        m.eq_data[eid, 3:6] = [self.TROLLEY_AHEAD, 0.0, -0.24]      # pose of body2 (trolley) in body1 (pelvis) frame
        m.eq_data[eid, 6:10] = [1, 0, 0, 0]
        mj.mj_forward(m, d)
        d.eq_active[eid] = 1
        self.pushing = tn

    def push_release(self):
        if self.pushing:
            self.d.eq_active[mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_EQUALITY, f"push_{self.pushing}")] = 0
            self.pushing = None

    def trolley_pose(self, tn):
        b = self.d.body(tn); R = b.xmat.reshape(3, 3)
        return b.xpos.copy(), float(np.arctan2(R[1, 0], R[0, 0]))

    def release(self):
        if self.carrying:
            eid = mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_EQUALITY, f"carry_{self.carrying}")
            self.d.eq_active[eid] = 0
            self.carrying = None

    def body_xy(self, name):
        return self.d.body(name).xpos[:2].copy()
