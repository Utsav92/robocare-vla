"""Two-floor hospital (rooms, corridors, ELEVATOR car) for the LEARNED G1: the legs are the frozen learned walker; only the walking command (vx, wz)
comes from a classical A* + pure-pursuit planner.  The elevator car is a kinematic (mocap) platform that the robot rides standing on it.
Geometry comes from robocare/hospital.py (the same layout as the original demo); it is NOT NVIDIA-derived, so this file and results are shareable."""
from __future__ import annotations
import numpy as np, mujoco
from scipy import ndimage
from robocare.hospital import build_layout, add_hospital, FLOOR_H, X0, X1, Y0, Y1
from robocare.learn.place_env import G1Place
from robocare.learn.lift_env import BOX_HALF
from robocare.learn.navnv import NVMap, PurePursuit, wrap
from robocare.learn.mission_env import rot

TZ = 0.69
L = build_layout()


def _hook(spec, tz):
    add_hospital(spec, L, props=False, gap=0.02)
    for b in list(spec.bodies):                                                  # the car is driven kinematically: it must only collide with the robot, never with the static building
        if b.name != 'elevator' and b.name != 'world' and not b.name.startswith('mt') and len(list(b.joints)) == 0 and b.name in ('') or (b.name.startswith(('shell', 'walls_', 'fill_', 'lobby', 'slab', 'furniture')) and b.name != 'elevator'):
            e = spec.add_exclude(); e.bodyname1 = 'elevator'; e.bodyname2 = b.name
    e = spec.add_exclude(); e.bodyname1 = 'elevator'; e.bodyname2 = 'world'
    for n in ("mt1", "mt2"):
        b = spec.worldbody.add_body(); b.name = n; b.mocap = True; b.pos = [0, 0, 0]
        t = b.add_geom(); t.name = "g" + n; t.type = mujoco.mjtGeom.mjGEOM_BOX; t.size = [0.30, 0.6, tz / 2]; t.pos = [0, 0, tz / 2]; t.rgba = [0.5, 0.6, 0.7, 1]; t.friction = [1, 0.005, 0.0001]


class MF(G1Place):
    def __init__(self, seed=0, walker="checkpoints/walk3/walker_v3.pt", lift_ckpt="checkpoints/liftfree3/lift_v3.pt", **kw):
        super().__init__(seed, False, lift_ckpt=lift_ckpt, free=True, walker=walker, tz=TZ, hook=_hook, **kw)
        m = self.m; old = m.geom("table").id; m.geom_contype[old] = 0; m.geom_conaffinity[old] = 0; m.geom_rgba[old, 3] = 0
        self.mb = [m.body("mt1").mocapid[0], m.body("mt2").mocapid[0]]; self.ejq = m.jnt_qposadr[m.joint("elev_z").id]; self.ejv = m.jnt_dofadr[m.joint("elev_z").id]
        self.robot_bodies = set(b for b in range(m.nbody) if m.body_rootid[b] == self.pel) - {self.box} if False else set(b for b in range(1, m.nbody) if m.body_rootid[b] == m.body_rootid[self.pel])
        self.static = set(g for g in range(m.ngeom) if m.body_weldid[m.geom_bodyid[g]] == 0 and g != m.geom("floor").id and g != old and not m.geom(g).name.startswith("slab"))
        self.fz = 0.0; self.car_z = 0.0; self.car_goal = 0.0; self.car_v = 0.0; self.car_vmax = 0.4; self.car_acc = 0.25; self._pre = self._car_step; self.station = []
        self.d.qpos[self.ejq] = 0.0

    # -- elevator car: trapezoid velocity profile (0.6 m/s max, 0.5 m/s^2), integrated every physics substep
    def _car_step(self):
        dt = self.m.opt.timestep; e = self.car_goal - self.car_z
        if abs(e) < 1e-4 and abs(self.car_v) < 1e-3: self.car_v = 0.0; self.car_z = self.car_goal
        else:
            vmax, acc = self.car_vmax, self.car_acc; vdes = np.sign(e) * min(vmax, np.sqrt(2 * acc * abs(e)))
            self.car_v += np.clip(vdes - self.car_v, -acc * dt, acc * dt); self.car_z += self.car_v * dt
        self.d.qpos[self.ejq] = self.car_z; self.d.qvel[self.ejv] = self.car_v

    def _put_table(self, k, s, fz):
        x, y, yaw = s; c = np.array([x, y]) + rot(yaw) @ [0.62, 0.0]
        self.d.mocap_pos[self.mb[k]] = [c[0], c[1], fz]; self.d.mocap_quat[self.mb[k]] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]

    def reset_multi(self, start, floor=0, box=False, table2=None, table2_floor=0):
        """robot at start=(x,y,yaw) on `floor`.  If box: a table + box in front of the robot (to be lifted).  table2=(x,y,yaw): second table (place target)."""
        m, d = self.m, self.d; mujoco.mj_resetData(m, d); self.fz = fz = floor * FLOOR_H; x, y, yaw = start
        self.car_z = self.car_goal = 0.0 if floor == 0 else FLOOR_H; self.car_v = 0.0; d.qpos[self.ejq] = self.car_z
        self._put_table(0, start if box else (1e3, 1e3, 0.0), fz); self._put_table(1, table2 if table2 else (1e3, 1e3, 0.0), table2_floor * FLOOR_H)
        d.qpos[0:7] = [x, y, fz + 0.80, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        for i, a in enumerate(self.jq): d.qpos[a] = self.q0[i]
        d.ctrl[:] = self.q0; fb = m.jnt_qposadr[m.body_jntadr[self.box]]
        if box: bxy = np.array([x, y]) + rot(yaw) @ [0.42, 0.0]; d.qpos[fb:fb + 3] = [bxy[0], bxy[1], fz + TZ + BOX_HALF[2] + 0.002]
        else: d.qpos[fb:fb + 3] = [1e3, 1e3, 5.0]
        d.qpos[fb + 3:fb + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        self.arm_t = self.arm0.copy(); self.fing_l = self.fing_r = 0.0; self.last_a = np.zeros(16); self.wlast = np.zeros(12); self.cmd = np.zeros(3); self.wphase = 0.0
        self.t = 0; self.hold = 0; self.noc = 0; self.hold_ok = True; self.collisions = 0; self.goal = np.array([0.30, 0.0, 0.30]); self.rest = fz + TZ + BOX_HALF[2]; self.carrying = False; self.dropped = False; self.arm_fn = None
        mujoco.mj_forward(m, d)
        for _ in range(75): self._apply(np.zeros(16))
        self._o = self._obs(); return self._o

    def pose(self):
        R = self.d.xmat[self.pel].reshape(3, 3); return self.d.xpos[self.pel][0], self.d.xpos[self.pel][1], float(np.arctan2(R[1, 0], R[0, 0]))
    def floor_of(self): return int(round((self.d.xpos[self.pel][2] - 0.8) / FLOOR_H)) if not self.on_car else -1
    on_car = False
    def robot_down(self): return (self.d.qpos[2] - self.fz) < 0.45 or self._rel_g() > -0.5
    def advance(self, a): self._apply(np.clip(a, -1, 1)); self.last_a = np.clip(a, -1, 1); self.t += 1; self.count_collisions(); return self._obs()
    arm_fn = None; _o = None; carrying = False; dropped = False
    def tick(self):
        a = np.zeros(16) if self.arm_fn is None else np.clip(self.arm_fn(self._o), -1, 1); self._o = self.advance(a)
        if self.carrying and self.d.xpos[self.box][2] < self.d.xpos[self.pel][2] - 0.6: self.dropped = True
    def held(self):
        c = self._contacts(); gd = np.linalg.norm(self._rel(self.d.xpos[self.box]) - np.array([0.30, 0.0, 0.30])); return c["L"] > 0 and c["R"] > 0, gd
    def count_collisions(self):
        for k in range(self.d.ncon):
            a, b = self.d.contact[k].geom1, self.d.contact[k].geom2
            if (a in self.static and self.m.geom_bodyid[b] in self.robot_bodies) or (b in self.static and self.m.geom_bodyid[a] in self.robot_bodies): self.collisions += 1; return


class MFMap(NVMap):
    """Per-floor occupancy from the compiled static box geoms inside the robot's body-height band; same planner as the NVIDIA map."""
    def __init__(self, env, floor, robot_radius=0.38, res=0.05, step=2):
        m, d = env.m, env.d; mujoco.mj_forward(m, d); self.res = res; self.x0, self.y0 = X0, Y0; W, H = int((X1 - X0) / res) + 1, int((Y1 - Y0) / res) + 1
        occ = np.zeros((W, H), bool); zlo, zhi = floor * FLOOR_H + 0.15, floor * FLOOR_H + 1.5
        for g in env.static:
            if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_BOX: continue
            p = d.geom_xpos[g]; sz = m.geom_size[g]
            if p[2] + sz[2] < zlo or p[2] - sz[2] > zhi: continue
            i0, i1 = int((p[0] - sz[0] - X0) / res), int(np.ceil((p[0] + sz[0] - X0) / res)); j0, j1 = int((p[1] - sz[1] - Y0) / res), int(np.ceil((p[1] + sz[1] - Y0) / res))
            occ[max(i0, 0):min(i1 + 1, W), max(j0, 0):min(j1 + 1, H)] = True
        self.occ = occ; self.free_fine = ~ndimage.binary_dilation(occ, iterations=int(0.12 / res))
        rr = int(robot_radius / res); yy, xx = np.ogrid[-rr:rr + 1, -rr:rr + 1]
        self.inf = ndimage.binary_dilation(occ, structure=(xx * xx + yy * yy <= rr * rr)); self.dist = ndimage.distance_transform_edt(~self.inf) * res; self.step = step; self.floor = floor


def walk_path(env, path, tol=0.30, max_steps=None, vmax=0.5, on_step=None, final_slow=True):
    """Learned walker follows an A* path (pure pursuit).  Returns (ok, reason)."""
    pp = PurePursuit(path, vmax=vmax); z = np.zeros(16)
    if max_steps is None: max_steps = int(sum(np.hypot(*(np.array(path[k + 1]) - path[k])) for k in range(len(path) - 1)) / 0.15 * 50) + 600
    for _ in range(max_steps):
        x, y, yaw = env.pose(); cmd, dist = pp.cmd(x, y, yaw)
        if np.hypot(x - path[-1][0], y - path[-1][1]) < tol: env.cmd = np.zeros(3); return True, None
        if env.carrying:                                                          # stay inside the carry gait's trained turn-rate range (|wz| <= 0.5); in-place turns at 0.4 rad/s were measured to be fine (10/10)
            cmd = cmd.copy(); cmd[2] = float(np.clip(cmd[2], -0.45, 0.45))
        env.cmd = cmd; env.tick()
        if on_step: on_step(env)
        if env.robot_down() or env.dropped: return False, "fell"
    env.dbg_last = dict(pose=env.pose(), cmd=env.cmd.tolist(), k=pp.k, n=len(path), tgt=path[min(pp.k + 1, len(path) - 1)], goal=path[-1], v=env.d.qvel[:3].round(2).tolist())
    return False, "timeout"


def turn_to(env, yaw_t, on_step=None, tol=0.15, max_steps=1200, ccw=False):
    z = np.zeros(16)
    for _ in range(max_steps):
        e = wrap(yaw_t - env.pose()[2])
        if abs(e) < tol: env.cmd = np.zeros(3); return True
        env.cmd = np.array([0.0, 0.0, 0.4 if ccw else float(np.clip(1.2 * e, -0.4, 0.4))]); env.tick()
        if on_step: on_step(env)
        if env.robot_down() or env.dropped: return False
    return False


def arc_turn(env, yaw_t, on_step=None, tol=0.3, max_steps=1500, sgn=-1):
    """turn while creeping forward (an arc): the carry gait was trained with vx >= 0.15 and never with pure in-place rotation"""
    for _ in range(max_steps):
        e = wrap(yaw_t - env.pose()[2])
        if abs(e) < tol: env.cmd = np.zeros(3); return True
        env.cmd = np.array([0.16, 0.0, float(sgn * np.clip(abs(1.2 * e), 0.3, 0.45))]); env.tick()
        if on_step: on_step(env)
        if env.robot_down() or env.dropped: return False
    return False


def hold(env, n, on_step=None):
    env.cmd = np.zeros(3); z = np.zeros(16)
    for _ in range(n):
        env.tick()
        if on_step: on_step(env)
        if env.robot_down() or env.dropped: return False
    return True


def ride_elevator(env, maps, to_floor, on_step=None, info=None):
    """Learned walker walks into the car, stands while the (mocap) car moves, walks out.  Returns (ok, reason)."""
    x, y, yaw = env.pose(); f0 = int(round((env.fz) / FLOOR_H)); ex, ey = L.elevator_xy
    env.car_goal = f0 * FLOOR_H                                                     # call the car to this floor
    ok, why = walk_path(env, maps[f0].plan((x, y), (ex - 3.0, 0.0)) or [(x, y), (ex - 3.0, 0.0)], tol=0.35, on_step=on_step) if np.hypot(x - (ex - 3.0), y) > 0.5 else (True, None)
    if not ok: return False, "to_lobby_" + why
    env.cmd = np.zeros(3)
    ok, why = walk_path(env, [(ex - 3.0, 0.0), (ex - 0.4, -0.5)], tol=0.25, on_step=on_step, vmax=0.3)               # into the car on the -y side: the counter-clockwise in-place turn drifts ~+1 m to +y, ending near the centre (hole is only +-1.42 m wide)
    if not ok: return False, "enter_" + why
    if not hold(env, 60, on_step): return False, "fell_in_car"
    if not turn_to(env, np.pi, on_step, tol=0.25, ccw=True): return False, "turn_in_car_fell"                                            # face the door BEFORE the ride (car at rest)
    if not hold(env, 60, on_step): return False, "fell_in_car"
    if info is not None: info["car_pose_after_turn"] = [float(v) for v in env.pose()]
    env.car_goal = to_floor * FLOOR_H
    for _ in range(3000):
        if abs(env.car_z - env.car_goal) < 1e-3 and env.car_v == 0.0: break
        env.fz = env.car_z; env.cmd = np.zeros(3); env.tick()
        if on_step: on_step(env)
        if env.robot_down() or env.dropped: return False, "fell_riding"
    if not hold(env, 100, on_step): return False, "fell_after_ride"
    env.fz = to_floor * FLOOR_H
    x, y, _ = env.pose(); ok, why = walk_path(env, [(x, y), (ex - 3.0, 0.0)], tol=0.3, on_step=on_step, vmax=0.3)
    return (ok, None if ok else "exit_" + why)


def room_stop(mp, name):
    """free point inside the room with the most clearance (robot radius already inflated), nearest the room centre"""
    r = L.room(name); x0, y0, x1, y1 = r.rect; cx, cy = r.centre; best = None
    for x in np.arange(x0 + 0.8, x1 - 0.8, 0.25):
        for y in np.arange(y0 + 0.8, y1 - 0.8, 0.25):
            if not mp.free(x, y): continue
            i, j = mp.to_cell(x, y); sc = min(mp.dist[i, j], 0.6) * 3 - np.hypot(x - cx, y - cy) * 0.5
            if best is None or sc > best[0]: best = (sc, (float(x), float(y)))
    return best[1] if best else None


def sample_station(mp, room, rng, tries=4000):
    """(x, y, yaw) inside `room` with a free table footprint (depth 1.3 m) in front and a clear lane behind."""
    x0, y0, x1, y1 = L.room(room).rect
    for _ in range(tries):
        x, y = float(rng.uniform(x0 + 0.8, x1 - 0.8)), float(rng.uniform(y0 + 0.8, y1 - 0.8)); yaw = float(rng.permutation(np.arange(0, 2 * np.pi, np.pi / 2))[0])
        if mp.free(x, y) and mp.station_ok(x, y, yaw): return (x, y, yaw)
    return None
