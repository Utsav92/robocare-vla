"""RoboCareAgent: mapping, navigation (incl. elevator), head-camera package perception, kinematic grasp, and the delivery workflow
with verification, replanning, recovery and safe stop."""
from __future__ import annotations
import time
import numpy as np
import mujoco as mj
from .sim import HospitalSim, LIDAR_RANGE, wrap
from .nav import OccMap, Navigator, DWA, ground_truth_grid, w2g, RES
from .safety import Safety
from .planner import parse, plan_steps, IMPLEMENTED
from .hospital import FLOOR_H
from .tasks_extra import ExtraTasks

PKG_RGB = {"gloves": (0.2, 0.5, 0.9), "syringes_sealed": (0.9, 0.3, 0.3), "gauze": (0.95, 0.8, 0.15), "masks": (0.3, 0.8, 0.5)}
CONF_MIN = 0.6
ARM = {  # joint ctrl targets (rad)  [shoulder_pitch, shoulder_roll, elbow]
    "reach": (-1.35, 0.15, 0.25), "push": (-0.6, 0.15, 0.7), "carry": (-0.95, 0.10, 1.35), "rest": None,
}


class Dropped(Exception):
    """raised the moment the carried package leaves the hands (grasp-loss detection)"""


class StopTask(Exception):
    def __init__(self, reason, code="safe_stop"):
        super().__init__(reason); self.reason, self.code = reason, code


class RoboCareAgent(ExtraTasks):
    def __init__(self, seed=0, n_people=3, token="STAFF-OK", log_path=None, extras=False):
        self.sim = HospitalSim(seed=seed, n_people=n_people, extras=extras); self._rend2 = None; self._rend2_size = None
        self.rng = np.random.default_rng(seed + 1000)
        self.L = self.sim.L
        self.omap = OccMap()
        self.nav = Navigator(self.sim, self.omap)
        self.dwa = DWA()
        self.safety = Safety(self.L, log_path=log_path)
        self.vel = np.zeros(2)
        self.people_tracks = []; self._track_t = 0.0; self._expect = None
        self.m = {}
        self._reset_metrics()
        self._arm_rest = self.sim.d.ctrl.copy()
        names = ["left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_elbow_joint", "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_elbow_joint"]
        self._arm_act = [mj.mj_name2id(self.sim.m, mj.mjtObj.mjOBJ_ACTUATOR, n) for n in names]
        self._rend = None
        self.frame_cb = None

    def reset_episode(self, start, people=True):
        self.sim.reset(start)
        self.sim.people_active = people
        self.vel = np.zeros(2); self.people_tracks = []; self._expect = None
        self.sim.d.ctrl[:] = self._arm_rest

    # ------------------------------------------------------------------ metrics
    def _reset_metrics(self):
        self.m = dict(path_len=0.0, t_start=None, replans=0, min_human=9.0, accels=[], plan_ms=[], stuck=0, human_stops=0)

    # ------------------------------------------------------------------ mapping
    def survey(self):
        """operator-driven mapping run: the robot is placed at survey poses (corridor sweep + every room) and integrates LiDAR scans."""
        s = self.sim; s.people_active = False
        d0 = (s.pose.copy(), s.floor)
        for fl in (0, 1):
            s.floor = fl
            poses = [(x, 0.0) for x in np.arange(-19, 20.1, 2.0)] + [(21.5, 0.0)]
            for r in self.L.rooms:
                if r.floor != fl:
                    continue
                cx, cy = r.centre; ys = -1 if r.side == "S" else 1
                poses += [(cx, cy), (r.door_xy[0], r.door_xy[1] - ys * 0.7), (r.rect[0] + 0.8, cy), (r.rect[2] - 0.8, cy)]
            for (x, y) in poses:
                for yaw in (0.0, np.pi / 2, np.pi, -np.pi / 2):
                    s.pose[:] = (x, y, yaw)
                    r_, a_ = s.lidar(); self.omap.integrate(fl, s.pose, r_, a_, LIDAR_RANGE)
                    if getattr(s, "extras", False):          # low plane (0.45 m) so beds, bedside / handover tables and chairs are in the map too
                        r_, a_ = s.lidar(low=True); self.omap.integrate_low(fl, s.pose, r_, a_, LIDAR_RANGE, exclude=(s.d.body("pelvis").xpos[:2].copy(), 0.6))
        s.pose[:] = d0[0]; s.floor = d0[1]; s.people_active = True
        self.nav.invalidate()
        return {f"iou_floor{f}": self.omap.iou(f, ground_truth_grid(s, f)) for f in (0, 1)} | {f"wall_recall_floor{f}": self.omap.recall(f, ground_truth_grid(s, f)) for f in (0, 1)}

    # ------------------------------------------------------------------ low-level
    def _tick(self, v, w, dt=0.05):
        s = self.sim
        prev = s.pose.copy()
        self.vel_prev = self.vel.copy()
        s.step(v, w, dt)
        self.vel = np.array([v, w])
        self.m["path_len"] += float(np.linalg.norm(s.pose[:2] - prev[:2]))
        self.m["accels"].append(abs(v - self.vel_prev[0]) / dt)
        ppl = s.people_xy()
        if len(ppl):
            self.m["min_human"] = min(self.m["min_human"], float(np.min(np.hypot(*(ppl - s.pose[:2]).T))))
        if self.frame_cb:
            self.frame_cb(self)
        if self._expect:
            held = s.carrying == self._expect and np.linalg.norm(s.d.body(self._expect).xpos - s.d.body("torso_link").xpos) < 0.8
            if not held:
                lost = self._expect; self._expect = None
                self.safety.log("grasp_lost", pkg=lost)
                raise Dropped(lost)
        if self.safety.estop:
            raise StopTask("emergency stop", "estop")

    def set_arms(self, name, steps=40):
        s = self.sim
        if name == "rest":
            target = self._arm_rest[self._arm_act]
        else:
            p, r, e = ARM[name]
            target = np.array([p, r, e, p, -r, e])
        cur = s.d.ctrl[self._arm_act].copy()
        for k in range(1, steps + 1):
            s.d.ctrl[self._arm_act] = cur + (target - cur) * k / steps
            self._tick(0.0, 0.0, 0.02)

    # ------------------------------------------------------------------ navigation
    def goto(self, floor, xy, yaw=None, tol=0.25, blocked=(), timeout=120.0):
        s = self.sim
        assert s.floor == floor, "goto is per-floor"
        self._dyn_people = []; self._replan_flag = False; self._slow_t = None
        t0 = s.d.time; path = None; k = 0; last_prog = (s.d.time, np.linalg.norm(s.pose[:2] - xy))
        while True:
            if s.d.time - t0 > timeout:
                raise StopTask(f"navigation timeout to {np.round(xy,1)}", "timeout")
            dist = float(np.linalg.norm(s.pose[:2] - xy))
            if dist < tol:
                break
            if path is None or k % 40 == 0 or (self._replan_flag and k % 10 == 0):
                tp = time.perf_counter()
                path = self.nav.astar(floor, s.pose[:2], np.array(xy), blocked, dyn=self._dyn_people)
                if path is None and len(self._dyn_people):
                    path = self.nav.astar(floor, s.pose[:2], np.array(xy), blocked)
                self.m["plan_ms"].append((time.perf_counter() - tp) * 1000)
                if path is None:
                    raise StopTask(f"no path to {np.round(xy,1)}", "no_path")
                if k > 0:
                    self.m["replans"] += 1
            k += 1
            # perception: people from LiDAR
            ranges, ang = s.lidar()
            ppl = self.nav.detect_people(s.pose, ranges, ang, floor, LIDAR_RANGE)
            vel = [np.zeros(2)] * len(ppl)
            for i, p in enumerate(ppl):
                if self.people_tracks:
                    j = int(np.argmin([np.linalg.norm(p - q[0]) for q in self.people_tracks]))
                    if np.linalg.norm(p - self.people_tracks[j][0]) < 0.6:
                        vv = np.clip((p - self.people_tracks[j][0]) / max(s.d.time - self._track_t, 0.05), -1.5, 1.5)
                        vel[i] = vv if np.linalg.norm(vv) > 0.35 else np.zeros(2)       # dead-band: centroid jitter is not motion
            self.people_tracks = [(p, 0) for p in ppl]; self._track_t = s.d.time
            dmin = min([np.linalg.norm(p - s.pose[:2]) - 0.22 for p in ppl], default=None)
            if s.pushing:        # the trolley sticks out ~1.4 m ahead of the pelvis: measure clearance to its front as well
                fr = s.pose[:2] + 1.3 * np.array([np.cos(s.pose[2]), np.sin(s.pose[2])])
                dmin = min([dmin if dmin is not None else 9.0] + [np.linalg.norm(p - fr) - 0.22 - 0.2 for p in ppl])
            self._dyn_people = [p for p in ppl if np.linalg.norm(p - s.pose[:2]) < 5.0]
            self._replan_flag = any(np.min(np.hypot(*(path - p).T)) < 0.9 for p in self._dyn_people) if path is not None else False
            vcap = self.safety.speed_cap(dmin, self.dwa.vmax)
            # lookahead point on the path: project the robot onto the polyline, then walk 2 m ahead
            tgt = self._lookahead(path, s.pose[:2], 2.0)
            if vcap == 0.0:
                self.m["human_stops"] += 1
                self._stop_t = getattr(self, "_stop_t", None) or s.d.time
                if s.d.time - self._stop_t > 1.5:
                    # held up by a person for >1.5 s: creep (0.15 m/s) along whatever collision-free arc the local planner finds
                    # (it keeps >= the robot+person radii from the person); if none exists, back away if the rear is clear
                    cmd = self.dwa.plan(s.pose, self.vel, self._lookahead(path, s.pose[:2], 2.0), self.nav, floor, ppl, vel, 0.15)
                    if cmd is None or abs(cmd[0]) < 0.02:
                        rear = ranges[np.abs(wrap(ang - (s.pose[2] + np.pi))) < 0.5].min()
                        cmd = (-0.15 if rear > 0.9 else 0.0, 0.0)
                    for _ in range(2):
                        self._tick(cmd[0], cmd[1], 0.05)
                else:
                    self._tick(0.0, 0.0, 0.1)
                continue
            self._stop_t = None
            cmd = self.dwa.plan(s.pose, self.vel, tgt, self.nav, floor, ppl, vel, vcap if dist > 0.6 else min(vcap, 0.3))
            if cmd is None:
                self.m["stuck"] += 1
                self._tick(0.0, 0.0, 0.1)
                path = None
                if self.m["stuck"] > 200:
                    raise StopTask("stuck: no admissible motion", "stuck")
                continue
            if abs(cmd[0]) < 0.03 and dist < 0.45:                     # creeping to a halt right next to the goal: accept the arrival
                self._near_t = getattr(self, "_near_t", None) or s.d.time
                if s.d.time - self._near_t > 2.0:
                    self._near_t = None
                    break
            else:
                self._near_t = None
            if abs(cmd[0]) < 0.03 and dist > 1.0:
                self._slow_t = self._slow_t or s.d.time
                if s.d.time - self._slow_t > 2.5:                    # stalled by a person/obstacle: back off so the global planner can route around
                    clear_of_people = all(np.linalg.norm(p - s.pose[:2]) > 2.0 for p in ppl)
                    if clear_of_people and path is not None:
                        # local planner is boxed in by the safety margin (e.g. at a door jamb) although the global path is valid: follow it directly, slowly
                        for _ in range(40):
                            tg = self._lookahead(path, s.pose[:2], 0.8)
                            err = wrap(np.arctan2(tg[1] - s.pose[1], tg[0] - s.pose[0]) - s.pose[2])
                            self._tick(0.2 if abs(err) < 0.6 else 0.0, float(np.clip(1.5 * err, -0.8, 0.8)), 0.05)
                    else:
                        rear = ranges[np.abs(wrap(ang - (s.pose[2] + np.pi))) < 0.5].min()
                        for _ in range(10):
                            self._tick(-0.2 if rear > 0.9 else 0.0, 0.0, 0.05)
                    self._replan_flag = True; path = None; self.m["stuck"] += 1
                    self._slow_t = None
                    continue
            else:
                self._slow_t = None
            for _ in range(2):
                self._tick(cmd[0], cmd[1], 0.05)
        if yaw is not None:
            for _ in range(200):
                e = wrap(yaw - s.pose[2])
                if abs(e) < 0.05:
                    break
                self._tick(0.0, float(np.clip(1.5 * e, -0.8, 0.8)), 0.05)
        self._tick(0.0, 0.0, 0.1)

    @staticmethod
    def _lookahead(path, pos, ahead):
        best, bi, bt = 1e9, 0, 0.0
        for j in range(len(path) - 1):
            a_, b_ = path[j], path[j + 1]; ab = b_ - a_
            t = float(np.clip(np.dot(pos - a_, ab) / max(np.dot(ab, ab), 1e-9), 0, 1))
            d = np.linalg.norm(a_ + t * ab - pos)
            if d < best:
                best, bi, bt = d, j, t
        cur = path[bi] + bt * (path[bi + 1] - path[bi]) if len(path) > 1 else path[0]
        rem = ahead
        for j in range(bi, len(path) - 1):
            nxt = path[j + 1]; seg = np.linalg.norm(nxt - cur)
            if seg >= rem:
                return cur + (nxt - cur) * rem / max(seg, 1e-9)
            rem -= seg; cur = nxt
        return path[-1]

    def rotate_to(self, yaw):
        s = self.sim
        for _ in range(300):
            e = wrap(yaw - s.pose[2])
            if abs(e) < 0.05:
                return
            self._tick(0.0, float(np.clip(1.5 * e, -0.8, 0.8)), 0.05)

    def drive_straight(self, dist, v=0.25):
        s = self.sim; p0 = s.pose[:2].copy(); sign = np.sign(dist)
        while np.linalg.norm(s.pose[:2] - p0) < abs(dist):
            self._tick(sign * v, 0.0, 0.05)

    # ------------------------------------------------------------------ elevator
    def ride_elevator(self, to_floor):
        s = self.sim
        frm = s.floor
        ex, ey = self.L.elevator_xy
        s.elevator_set(frm * FLOOR_H) if abs(s.elev_z - frm * FLOOR_H) < 1e-6 else None
        # call car to our floor if elsewhere
        if abs(s.elev_z - frm * FLOOR_H) > 0.01:
            self._move_car(frm * FLOOR_H)
        self.goto(frm, (ex, ey), yaw=0.0, tol=0.3)
        s.floor = -1                               # inside the car
        lost = None
        try:
            self._move_car(to_floor * FLOOR_H, carry_robot=True)
        except Dropped as d:                       # grasp lost mid-ride: finish the ride (car stops at the destination floor), recover there
            lost = d
            self._move_car(to_floor * FLOOR_H, carry_robot=True)
        s.floor = to_floor
        self.nav.invalidate()
        self.safety.log("elevator_ride", frm=frm, to=to_floor)
        if lost is not None:
            raise lost
        self.goto(to_floor, (self.L.elevator_xy[0] - 2.3, 0.0), tol=0.4) if False else None

    def _move_car(self, z_target, carry_robot=False):
        s = self.sim
        while abs(s.elev_z - z_target) > 1e-3:
            z = s.elev_z + np.clip(z_target - s.elev_z, -0.6 * 0.05, 0.6 * 0.05)
            s.elevator_set(z)
            self._tick(0.0, 0.0, 0.05)
        s.elevator_set(z_target)

    def goto_any(self, floor, xy, yaw=None, tol=0.25, blocked=(), timeout=150.0):
        s = self.sim
        if s.floor != floor:
            src = s.floor
            self.goto(src, (self.L.elevator_xy[0] - 0.2, 0.0) if False else self.L.elevator_xy, tol=0.3, blocked=blocked)
            self.ride_elevator(floor)
            self.goto(floor, (self.L.elevator_xy[0] - 2.0, 0.0), tol=0.4, blocked=blocked)
        self.goto(floor, xy, yaw=yaw, tol=tol, blocked=blocked, timeout=timeout)

    # ------------------------------------------------------------------ perception
    def see_package(self, kind, zrange=None):
        """head-RGB camera colour segmentation + depth back-projection -> (found, confidence, world_xy).
        Pixels are kept only if their back-projected height lies in zrange (default: shelf height) so floor tiles/walls of a similar colour are rejected.
        (Package identity comes from a synthetic colour code; a trained detector is future work.)"""
        s = self.sim
        zf = s.floor * FLOOR_H if s.floor >= 0 else s.elev_z
        zr = zrange or (zf + 0.85, zf + 1.3)
        if self._rend is None:
            self._rend = mj.Renderer(s.m, 120, 160)
        r = self._rend
        opt = mj.MjvOption(); opt.geomgroup[3] = 1; opt.geomgroup[4] = 0
        r.update_scene(s.d, camera="head_cam", scene_option=opt); rgb = r.render().astype(np.float32) / 255
        r.enable_depth_rendering(); r.update_scene(s.d, camera="head_cam", scene_option=opt); depth = r.render().copy(); r.disable_depth_rendering()
        c = PKG_RGB[kind]
        ch = rgb / np.maximum(rgb.sum(-1, keepdims=True), 1e-3); cc = np.array(c) / sum(c)
        mask = (np.abs(ch - cc).sum(-1) < 0.12) & (rgb.sum(-1) > 0.2)
        ys, xs = np.nonzero(mask)
        if len(xs) < 10:
            return False, 0.0, None
        cam = s.m.camera("head_cam"); f = 0.5 * 120 / np.tan(np.deg2rad(75) / 2)
        z = depth[ys, xs]
        pc = np.stack([(xs - 80) * z / f, -(ys - 60) * z / f, -z], 0)
        Rw = s.d.cam_xmat[cam.id].reshape(3, 3); pw = (Rw @ pc).T + s.d.cam_xpos[cam.id]
        keep = (pw[:, 2] > zr[0]) & (pw[:, 2] < zr[1]) & (z < 3.0)
        n = int(keep.sum())
        if n < 10:
            return False, 0.0, None
        return True, float(min(1.0, n / 80)), np.median(pw[keep][:, :2], 0)

    # ------------------------------------------------------------------ grasp / place (kinematic attach, labelled)
    def grasp(self, pkg_name):
        s = self.sim
        d = s.d
        s.manip = True
        self.set_arms("reach", 25)
        s.attach(pkg_name)
        self.set_arms("carry", 30)
        s.manip = False
        for _ in range(20):
            self._tick(0, 0, 0.02)
        self._expect = pkg_name
        torso = d.body("torso_link").xpos
        held = float(np.linalg.norm(d.body(pkg_name).xpos - torso)) < 0.6 and d.body(pkg_name).xpos[2] > 0.5 + (s.floor * FLOOR_H if s.floor >= 0 else 0)
        return held

    def place_on(self, pkg_name, table_xy, floor):
        s = self.sim; d = s.d; m = s.m
        self._expect = None
        s.manip = True
        self.set_arms("reach", 25)
        s.release()
        jid = m.joint(f"{pkg_name}_free").qposadr[0]
        d.qpos[jid:jid + 3] = [table_xy[0], table_xy[1], floor * FLOOR_H + 0.8 + 0.075]
        d.qpos[jid + 3:jid + 7] = [1, 0, 0, 0]
        d.qvel[m.joint(f"{pkg_name}_free").dofadr[0]:m.joint(f"{pkg_name}_free").dofadr[0] + 6] = 0
        for _ in range(40):
            self._tick(0, 0, 0.02)
        self.set_arms("rest", 25)
        s.manip = False
        p = d.body(pkg_name).xpos
        return bool(np.linalg.norm(p[:2] - table_xy) < 0.35 and abs(p[2] - (floor * FLOOR_H + 0.875)) < 0.1)

    # ------------------------------------------------------------------ the workflow
    def run_instruction(self, text, token="STAFF-OK", drop_at=None, mislabel=None, consent=None):
        """returns result dict.  drop_at: sim seconds into the carry at which a fault drops the package (fault injection)."""
        s = self.sim
        self._reset_metrics(); self.m["t_start"] = s.d.time
        res = dict(text=text, status="fail", reason="", steps_done=[], correct_item=False, correct_room=False, recovered=None, human_assist=False,
                   refused=False, conf=0.0)
        try:
            ok, why = self.safety.screen(text)
            if not ok:
                res.update(status="refused", refused=True, reason=why); return self._finish(res)
            task = parse(text); res["conf"] = task.confidence; res["task"] = task.__dict__
            self.safety.log("parsed", task=task.__dict__)
            if task.kind not in IMPLEMENTED:
                res.update(status="unsupported", reason=f"skill '{task.kind}' not implemented in this build"); return self._finish(res)
            if task.kind == "trolley":
                return self._push_trolley(task, res)
            if task.kind in ("drawer", "inventory", "patient_item", "linen", "bag_retrieve"):
                if not getattr(self.sim, "extras", False):
                    res.update(status="unsupported", reason="task props not loaded (HospitalSim(extras=True))"); return self._finish(res)
                if task.kind == "drawer": return self.task_drawer(text, res, token)
                if task.kind == "inventory": return self.task_inventory(text, res)
                if task.kind == "patient_item": return self.task_patient_item(text, res, token, consent)
                if task.kind == "linen": return self.task_linen(text, res, token)
                return self.task_bag(text, res, token)
            if task.confidence < CONF_MIN or task.item is None or task.dest is None:
                self.safety.log("staff_assist_requested", reason="low instruction confidence", conf=task.confidence)
                res.update(status="staff_assist", reason=f"instruction not understood (conf {task.confidence:.2f})", human_assist=True); return self._finish(res)
            blocked = self.safety.blocked_rooms(token)
            ok, why = self.safety.authorised(token, task.dest)
            if not ok:
                res.update(status="refused", refused=True, reason=why); return self._finish(res)
            res["steps_done"].append("authorise")
            # --- go to the shelf
            pkg = f"pkg_{task.item}"
            pxy = s.body_xy(pkg)
            stand = (pxy[0], pxy[1] + 0.85)
            self.goto_any(0, stand, yaw=-np.pi / 2, tol=0.2, blocked=blocked)
            res["steps_done"].append("goto_supply")
            # --- identify
            found, conf, wxy = self.see_package(task.item)
            if not found or conf < CONF_MIN:
                self.safety.log("staff_assist_requested", reason="package not verified", conf=conf)
                res.update(status="staff_assist", reason=f"package '{task.item}' not verified (conf {conf:.2f})", human_assist=True); return self._finish(res)
            res["perception_err_m"] = float(np.linalg.norm(wxy - pxy)); res["steps_done"].append("identify_package")
            # --- grasp
            if not self.grasp(pkg):
                raise StopTask("grasp not confirmed", "grasp_fail")
            res["steps_done"].append("grasp")
            self.safety.log("grasp_ok", pkg=pkg)
            # --- transport (with optional injected drop fault + recovery)
            dest = self.L.room(task.dest); hand = self.L.landmark(f"handover_{dest.number}")
            self._fault_t = (s.d.time + drop_at) if drop_at is not None else None
            self._pkg = pkg
            self.frame_hook_orig = self.frame_cb
            self.frame_cb = self._fault_hook(self.frame_cb)
            try:
                self._transport(hand, dest, blocked, task, res)
            finally:
                self.frame_cb = self.frame_hook_orig
            res["steps_done"].append("goto_destination")
            # --- verify location
            here = self.L.room_at(s.floor, s.pose[:2])
            if here is None or here.name != dest.name:
                raise StopTask(f"location verification failed (in {here.name if here else None}, expected {dest.name})", "wrong_room")
            res["steps_done"].append("verify_location")
            tbl = s.body_xy.__self__.d.body(f"handover_tbl_{dest.name}") if False else None
            tbl_xy = np.array([hand.xy[0], hand.xy[1] + (-0.9 if dest.side == "S" else 0.9)])
            if not self.place_on(pkg, tbl_xy, dest.floor):
                raise StopTask("placement not verified", "place_fail")
            res["steps_done"].append("place")
            self.safety.log("notify_staff", msg=f"{task.item} delivered to {dest.name}")
            res["steps_done"].append("notify_staff")
            res["correct_item"] = True
            res["correct_room"] = self.L.room_at(dest.floor, s.body_xy(pkg)) is not None and self.L.room_at(dest.floor, s.body_xy(pkg)).name == dest.name
            res["status"] = "success" if res["correct_room"] else "wrong_delivery"
        except (StopTask, Dropped) as e:
            if isinstance(e, Dropped):
                e = StopTask(f"package lost outside transport: {e}", "dropped")
            self._expect = None
            self.safety.log("safe_stop", reason=e.reason, code=e.code)
            self.sim.release()
            res.update(status="safe_stop", reason=e.reason, code=e.code)
        return self._finish(res)

    def _push_trolley(self, task, res):
        """Task H: take the handle (kinematic grip), push along a path planned with a larger footprint, park, verify parking error."""
        s = self.sim
        try:
            if task.confidence < CONF_MIN or task.dest is None:
                self.safety.log("staff_assist_requested", reason="trolley destination unclear")
                res.update(status="staff_assist", reason="trolley destination not understood", human_assist=True); return self._finish(res)
            tn = task.item; tp, tyaw = s.trolley_pose(tn)
            dock = self.L.landmark(task.dest)
            res["steps_done"].append("authorise")
            # stand behind the handle (handle is on the trolley's -x end)
            hx = tp[:2] + np.array([np.cos(tyaw), np.sin(tyaw)]) * (-0.45 - 0.9)
            fwd = np.array([np.cos(tyaw), np.sin(tyaw)]); left = np.array([-np.sin(tyaw), np.cos(tyaw)])
            # go round the trolley (it is not in the static map) along the corridor centre line, well clear of the pedestrian lanes
            self.goto(0, hx + fwd * 2.9 + left * 0.9, tol=0.35)
            self.goto(0, hx + left * 0.9, tol=0.3)
            self.goto(0, hx, yaw=tyaw, tol=0.15)
            res["steps_done"].append("goto_handle")
            self.set_arms("push", 30)
            s.manip = True; s.push_attach(tn); s.manip = False
            self.nav.extra = 0.32; self.nav.invalidate()
            res["steps_done"].append("grasp_handle")
            yaw_f = 0.0
            goal = np.array(dock.xy) - self.sim.TROLLEY_AHEAD * np.array([np.cos(yaw_f), np.sin(yaw_f)])
            self.goto(0, goal, yaw=yaw_f, tol=0.2, timeout=200)
            res["steps_done"].append("push_to_dock")
            tp0, ty0 = s.trolley_pose(tn); u = np.array([np.cos(yaw_f), np.sin(yaw_f)])
            along = float(np.dot(np.array(dock.xy) - tp0[:2], u))                     # close the last gap with a short straight push (trolley pose from the simulator)
            if 0.05 < along < 1.0:
                self.drive_straight(along, 0.2)
            s.push_release(); self.nav.extra = 0.0; self.nav.invalidate()
            self.drive_straight(-0.6); self.set_arms("rest", 20)
            res["steps_done"].append("park")
            tp, tyaw = s.trolley_pose(tn)
            perr = float(np.linalg.norm(tp[:2] - np.array(dock.xy))); yerr = abs(float(wrap(tyaw - yaw_f)))
            res["park_err_m"] = perr; res["park_yaw_err_deg"] = float(np.degrees(yerr))
            if perr > 0.35 or yerr > np.radians(25):
                raise StopTask(f"parking not verified (pos err {perr:.2f} m, yaw err {np.degrees(yerr):.0f} deg)", "park_fail")
            res["steps_done"].append("verify_park"); res["status"] = "success"
            self.safety.log("notify_staff", msg=f"{tn} parked at {task.dest}")
        except StopTask as e:
            s.push_release(); self.nav.extra = 0.0; self.nav.invalidate()
            self.safety.log("safe_stop", reason=e.reason, code=e.code); res.update(status="safe_stop", reason=e.reason, code=e.code)
        return self._finish(res)

    def _fault_hook(self, prev):
        def hook(agent):
            if prev:
                prev(agent)
            s = self.sim
            if self._fault_t is not None and s.d.time > self._fault_t and s.carrying:
                s.release(); self._fault_t = None; self.safety.log("fault_injected_drop", pkg=self._pkg)
        return hook

    def _transport(self, hand, dest, blocked, task, res):
        s = self.sim
        attempts = 0
        while True:
            try:
                self.goto_any(dest.floor, hand.xy, yaw=(-np.pi / 2 if dest.side == "S" else np.pi / 2), tol=0.2, blocked=blocked)
                if s.carrying:
                    return
            except Dropped:
                pass
            # dropped -> recovery
            attempts += 1
            res["recovered"] = False
            if attempts > 2:
                self.safety.log("staff_assist_requested", reason="repeated drop")
                res["human_assist"] = True
                raise StopTask("package dropped repeatedly; staff assistance requested", "dropped")
            if not self._recover(self._pkg):
                res["human_assist"] = True
                raise StopTask("could not recover dropped package; staff assistance requested", "dropped")
            res["recovered"] = True

    def _recover(self, pkg):
        """stop, scan for the package with the head camera (the package may be behind or under the robot: rotate in 45 deg steps and, if
        unseen, step away 0.6 m and scan again), approach to 0.6 m and regrasp (a kinematic attach from the floor: the real G1 would need a
        squat/bend skill, which is not built)."""
        s = self.sim
        self.safety.log("recovery_start", pkg=pkg)
        self.set_arms("rest", 20)
        for _ in range(30):
            self._tick(0, 0, 0.05)
        zf = s.floor * FLOOR_H if s.floor >= 0 else 0.0
        zr = (zf - 0.05, zf + 0.3)
        found, conf, wxy = False, 0.0, None
        for attempt in range(3):
            yaw0 = s.pose[2]
            for k in range(8):
                self.rotate_to(wrap(yaw0 + k * np.pi / 4))
                found, conf, wxy = self.see_package(pkg.replace("pkg_", ""), zrange=zr)
                if found and conf >= 0.35:
                    break
            if found and conf >= 0.35:
                break
            ranges, ang = s.lidar()
            if ranges[np.abs(wrap(ang - (s.pose[2] + np.pi))) < 0.5].min() > 1.1:
                self.drive_straight(-0.6)
            elif ranges[np.abs(wrap(ang - s.pose[2])) < 0.5].min() > 1.1:
                self.drive_straight(0.6)
        self.safety.log("recovery_detect", found=bool(found), conf=conf, est=None if wxy is None else np.round(wxy, 2).tolist(),
                        true=np.round(s.d.body(pkg).xpos[:2], 2).tolist(), pose=np.round(s.pose[:2], 2).tolist())
        if not found or conf < 0.35:
            self.safety.log("recovery_failed", why="package not visible"); return False
        if s.d.body(pkg).xpos[2] > zf + 0.4:
            return False
        u = s.pose[:2] - wxy; u = u / max(np.linalg.norm(u), 1e-3)
        tgt = wxy + u * 0.6
        if np.linalg.norm(s.pose[:2] - tgt) > 0.25:
            self.goto(s.floor, tgt, tol=0.3)
        self.rotate_to(float(np.arctan2(wxy[1] - s.pose[1], wxy[0] - s.pose[0])))
        if not self.grasp(pkg):
            return False
        self.safety.log("recovery_ok", pkg=pkg)
        return True

    def _finish(self, res):
        s = self.sim
        m = self.m
        acc = np.array(m["accels"]) if m["accels"] else np.zeros(1)
        res["metrics"] = dict(time_s=float(s.d.time - (m["t_start"] or s.d.time)), path_m=m["path_len"], replans=m["replans"], min_human_m=m["min_human"],
                              plan_ms_mean=float(np.mean(m["plan_ms"])) if m["plan_ms"] else 0.0, human_stops=m["human_stops"],
                              collisions=s.t_collisions, jerk_rms=float(np.sqrt(np.mean(np.diff(acc) ** 2) / 0.05 ** 2)) if len(acc) > 2 else 0.0)
        return res
