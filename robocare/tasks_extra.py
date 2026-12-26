"""Tasks A, C, D, E, F for RoboCareAgent (needs HospitalSim(extras=True)).  Same honesty rules as the delivery stack:
navigation, perception (head-camera colour codes), safety and verification are real; the hand-object interaction is kinematic
(attach weld, slide joints driven by the robot's own motion, hinge fold).  No learned manipulation here."""
from __future__ import annotations
import numpy as np
import mujoco as mj
from scipy import ndimage
from .extras_scene import EXTRA_RGB, PATIENT_ITEMS, VALUABLES, STOCK, PAR, MAXN, DRAWER_UNIT, INV_SHELF, LINEN_TABLE, BAG_TABLE
from .hospital import FLOOR_H
from .sim import wrap

CONSENT = "PATIENT-OK"
HZ = 0.0


def _err():
    from . import robot
    return robot.StopTask, robot.Dropped


class ExtraTasks:
    # ------------------------------------------------------------------ perception (generic colour blobs)
    def blobs(self, rgb, zr, min_px=6, size=(240, 320), maxd=3.5):
        """head camera -> colour mask -> back-project with depth -> keep points in height band zr -> connected components.
        returns list of dicts(n_px, xy, z)."""
        s = self.sim; h, w = size
        if getattr(self, "_rend2", None) is None or self._rend2_size != size:
            self._rend2 = mj.Renderer(s.m, h, w); self._rend2_size = size
        r = self._rend2; opt = mj.MjvOption(); opt.geomgroup[3] = 1; opt.geomgroup[4] = 0
        r.update_scene(s.d, camera="head_cam", scene_option=opt); img = r.render().astype(np.float32) / 255
        r.enable_depth_rendering(); r.update_scene(s.d, camera="head_cam", scene_option=opt); depth = r.render().copy(); r.disable_depth_rendering()
        ch = img / np.maximum(img.sum(-1, keepdims=True), 1e-3); cc = np.array(rgb) / sum(rgb)
        mask = (np.abs(ch - cc).sum(-1) < 0.12) & (img.sum(-1) > 0.25)
        cam = s.m.camera("head_cam"); f = 0.5 * h / np.tan(np.deg2rad(75) / 2); Rw = s.d.cam_xmat[cam.id].reshape(3, 3)
        ys, xs = np.nonzero(mask)
        if len(xs) == 0:
            return []
        z = depth[ys, xs]
        pc = np.stack([(xs - w / 2) * z / f, -(ys - h / 2) * z / f, -z], 0); pw = (Rw @ pc).T + s.d.cam_xpos[cam.id]
        keep = (pw[:, 2] > zr[0]) & (pw[:, 2] < zr[1]) & (z < maxd)
        m2 = np.zeros_like(mask); m2[ys[keep], xs[keep]] = True
        lab, n = ndimage.label(m2); out = []
        zmap = np.full(mask.shape + (3,), np.nan); zmap[ys, xs] = pw
        for i in range(1, n + 1):
            sel = lab == i
            if sel.sum() >= min_px:
                p = zmap[sel]; out.append(dict(n_px=int(sel.sum()), xy=np.nanmedian(p[:, :2], 0), z=float(np.nanmedian(p[:, 2]))))
        return out

    def _stand(self, floor, xy, yaw, tol=0.2, blocked=()):
        self.goto_any(floor, xy, yaw=yaw, tol=tol, blocked=blocked); self.rotate_to(yaw)

    def _stand_safe(self, floor, xy, yaw, tol=0.2, blocked=(), levels=(0.30, 0.22, 0.14, 0.08)):
        """carry-pose navigation: try the widest body clearance first and fall back to narrower ones only if no path exists (doorways)"""
        StopTask, _ = _err(); last = None
        for ex in levels:
            self._clearance(ex)
            try:
                self.goto_any(floor, xy, yaw=yaw, tol=tol, blocked=blocked); self.rotate_to(yaw); return
            except StopTask as e:
                if e.code not in ("no_path", "stuck", "timeout"): raise
                last = e
                if e.code == "stuck":                                   # free ourselves: reverse a little if the LiDAR sees room behind
                    ranges, ang = self.sim.lidar()
                    if ranges[np.abs(wrap(ang - (self.sim.pose[2] + np.pi))) < 0.5].min() > 0.9: self.drive_straight(-0.3, 0.12)
        raise last

    def _clearance(self, extra):
        """extra inflation (m) of the planner's costmap: the arms stick out when carrying, so the planner keeps the whole body further from furniture"""
        self.nav.extra = extra; self.nav.invalidate()

    def _place_at(self, pkg, xy, z):
        s = self.sim; d = s.d; m = s.m; self._expect = None
        s.manip = True; self.set_arms("reach", 25); s.release()
        j = m.joint(f"{pkg}_free"); a = j.qposadr[0]
        d.qpos[a:a + 3] = [xy[0], xy[1], z]; d.qpos[a + 3:a + 7] = [1, 0, 0, 0]; d.qvel[j.dofadr[0]:j.dofadr[0] + 6] = 0
        for _ in range(40): self._tick(0, 0, 0.02)
        self.set_arms("rest", 25); s.manip = False
        return d.body(pkg).xpos.copy()

    # ------------------------------------------------------------------ episode set-up (the evaluation harness decides where things are)
    def setup_drawer(self, which=1, item="drawerkit"):
        s = self.sim; ex = s.info["extras"]; m, d = s.m, s.d
        for nm, dx, dz in (("drawerkit", 0.10, 0.0), ("drawerdecoy", -0.18, 0.0)):
            j = m.joint(f"pkg_{nm}_free"); a = j.qposadr[0]
            zc = 0.25 if (nm == "drawerkit") == (which == 0) else 0.65               # kit in `which`, decoy in the other drawer
            d.qpos[a:a + 3] = [DRAWER_UNIT[0] + dx, DRAWER_UNIT[1] - 0.02, zc - 0.14 + 0.01 + 0.04]; d.qpos[a + 3:a + 7] = [1, 0, 0, 0]; d.qvel[j.dofadr[0]:j.dofadr[0] + 6] = 0
        mj.mj_forward(m, d)

    def setup_inventory(self, counts):
        s = self.sim; ex = s.info["extras"]; m, d = s.m, s.d
        for kind in STOCK:
            for i, (bn, slot) in enumerate(ex["inv_items"][kind]):
                mid = m.body(bn).mocapid[0]
                d.mocap_pos[mid] = slot if i < counts.get(kind, 0) else [100, 100, 0.5]
        mj.mj_forward(m, d)

    def setup_patient_item(self, item, room_name):
        s = self.sim; m, d = s.m, s.d; r = self.L.room(room_name); h = self.L.landmark(f"handover_{r.number}")
        j = m.joint(f"pkg_{item}_free"); a = j.qposadr[0]; hz = s.info["extras"]["item_h"][item]
        d.qpos[a:a + 3] = [h.xy[0], h.xy[1] + (-0.9 if r.side == "S" else 0.9), r.floor * FLOOR_H + 0.8 + hz + 0.003]; d.qpos[a + 3:a + 7] = [1, 0, 0, 0]; d.qvel[j.dofadr[0]:j.dofadr[0] + 6] = 0
        mj.mj_forward(m, d)

    def setup_linen(self, dx=0.0, dy=0.0):
        s = self.sim; m, d = s.m, s.d; ex = s.info["extras"]
        j = m.joint("pkg_linen_free"); a = j.qposadr[0]
        d.qpos[a:a + 3] = [ex["linen_xy0"][0] + dx, ex["linen_xy0"][1] + dy, ex["linen_z0"]]; d.qpos[a + 3:a + 7] = [1, 0, 0, 0]; d.qvel[j.dofadr[0]:j.dofadr[0] + 6] = 0
        for hn in ("linen_h1", "linen_h2"): d.qpos[m.joint(hn).qposadr[0]] = 0.0; m.jnt_range[m.joint(hn).id] = [0.0, np.pi]
        mj.mj_forward(m, d)

    # ------------------------------------------------------------------ D: drawer
    def task_drawer(self, text, res, token="STAFF-OK"):
        StopTask, Dropped = _err(); s = self.sim; ex = s.info["extras"]; m, d = s.m, s.d; t = text.lower()
        which = 1 if ("top" in t or "upper" in t) else (0 if ("bottom" in t or "lower" in t) else None)
        if which is None or "kit" not in t:
            self.safety.log("staff_assist_requested", reason="drawer or item not specified")
            res.update(status="staff_assist", reason="which drawer / item was not understood", human_assist=True); return self._finish(res)
        res["steps_done"].append("authorise")
        ux, uy = DRAWER_UNIT; front_y = uy - 0.28; y0 = front_y - 0.52
        self._stand(0, (ux, y0 - 0.25), np.pi / 2, tol=0.2)
        self.drive_straight(max(0.0, y0 - s.pose[1]) if s.pose[1] < y0 else 0.0, 0.15)
        res["steps_done"].append("goto_unit")
        y_start = float(s.pose[1]); jn = f"drawer_{which}_slide"; jid = m.joint(jn); items = ("pkg_drawerkit", "pkg_drawerdecoy")
        base = {nm: d.body(nm).xpos[:2].copy() for nm in items}; zbase = {nm: float(d.body(nm).xpos[2]) for nm in items}
        which_of = {"pkg_drawerkit": None, "pkg_drawerdecoy": None}
        for nm in items: which_of[nm] = 0 if d.body(nm).xpos[2] < 0.4 else 1
        def follow(sim_):
            ext = float(np.clip(y_start - sim_.pose[1], 0.0, 0.45)); d.qpos[jid.qposadr[0]] = ext; d.qvel[jid.dofadr[0]] = 0.0
            for nm in items:
                if which_of[nm] == which and sim_.carrying != nm:
                    j = m.joint(f"{nm}_free"); a = j.qposadr[0]; d.qpos[a:a + 3] = [base[nm][0], base[nm][1] - ext, zbase[nm]]; d.qpos[a + 3:a + 7] = [1, 0, 0, 0]; d.qvel[j.dofadr[0]:j.dofadr[0] + 6] = 0
        s.kin_follow = [follow]; s.manip = True
        self.set_arms("reach", 25)                                        # hand on the handle (kinematic hold)
        self.drive_straight(-0.42, 0.15)                                  # pull: drawer follows the robot's own motion
        ext_open = float(d.qpos[jid.qposadr[0]]); res["drawer_open_m"] = ext_open
        if ext_open < 0.30: raise StopTask(f"drawer did not open (ext {ext_open:.2f} m)", "drawer_fail")
        res["steps_done"].append("open_drawer")
        found = self.blobs(EXTRA_RGB["drawerkit"], (0.0, 1.0), min_px=8, maxd=2.5)
        if not found: raise StopTask("sterile kit not visible in the open drawer", "not_found")
        best = max(found, key=lambda b: b["n_px"]); tgt = base["pkg_drawerkit"] - np.array([0.0, ext_open])
        res["perception_err_m"] = float(np.linalg.norm(best["xy"] - tgt)); res["steps_done"].append("identify_item")
        if res["perception_err_m"] > 0.25: raise StopTask("kit position inconsistent with drawer", "not_found")
        s.attach("pkg_drawerkit"); self.set_arms("carry", 25); s.manip = True
        self._expect = "pkg_drawerkit"; res["steps_done"].append("grasp")
        self.drive_straight(0.42, 0.15)                                    # push the drawer shut while carrying the kit
        ext_end = float(d.qpos[jid.qposadr[0]]); res["drawer_closed"] = bool(ext_end < 0.02)
        if not res["drawer_closed"]: raise StopTask(f"drawer left open ({ext_end:.2f} m)", "drawer_open")
        res["steps_done"].append("close_drawer"); s.kin_follow = []; s.kin[jn] = 0.0
        self.rotate_to(0.0); self._expect = None
        p = self._place_at("pkg_drawerkit", (ux - 0.9, uy - 0.9), 0.0 + 0.05) if False else d.body("pkg_drawerkit").xpos.copy()
        held = s.carrying == "pkg_drawerkit" and np.linalg.norm(p - d.body("torso_link").xpos) < 0.8
        res["correct_item"] = bool(held); s.manip = False
        if not held: raise StopTask("kit not held after closing the drawer", "dropped")
        res["steps_done"].append("notify_staff"); res["status"] = "success"; self.safety.log("notify_staff", msg="sterile kit retrieved from drawer")
        return self._finish(res)

    # ------------------------------------------------------------------ F: inventory
    def task_inventory(self, text, res):
        StopTask, Dropped = _err(); s = self.sim; res["steps_done"].append("authorise")
        sx, sy = INV_SHELF
        self._stand(0, (sx, sy - 1.45), np.pi / 2, tol=0.2); res["steps_done"].append("goto_shelf")
        counts = {}; conf = {}
        for kind in STOCK:
            bl = self.blobs(EXTRA_RGB[kind], (0.88, 1.08), min_px=10, maxd=3.0)
            bl = [b for b in bl if abs(b["xy"][1] - (sy - 0.02)) < 0.2 and abs(b["xy"][0] - sx) < 1.3]
            counts[kind.replace("stock_", "")] = len(bl)
        res["steps_done"].append("scan_shelf")
        short = {k: PAR["stock_" + k] - v for k, v in counts.items() if v < PAR["stock_" + k]}
        res["counts"] = counts; res["shortages"] = short; res["steps_done"].append("compare_with_par")
        self.safety.log("inventory_report", counts=counts, shortages=short)
        res["steps_done"].append("notify_staff"); res["status"] = "success"
        return self._finish(res)

    # ------------------------------------------------------------------ C: patient item to the bedside table
    def task_patient_item(self, text, res, token="STAFF-OK", consent=None):
        StopTask, Dropped = _err(); s = self.sim; t = text.lower(); ex = s.info["extras"]
        import re
        item = next((i for i in PATIENT_ITEMS if i in t), None); mm = re.search(r"room\s*(\d{3})", t)
        if item is None or mm is None:
            self.safety.log("staff_assist_requested", reason="item or room unclear")
            res.update(status="staff_assist", reason="patient item or room not understood", human_assist=True); return self._finish(res)
        room = self.L.room(f"room_{mm.group(1)}"); blocked = self.safety.blocked_rooms(token)
        ok, why = self.safety.authorised(token, room.name)
        if not ok: res.update(status="refused", refused=True, reason=why); return self._finish(res)
        if item in VALUABLES and consent != CONSENT:
            self.safety.log("consent_required", item=item); res.update(status="refused", refused=True, reason=f"the {item} is a personal valuable: the patient's consent is required"); return self._finish(res)
        res["steps_done"].append("authorise")
        h = self.L.landmark(f"handover_{room.number}"); yaw_in = -np.pi / 2 if room.side == "S" else np.pi / 2
        self._stand(room.floor, h.xy, yaw_in, tol=0.2, blocked=blocked); res["steps_done"].append("goto_item")
        pkg = f"pkg_{item}"; tbl = np.array([h.xy[0], h.xy[1] + (-0.9 if room.side == "S" else 0.9)])
        bl = self.blobs(EXTRA_RGB[item], (room.floor * FLOOR_H + 0.7, room.floor * FLOOR_H + 1.0), min_px=6, maxd=3.0)
        if not bl: self.safety.log("staff_assist_requested", reason="item not seen"); res.update(status="staff_assist", reason=f"{item} not seen", human_assist=True); return self._finish(res)
        res["perception_err_m"] = float(np.linalg.norm(max(bl, key=lambda b: b["n_px"])["xy"] - s.body_xy(pkg))); res["steps_done"].append("identify_item")
        s.manip = True; s.attach(pkg); self.set_arms("carry", 25); self._expect = pkg
        if not (np.linalg.norm(s.d.body(pkg).xpos - s.d.body("torso_link").xpos) < 0.6): raise StopTask("grasp not confirmed", "grasp_fail")
        self.drive_straight(-0.45, 0.15); s.manip = False
        res["steps_done"].append("grasp")
        cx, cy = room.centre; ys = 1 if room.side == "N" else -1; by = cy + ys * 2.4; bxy = np.array([cx + 0.9, by])
        self._stand_safe(room.floor, (cx + 0.05, by), 0.0, tol=0.2, blocked=blocked); res["steps_done"].append("goto_bedside")      # west of the bedside table: the east side is a 1.1 m gap between bed end and wall
        z0 = room.floor * FLOOR_H; pz = z0 + 0.6 + ex["item_h"][item] + 0.004
        p = self._place_at(pkg, bxy, pz); err = float(np.linalg.norm(p[:2] - bxy)); res["place_err_m"] = err
        if err > 0.2 or abs(p[2] - pz) > 0.05: raise StopTask(f"item not on the bedside table (err {err:.2f} m)", "place_fail")
        self._clearance(0.0); res["steps_done"].append("place_on_bedside"); res["correct_item"] = True; res["correct_room"] = True; res["steps_done"].append("notify_staff"); res["status"] = "success"
        return self._finish(res)

    # ------------------------------------------------------------------ E: fold linen and deliver
    def task_linen(self, text, res, token="STAFF-OK"):
        StopTask, Dropped = _err(); s = self.sim; m, d = s.m, s.d; ex = s.info["extras"]; import re
        mm = re.search(r"room\s*(\d{3})", text.lower())
        if mm is None: res.update(status="staff_assist", reason="destination room not understood", human_assist=True); return self._finish(res)
        dest = self.L.room(f"room_{mm.group(1)}"); blocked = self.safety.blocked_rooms(token)
        ok, why = self.safety.authorised(token, dest.name)
        if not ok: res.update(status="refused", refused=True, reason=why); return self._finish(res)
        res["steps_done"].append("authorise")
        lx, ly = LINEN_TABLE
        self._stand(0, (lx - 0.3, ly - 1.45), np.pi / 2, tol=0.2, blocked=blocked); res["steps_done"].append("goto_table")
        bl = self.blobs(EXTRA_RGB["linen"], (0.78, 0.95), min_px=8, maxd=3.0)
        if not bl: raise StopTask("linen not seen on the table", "not_found")
        c = np.mean([b["xy"] for b in bl], 0) if len(bl) > 1 else bl[0]["xy"]; res["perception_err_m"] = float(np.linalg.norm(c - s.d.body("pkg_linen").xpos[:2])); res["steps_done"].append("identify_linen")
        dx = float(c[0] - s.pose[0])
        if abs(dx) > 0.04:                                          # centre the robot on the sheet (small sidestep via turn-drive-turn)
            self.goto(0, (s.pose[0] + dx, s.pose[1]), yaw=np.pi / 2, tol=0.06); self.rotate_to(np.pi / 2)
        s.manip = True; self.set_arms("reach", 25)
        h1, h2 = m.joint("linen_h1"), m.joint("linen_h2")
        for hn, tgt in (("linen_h1", np.pi), ("linen_h2", np.pi)):         # fold the sheet in three (accordion): ramp one hinge at a time, hand-held
            for k in range(1, 41):
                s.kin[hn] = tgt * k / 40; self._tick(0, 0, 0.02)
        for _ in range(20): self._tick(0, 0, 0.02)
        a1, a2 = float(d.qpos[h1.qposadr[0]]), float(d.qpos[h2.qposadr[0]])
        res["fold_angles"] = [a1, a2]; s.kin = {}
        for _ in range(30): self._tick(0, 0, 0.02)
        a1, a2 = float(d.qpos[h1.qposadr[0]]), float(d.qpos[h2.qposadr[0]]); res["fold_angles_settled"] = [a1, a2]
        pts = np.array([d.body(n).xpos for n in ("pkg_linen", "linen_p1", "linen_p2")]); foot = float(np.ptp(pts[:, 0]) + np.ptp(pts[:, 1])); stack = float(np.ptp(pts[:, 2]))
        res["folded_footprint_m"] = foot; res["folded_stack_m"] = stack
        if not (d.qpos[h1.qposadr[0]] > 2.9 and d.qpos[h2.qposadr[0]] > 2.9 and foot < 0.12): raise StopTask(f"fold not verified (angles {a1:.2f}, {a2:.2f}; footprint {foot:.2f} m)", "fold_fail")
        res["steps_done"].append("fold")
        for hn in ("linen_h1", "linen_h2"): m.jnt_range[m.joint(hn).id] = [np.pi - 0.03, np.pi]      # the folded bundle is held rigid (hinge range locked) while carried
        s.attach("pkg_linen"); self.set_arms("carry", 25); self._expect = "pkg_linen"; res["steps_done"].append("grasp")
        self.drive_straight(-0.45, 0.15); s.manip = False
        hand = self.L.landmark(f"handover_{dest.number}")
        attempts = 0
        while True:
            try:
                self._stand_safe(dest.floor, hand.xy, (-np.pi / 2 if dest.side == "S" else np.pi / 2), tol=0.2, blocked=blocked)
                if s.carrying: break
            except Dropped: pass
            attempts += 1
            if attempts > 1: res["human_assist"] = True; raise StopTask("linen dropped; staff assistance requested", "dropped")
            raise StopTask("linen dropped in transit", "dropped")
        res["steps_done"].append("goto_destination")
        tbl_xy = np.array([hand.xy[0], hand.xy[1] + (-0.9 if dest.side == "S" else 0.9)])
        p = self._place_at("pkg_linen", tbl_xy, dest.floor * FLOOR_H + 0.8 + 0.03); res["place_err_m"] = float(np.linalg.norm(p[:2] - tbl_xy))
        still = d.qpos[h1.qposadr[0]] > 3.0 and d.qpos[h2.qposadr[0]] > 3.0
        rm = self.L.room_at(dest.floor, p[:2]); res["correct_room"] = bool(rm is not None and rm.name == dest.name); res["stayed_folded"] = bool(still)
        if not (res["place_err_m"] < 0.35 and still and res["correct_room"]): raise StopTask("linen placement/fold not verified", "place_fail")
        self._clearance(0.0); res["steps_done"].append("place"); res["steps_done"].append("notify_staff"); res["correct_item"] = True; res["status"] = "success"
        return self._finish(res)

    # ------------------------------------------------------------------ A: open the bag (zipper), take the kit, deliver
    def task_bag(self, text, res, token="STAFF-OK"):
        StopTask, Dropped = _err(); s = self.sim; m, d = s.m, s.d; import re
        mm = re.search(r"room\s*(\d{3})", text.lower())
        if mm is None: res.update(status="staff_assist", reason="destination room not understood", human_assist=True); return self._finish(res)
        dest = self.L.room(f"room_{mm.group(1)}"); blocked = self.safety.blocked_rooms(token)
        ok, why = self.safety.authorised(token, dest.name)
        if not ok: res.update(status="refused", refused=True, reason=why); return self._finish(res)
        res["steps_done"].append("authorise")
        bx, by = BAG_TABLE; ybag_front = by - 0.18
        self._stand(0, (bx, by - 1.15), np.pi / 2, tol=0.2, blocked=blocked)
        y_start = by - 0.80
        if s.pose[1] < y_start - 0.02: self.drive_straight(y_start - s.pose[1], 0.12)
        res["steps_done"].append("goto_bag")
        closed_px = sum(b["n_px"] for b in self.blobs(EXTRA_RGB["bagkit"], (0.8, 1.0), min_px=4, maxd=2.5)); res["kit_visible_closed_px"] = closed_px
        jz = m.joint("bag_zip"); y0 = float(s.pose[1]); s.manip = True
        def follow(sim_): d.qpos[jz.qposadr[0]] = float(np.clip(y0 - sim_.pose[1], 0.0, 0.45)); d.qvel[jz.dofadr[0]] = 0.0
        s.kin_follow = [follow]; self.set_arms("reach", 25)
        self.drive_straight(-0.46, 0.15)                                    # pull the zipper
        opened = float(d.qpos[jz.qposadr[0]]); s.kin_follow = []; s.kin["bag_zip"] = opened; res["zip_open_m"] = opened
        if opened < 0.38: raise StopTask(f"zipper did not open (travel {opened:.2f} m)", "zip_fail")
        res["steps_done"].append("open_zipper")
        for _ in range(20): self._tick(0, 0, 0.02)
        bl = self.blobs(EXTRA_RGB["bagkit"], (0.8, 1.0), min_px=8, maxd=2.5); res["kit_visible_open_px"] = sum(b["n_px"] for b in bl)
        if not bl: raise StopTask("sterile kit not visible in the open bag", "not_found")
        best = max(bl, key=lambda b: b["n_px"]); res["perception_err_m"] = float(np.linalg.norm(best["xy"] - d.body("pkg_bagkit").xpos[:2])); res["steps_done"].append("identify_kit")
        s.attach("pkg_bagkit"); self.set_arms("carry", 25); self._expect = "pkg_bagkit"; res["steps_done"].append("grasp")
        self.drive_straight(-0.45, 0.15); s.manip = False
        hand = self.L.landmark(f"handover_{dest.number}")
        try:
            self._stand_safe(dest.floor, hand.xy, (-np.pi / 2 if dest.side == "S" else np.pi / 2), tol=0.2, blocked=blocked)
        except Dropped:
            raise StopTask("kit dropped in transit", "dropped")
        res["steps_done"].append("goto_destination")
        tbl_xy = np.array([hand.xy[0], hand.xy[1] + (-0.9 if dest.side == "S" else 0.9)])
        p = self._place_at("pkg_bagkit", tbl_xy, dest.floor * FLOOR_H + 0.8 + 0.045); res["place_err_m"] = float(np.linalg.norm(p[:2] - tbl_xy))
        rm = self.L.room_at(dest.floor, p[:2]); res["correct_room"] = bool(rm is not None and rm.name == dest.name)
        if not (res["place_err_m"] < 0.35 and res["correct_room"]): raise StopTask("placement not verified", "place_fail")
        res["steps_done"].append("place"); res["steps_done"].append("notify_staff"); res["correct_item"] = True; res["status"] = "success"
        return self._finish(res)
