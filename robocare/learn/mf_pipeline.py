"""Multi-floor, multi-room delivery with the LEARNED skills: lift a box in a ground-floor room (learned lift), carry it (learned carry arms + carry-gait legs)
through the corridor, ride the elevator, walk to a first-floor patient room, place it on the table (learned place + retract).  No weld, no harness.
A* + pure-pursuit only produce the (vx, wz) walking command; the elevator car is a kinematic platform."""
from __future__ import annotations
import time, numpy as np
from robocare.learn.multifloor import *
from robocare.learn.multifloor import _hook
from robocare.learn.mission_env import rot
from robocare.learn.place_env import G1Place, released
from robocare.learn.navnv import wrap


def run_mf_delivery(env, maps, room1, room2, policy, carry_legs, rng, rec=None, s1=None, s2=None):
    t0 = time.time(); s1 = s1 or sample_station(maps[0], room1, rng); s2 = s2 or sample_station(maps[1], room2, rng); R = dict(room1=room1, room2=room2, s1=s1, s2=s2, stage="lift", ok=False, reason=None)
    if s1 is None or s2 is None: R["reason"] = "no_station"; return R
    if not hasattr(env, "_stand"): env._stand = env._ac
    env._ac = env._stand; env.reset_multi(s1, 0, box=True, table2=s2, table2_floor=1)
    def snap():
        if rec is not None: rec["qpos"].append(env.d.qpos.copy()); rec["car"].append(env.car_z)
    def fail(reason): R["fail_pose"] = [float(v) for v in env.pose()]; R["fail_t"] = int(env.t); R["fail_cmd"] = env.cmd.tolist(); R["fail_floorz"] = float(env.fz); R["reason"] = reason; R["steps"] = env.t; R["collisions"] = env.collisions; R["secs"] = time.time() - t0; env.arm_fn = None; return R
    def why(tag, w): return f"box_dropped_during_{tag}({w})" if env.dropped else (f"fell_during_{tag}({w})" if env.robot_down() else f"{tag}_{w}")
    # ---- LIFT (learned)
    env.goal = np.array([0.30, 0.0, 0.30]); hold_n = 0; done = False
    for _ in range(250):
        env._o = env.advance(np.clip(policy("lift", env._o, env), -1, 1)); snap(); hl, gd = env.held(); hold_n = hold_n + 1 if (hl and gd < 0.08) else 0
        if env.robot_down(): return fail("fell_during_lift")
        if env.d.xpos[env.box][2] < env.fz + 0.3: return fail("box_dropped_during_lift")
        if hold_n >= 30: done = True; break
    if not done: return fail("lift_timeout")
    R["stage"] = "carry"; env.carrying = True; env.arm_fn = lambda o: policy("carry", o, env); env._ac = carry_legs; ex, ey = L.elevator_xy
    def on(e): snap()
    # ---- CARRY: room -> corridor -> elevator lobby (floor 0)
    x, y, _ = env.pose(); p = maps[0].plan((x, y), (ex - 3.0, 0.0))
    if p is None: return fail("no_path_floor0")
    ok, w = walk_path(env, p, tol=0.4, on_step=on)
    if not ok: return fail(why("corridor0", w))
    # ---- ELEVATOR (carrying the box)
    ok, w = ride_elevator(env, maps, 1, on, R)
    if not ok: return fail(why("elevator", w))
    R["stage"] = "carry1"
    # ---- floor 1: to the staging point behind the station, then straight into it
    dir2 = rot(s2[2]) @ [1.0, 0.0]; stg = (s2[0] - 1.0 * dir2[0], s2[1] - 1.0 * dir2[1]); x, y, _ = env.pose(); p = maps[1].plan((x, y), stg)
    if p is None: return fail("no_path_floor1")
    ok, w = walk_path(env, p + [(float(s2[0]), float(s2[1]))], tol=0.08, on_step=on, vmax=0.4)
    if not ok: return fail(why("corridor1", w))
    dirv = dir2; side = np.array([-dirv[1], dirv[0]])
    for _ in range(400):
        x, y, yaw = env.pose(); e = wrap(s2[2] - yaw)
        if abs(e) < 0.12: break
        env.cmd = np.array([0.0, 0.0, float(np.clip(1.5 * e, -0.5, 0.5))]); env.tick(); snap()
        if env.robot_down() or env.dropped: return fail(why("align", "x"))
    env.cmd = np.zeros(3)
    for _ in range(60): env.tick(); snap()
    if env.robot_down() or env.dropped: return fail(why("destination", "x"))
    x, y, yaw = env.pose(); R.update(stop_err_m=float(np.linalg.norm(np.array([x, y]) - s2[:2])), stage="place")
    # ---- PLACE + RETRACT (learned)
    env.arm_fn = None; env.rest = 4.0 + TZ + BOX_HALF[2]; pp = env.d.xpos[env.pel]; Rm = env.d.xmat[env.pel].reshape(3, 3); env.tw = pp + Rm @ np.array([0.46, 0.0, 0.0]); env.tw[2] = env.rest
    env.noc = 0; env.hold_ok = True; env.t = 0; env.goal = env._rel(env.tw); env.prev_dev = float(np.mean(np.abs(env.arm_t - env.arm0))); o = env._obs(); nrel = 0; rel_ok = False; placed = False
    for _ in range(250):
        o, r, d_, info = G1Place.step(env, np.clip(policy("place", o, env), -1, 1)); env.count_collisions(); snap()
        nrel = nrel + 1 if released(env) else 0
        if nrel >= 10: rel_ok = True; break
        if d_ and not info["timeout"]: break
    R["released"] = bool(rel_ok); env.noc = 0
    if rel_ok:
        for _ in range(250):
            o, r, d_, info = G1Place.step(env, np.clip(policy("retract", o, env), -1, 1)); env.count_collisions(); snap()
            if info["vx"] > 0.5: placed = True; break
            if d_: break
    bz = env.d.xpos[env.box]; dxy = float(np.linalg.norm(bz[:2] - env.tw[:2])); R["place_err_m"] = dxy
    R["ok"] = bool(placed and dxy < 0.15 and abs(bz[2] - env.rest) < 0.02 and not env.robot_down())
    R["reason"] = None if R["ok"] else ("fell_during_place" if env.robot_down() else ("retract_failed" if rel_ok else "place_failed")); R["collisions"] = env.collisions; R["secs"] = time.time() - t0; return R
