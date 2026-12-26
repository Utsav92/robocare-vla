"""One delivery mission = LIFT -> CARRY (A* + pure-pursuit commands for the learned walker) -> ALIGN -> APPROACH -> PLACE.
`policy(phase, obs, env)` returns the 16-d arm/finger action; swap in RL experts, a BC policy or the VLA.  `on_step(phase, obs, act, env)` records data."""
from __future__ import annotations
import time
import numpy as np
from scipy import ndimage
from robocare.learn.mission_env import rot
from robocare.learn.place_env import G1Place, released
from robocare.learn.navnv import PurePursuit, wrap


def run_mission(env, M, s1, s2, policy, on_step=None, traj=None, max_carry=3600, carry_legs=None):
    if not hasattr(env, "_stand"): env._stand = env._ac
    env._ac = env._stand; stand_ac = env._stand; t0 = time.time(); o = env.reset_mission(s1, s2); R = dict(s1=s1, s2=s2, stage="lift", ok=False, reason=None)
    def step(phase, a):
        nonlocal o
        if on_step: on_step(phase, o, a, env)
        o = env.advance(a)
        if traj is not None: traj.append(env.d.qpos.copy())
    def fail(reason): R["reason"] = reason; R["steps"] = env.t; R["collisions"] = env.collisions; R["secs"] = time.time() - t0; return R
    def check(tag):
        if env.robot_down(): return fail(f"fell_during_{tag}")
        if env.box_lost(): return fail(f"box_dropped_during_{tag}")
        return None
    # ---- LIFT
    env.goal = np.array([0.30, 0.0, 0.30]); hold = 0; done = False
    for _ in range(250):
        step("lift", policy("lift", o, env)); hl, gd = env.held(); hold = hold + 1 if (hl and gd < 0.08) else 0
        if check("lift"): return R
        if hold >= 30: done = True; break
    if not done: return fail("lift_timeout")
    R["stage"] = "carry"; c0 = env.t
    if carry_legs is not None: env._ac = carry_legs                       # carrying gait (learned legs trained with the box in the hands)
    # ---- CARRY along the A* path
    x, y, yaw = env.pose(); dir2 = rot(s2[2]) @ [1.0, 0.0]; tx, ty = s2[0] - 1.0 * dir2[0], s2[1] - 1.0 * dir2[1]; ci, cj = M.to_cell(tx, ty)       # staging point BEHIND the station
    if M.inf[ci, cj]:
        _, idx = ndimage.distance_transform_edt(M.inf, return_indices=True); gx, gy = M.to_xy(int(idx[0][ci, cj]), int(idx[1][ci, cj]))
    else: gx, gy = tx, ty
    path = M.plan((x, y), (gx, gy))
    if path is None: return fail("no_path")
    path = path + [(float(s2[0]), float(s2[1]))]                                                   # final straight segment INTO the station
    pp = PurePursuit(path); R["path_len"] = float(sum(np.hypot(*(np.array(path[k + 1]) - path[k])) for k in range(len(path) - 1))); arrived = False
    for _ in range(max_carry):
        x, y, yaw = env.pose(); cmd, dist = pp.cmd(x, y, yaw)
        rem = (np.array(s2[:2]) - np.array([x, y])) @ dir2; latd = abs((np.array(s2[:2]) - np.array([x, y])) @ np.array([-dir2[1], dir2[0]]))
        if pp.k >= len(path) - 2 and (rem < 0.06 or dist < 0.06): arrived = True; break
        env.cmd = cmd; step("carry", policy("carry", o, env))
        if check("carry"): return R
    if not arrived: return fail("carry_timeout")
    dirv = rot(s2[2]) @ [1.0, 0.0]; side = np.array([-dirv[1], dirv[0]])
    for _ in range(400):
        x, y, yaw = env.pose(); e = wrap(s2[2] - yaw)
        if abs(e) < 0.12: break
        env.cmd = np.array([0.0, 0.0, float(np.clip(1.5 * e, -0.5, 0.5))]); step("carry", policy("carry", o, env))
        if check("align"): return R
    for _ in range(600):
        x, y, yaw = env.pose(); rel = np.array([x, y]) - s2[:2]; along = -(rel @ dirv); lat = rel @ side
        if along < 0.05: break
        env.cmd = np.array([float(np.clip(0.8 * along, 0.0, 0.3)), 0.0, float(np.clip(1.5 * wrap(s2[2] - yaw) - 0.8 * lat, -0.4, 0.4))]); step("carry", policy("carry", o, env))
        if check("approach"): return R
    env.cmd = np.zeros(3)
    for _ in range(60): step("carry", policy("carry", o, env))
    if check("destination"): return R
    x, y, yaw = env.pose(); R.update(stop_err_m=float(np.linalg.norm(np.array([x, y]) - s2[:2])), stop_yaw_err=float(abs(wrap(s2[2] - yaw))), carry_steps=env.t - c0, stage="place")
    # (carry-gait legs stay loaded through place/retract: no abrupt leg-policy switch)
    # ---- PLACE
    p = env.d.xpos[env.pel]; Rm = env.d.xmat[env.pel].reshape(3, 3); env.tw = p + Rm @ np.array([0.46, 0.0, 0.0]); env.tw[2] = env.rest
    env.noc = 0; env.hold_ok = True; env.t = 0; env.goal = env._rel(env.tw); env.prev_dev = float(np.mean(np.abs(env.arm_t - env.arm0))); o = env._obs(); placed = False; nrel = 0; rel_ok = False
    for _ in range(250):                                                   # learned PLACE: lower, release
        a = np.clip(policy("place", o, env), -1, 1)
        if on_step: on_step("place", o, a, env)
        o, r, d, info = G1Place.step(env, a); env.count_collisions()
        if traj is not None: traj.append(env.d.qpos.copy())
        nrel = nrel + 1 if released(env) else 0
        if nrel >= 10: rel_ok = True; break
        if d and not info["timeout"]: break
    R["released"] = bool(rel_ok); env.noc = 0
    if rel_ok:
        for _ in range(250):                                               # learned RETRACT: hands withdraw without disturbing the box
            a = np.clip(policy("retract", o, env), -1, 1)
            if on_step: on_step("retract", o, a, env)
            o, r, d, info = G1Place.step(env, a); env.count_collisions()
            if traj is not None: traj.append(env.d.qpos.copy())
            if info["vx"] > 0.5: placed = True; break
            if d: break
    bz = env.d.xpos[env.box]; dxy = float(np.linalg.norm(bz[:2] - env.tw[:2])); R["place_err_m"] = dxy; R["box_z_above_rest"] = float(bz[2] - env.rest)
    R["ok"] = bool(placed and dxy < 0.15 and abs(bz[2] - env.rest) < 0.02 and not env.robot_down())
    R["reason"] = None if R["ok"] else ("fell_during_place" if env.robot_down() else ("retract_failed" if rel_ok else "place_failed")); R["collisions"] = env.collisions; R["secs"] = time.time() - t0
    return R
