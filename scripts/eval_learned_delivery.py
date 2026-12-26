"""Measured end-to-end learned delivery in the NVIDIA-hospital collision world.
usage: eval_learned_delivery.py N seed out.json lift.pt carry.pt place.pt [save_traj_dir]"""
import sys, json, time, os; sys.path.insert(0, ".")
import numpy as np, torch
from robocare.learn.mission_env import Mission, rot, TZ
from robocare.learn.place_env import G1Place
from robocare.learn.lift_env import G1Lift
from robocare.learn.navnv import NVMap, PurePursuit, wrap
from robocare.learn.ppo import AC
from scipy import ndimage

N = int(sys.argv[1]); seed = int(sys.argv[2]); out = sys.argv[3]; lift_p, carry_p, place_p = sys.argv[4:7]; trajdir = sys.argv[7] if len(sys.argv) > 7 else None
def load(p): a = AC(G1Lift.obs_dim, G1Lift.act_dim); a.load_state_dict(torch.load(p)["model"]); a.eval(); return a
pl, pc, pp = load(lift_p), load(carry_p), load(place_p)
def act(ac, o):
    with torch.no_grad(): return ac.pi(torch.as_tensor(o)).numpy()
M = NVMap(); rng = np.random.default_rng(seed); pairs = M.sample_stations(N, rng, 8.0, 20.0)
env = Mission(0, lift_ckpt=lift_p)
_, idx = ndimage.distance_transform_edt(M.inf, return_indices=True)
res = []
for ep, (s1, s2) in enumerate(pairs):
    t0 = time.time(); o = env.reset_mission(s1, s2); R = dict(ep=ep, s1=s1, s2=s2, stage="lift", ok=False, reason=None); traj = []
    def rec(): traj.append(np.concatenate([env.d.qpos.copy(), env.d.ctrl[:0]]))
    def fail(reason): R["reason"] = reason; R["steps"] = env.t; R["collisions"] = env.collisions; R["secs"] = time.time() - t0
    # ---------------- LIFT
    env.goal = np.array([0.30, 0.0, 0.30]); hold = 0; done = False
    for _ in range(250):
        o = env.advance(act(pl, o)); rec(); hl, gd = env.held(); hold = hold + 1 if (hl and gd < 0.08) else 0
        if env.robot_down(): fail("fell_during_lift"); break
        if env.box_lost(): fail("box_lost_during_lift"); break
        if hold >= 30: done = True; break
    if R["reason"] is None and not done: fail("lift_timeout")
    if R["reason"]: res.append(R); print(ep, R["reason"], flush=True); continue
    R["lift_steps"] = env.t; R["stage"] = "carry"
    # ---------------- CARRY along the A* path
    x, y, yaw = env.pose(); gx, gy = M.to_xy(*[int(v[M.to_cell(s2[0], s2[1])]) for v in idx]) if M.inf[M.to_cell(s2[0], s2[1])] else (s2[0], s2[1])
    path = M.plan((x, y), (gx, gy))
    if path is None: fail("no_path"); res.append(R); print(ep, "no_path"); continue
    pp_ = PurePursuit(path); R["path_len"] = float(sum(np.hypot(*(np.array(path[k + 1]) - path[k])) for k in range(len(path) - 1))); arrived = False; c0 = env.t
    for _ in range(3200):
        x, y, yaw = env.pose(); cmd, dist = pp_.cmd(x, y, yaw)
        if pp_.k >= len(path) - 2 and dist < 0.3: arrived = True; break
        env.cmd = cmd; o = env.advance(act(pc, o)); rec()
        if env.robot_down(): fail("fell_during_carry"); break
        if env.box_lost(): fail("box_dropped_during_carry"); break
    if R["reason"] is None and not arrived: fail("carry_timeout")
    if R["reason"]: res.append(R); print(ep, R["reason"], flush=True); continue
    # align to the table heading, then approach to the standoff, then settle
    dirv = rot(s2[2]) @ [1.0, 0.0]
    for _ in range(400):
        x, y, yaw = env.pose(); e = wrap(s2[2] - yaw)
        if abs(e) < 0.12: break
        env.cmd = np.array([0.0, 0.0, float(np.clip(1.5 * e, -0.5, 0.5))]); o = env.advance(act(pc, o)); rec()
        if env.robot_down(): fail("fell_during_align"); break
        if env.box_lost(): fail("box_dropped_during_align"); break
    if R["reason"]: res.append(R); print(ep, R["reason"], flush=True); continue
    for _ in range(600):
        x, y, yaw = env.pose(); rel = np.array([x, y]) - s2[:2]; along = -(rel @ dirv); lat = -(rel @ np.array([-dirv[1], dirv[0]])) * 0 + (rel @ np.array([-dirv[1], dirv[0]]))
        if along < 0.05: break
        env.cmd = np.array([float(np.clip(0.8 * along, 0.0, 0.3)), 0.0, float(np.clip(1.5 * wrap(s2[2] - yaw) - 0.8 * lat, -0.4, 0.4))]); o = env.advance(act(pc, o)); rec()
        if env.robot_down(): fail("fell_during_approach"); break
        if env.box_lost(): fail("box_dropped_during_approach"); break
    if R["reason"]: res.append(R); print(ep, R["reason"], flush=True); continue
    env.cmd = np.zeros(3)
    for _ in range(60): o = env.advance(act(pc, o)); rec()
    if env.robot_down(): fail("fell_at_destination"); res.append(R); print(ep, R["reason"]); continue
    if env.box_lost(): fail("box_dropped_at_destination"); res.append(R); print(ep, R["reason"]); continue
    x, y, yaw = env.pose(); R["stop_err_m"] = float(np.linalg.norm(np.array([x, y]) - s2[:2])); R["stop_yaw_err"] = float(abs(wrap(s2[2] - yaw))); R["carry_steps"] = env.t - c0; R["stage"] = "place"
    # ---------------- PLACE
    p = env.d.xpos[env.pel]; Rm = env.d.xmat[env.pel].reshape(3, 3); env.tw = p + Rm @ np.array([0.46, 0.0, 0.0]); env.tw[2] = env.rest; env.noc = 0; env.hold_ok = True; env.t = 0; env.goal = env._rel(env.tw); o = env._obs(); placed = False
    for _ in range(250):
        o, r, d, info = G1Place.step(env, act(pp, o)); rec(); env.count_collisions()
        if info["vx"] > 0.5: placed = True; break
        if d: break
    bz = env.d.xpos[env.box]; dxy = float(np.linalg.norm(bz[:2] - env.tw[:2])); R["place_err_m"] = dxy; R["box_z_above_rest"] = float(bz[2] - env.rest)
    R["ok"] = bool(placed and dxy < 0.15 and abs(bz[2] - env.rest) < 0.02 and not env.robot_down())
    R["reason"] = None if R["ok"] else ("fell_during_place" if env.robot_down() else "place_failed"); R["collisions"] = env.collisions; R["secs"] = time.time() - t0
    res.append(R); print(ep, "OK" if R["ok"] else R["reason"], f"path {R.get('path_len', 0):.1f} m  place err {dxy:.3f}  {R['secs']:.0f}s", flush=True)
    if trajdir: os.makedirs(trajdir, exist_ok=True); np.savez_compressed(f"{trajdir}/ep{ep}.npz", qpos=np.array(traj), s1=np.array(s1), s2=np.array(s2))
json.dump(res, open(out, "w"), indent=1)
n = len(res); ok = sum(r["ok"] for r in res); print(f"\nlearned delivery: {ok}/{n} fully succeeded")
from collections import Counter; print(Counter(r["reason"] for r in res if not r["ok"]))
