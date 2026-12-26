"""Crowd movement solved with NVIDIA Newton (Warp) rigid-body physics (XPBD solver, CPU here: no CUDA on Apple Silicon).
Each walking person is a sphere body; goal-seeking steering forces move it along its corridor route, and the solver resolves contacts against the hospital wall/furniture
boxes (from the collision map), other people and the kinematic robot body replayed from the learned-policy trajectory. Output: per-video-frame positions/headings/gait phase.
usage: crowd_newton.py agents.json out.npz"""
import sys, json, math, numpy as np, warp as wp, newton
wp.config.quiet = True
J = json.load(open(sys.argv[1])); A = J["agents"]; R = np.array(J["robot"]); F = len(R); nA = len(A)
D = "/Users/utsav/nvidia_assets_private/derived/"; dj = json.load(open(D + "nv_collision.json")); o0 = dj["origin"]; res = dj["res"]
FPS, SUB = 15, 8; dt = 1.0 / (FPS * SUB); RAD = 0.28; Z0 = 0.5
b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
for i0, j0, i1, j1 in dj["boxes"]:
    x0, x1 = o0[0] + i0 * res, o0[0] + (i1 + 1) * res; y0, y1 = o0[1] + j0 * res, o0[1] + (j1 + 1) * res
    b.add_shape_box(-1, xform=wp.transform(p=wp.vec3((x0 + x1) / 2, (y0 + y1) / 2, Z0), q=wp.quat_identity()), hx=(x1 - x0) / 2, hy=(y1 - y0) / 2, hz=1.0)
def carrot(a, t):
    tm = a["L"] / a["v"]; pause = 1.6; cyc = 2 * (tm + pause); u = (t + a["off"] / a["v"]) % cyc
    if u < tm: s_ = u * a["v"]
    elif u < tm + pause: s_ = a["L"]
    elif u < 2 * tm + pause: s_ = a["L"] - (u - tm - pause) * a["v"]
    else: s_ = 0.0
    return np.array([a["x"] + a["d"][0] * s_, a["y"] + a["d"][1] * s_]), (u < tm or tm + pause <= u < 2 * tm + pause)
ids = []
for a in A:
    c0 = carrot(a, 0.0)[0]; bd = b.add_body(xform=wp.transform(p=wp.vec3(float(c0[0]), float(c0[1]), Z0), q=wp.quat_identity())); b.add_shape_sphere(bd, radius=RAD); ids.append(bd)
rb = b.add_body(xform=wp.transform(p=wp.vec3(float(R[0, 0]), float(R[0, 1]), Z0), q=wp.quat_identity()), is_kinematic=True); b.add_shape_sphere(rb, radius=0.42)
model = b.finalize(); solver = newton.solvers.SolverXPBD(model, iterations=4); s0 = model.state(); s1 = model.state(); ctl = model.control(); pipe = newton.CollisionPipeline(model); contacts = pipe.contacts()
mass = model.body_mass.numpy()[ids]; print("agents", nA, "walls", len(dj["boxes"]), "mass", float(mass.mean()))
POS = np.zeros((F, nA, 2), np.float32); YAW = np.zeros((F, nA), np.float32); MOV = np.zeros((F, nA), bool); PH = np.zeros((F, nA), np.float32); hits = 0
yaw = np.array([math.atan2(a["d"][1], a["d"][0]) for a in A]); dist = np.zeros(nA); prev = np.array([carrot(a, 0.0)[0] for a in A])
for f in range(F):
    t = f / FPS; rp = R[f]; rn = R[min(f + 1, F - 1)]
    for k in range(SUB):
        q = s0.body_q.numpy(); qd = s0.body_qd.numpy(); tt = t + k * dt; fr = k / SUB; rpos = rp * (1 - fr) + rn * fr
        q[rb, :3] = [rpos[0], rpos[1], Z0]; qd[rb, :3] = [(rn[0] - rp[0]) * FPS, (rn[1] - rp[1]) * FPS, 0.0]; qd[rb, 3:] = 0
        wr = np.zeros((model.body_count, 6), np.float32)
        for i, a in enumerate(A):
            tgt, moving = carrot(a, tt); pos = q[ids[i], :2]; vel = qd[ids[i], :3]; m = mass[i]
            vd = np.clip(1.6 * (tgt - pos), -1.5, 1.5) if moving else np.clip(2.0 * (tgt - pos), -0.6, 0.6)
            n = np.hypot(*vd); vd = vd * min(1.0, a["v"] * 1.15 / max(n, 1e-6)) if moving else vd
            dr = pos - rpos; dd = np.hypot(*dr)
            if dd < 1.5: vd = vd + dr / max(dd, 1e-3) * (1.5 - dd) * 1.2               # social avoidance of the robot
            wr[ids[i], 0:2] = m * (vd - vel[:2]) / 0.25; wr[ids[i], 2] = -m * (q[ids[i], 2] - Z0) * 400 - m * vel[2] * 30; wr[ids[i], 3:6] = -m * 0.4 * qd[ids[i], 3:6] * 4
        s0.body_q.assign(q); s0.body_qd.assign(qd); s0.body_f.assign(wr)
        pipe.collide(s0, contacts); solver.step(s0, s1, ctl, contacts, dt); s0, s1 = s1, s0
    q = s0.body_q.numpy()
    for i in range(nA):
        p_ = q[ids[i], :2]; v_ = (p_ - prev[i]) * FPS; sp = float(np.hypot(*v_))
        if sp > 0.25: yaw[i] = math.atan2(v_[1], v_[0]) if f == 0 else yaw[i] + ((math.atan2(v_[1], v_[0]) - yaw[i] + math.pi) % (2 * math.pi) - math.pi) * 0.35
        dist[i] += sp / FPS; POS[f, i] = p_; YAW[f, i] = yaw[i]; MOV[f, i] = sp > 0.25; PH[f, i] = 2 * math.pi * dist[i] / 1.3; prev[i] = p_
    for i in range(nA):
        if np.hypot(*(POS[f, i] - R[f])) < 0.7: hits += 1
print("frames", F, "agent-robot overlaps (<0.7 m):", hits, "max step", float(np.abs(np.diff(POS, axis=0)).max()))
np.savez(sys.argv[2], pos=POS, yaw=YAW, moving=MOV, phase=PH)
