"""Learned bimanual pick-and-lift: G1 (pelvis fixed, legs held by PD) lifts a cardboard box off a table with both hands, using CONTACT FRICTION only
(no weld).  Actions: 14 arm joint-target deltas + 2 finger-closure scalars.  Goal: box to a carry pose at chest height and hold it.
Decoupled-skill design: at deployment the walking policy keeps the legs balanced while this policy drives the arms."""
from __future__ import annotations
import numpy as np, mujoco, torch
from robocare import G1_SCENE
from robocare.learn.walk_env import KP, KD, _group, DT, DECIM, CTRL_DT

ARM = [15, 16, 17, 18, 19, 20, 21, 29, 30, 31, 32, 33, 34, 35]        # actuator indices (shoulder p/r/y, elbow, wrist r/p/y) x2
FING_L = [22, 23, 24, 25, 26, 27, 28]; FING_R = [36, 37, 38, 39, 40, 41, 42]
BOX_HALF = np.array([0.14, 0.11, 0.09]); BOX_MASS = 0.6; TABLE_Z = 0.74
CARRY_GOAL = np.array([0.30, 0.0, 0.30])                                # in pelvis frame (x fwd, y left, z up)


def make_model(free=False, tz=TABLE_Z, hook=None):
    spec = mujoco.MjSpec.from_file(str(G1_SCENE)); spec.option.timestep = DT
    pel = spec.body("pelvis")
    if not free:
        for j in list(pel.joints): spec.delete(j)                           # fixed base
    wb = spec.worldbody
    t = wb.add_geom(); t.name = "table"; t.type = mujoco.mjtGeom.mjGEOM_BOX; t.size = [0.30, 0.6, tz / 2]; t.pos = [0.62, 0, tz / 2]; t.rgba = [0.6, 0.5, 0.4, 1]; t.friction = [1, 0.005, 0.0001]
    b = wb.add_body(); b.name = "box"; b.pos = [0.4, 0, tz + BOX_HALF[2] + 0.002]; b.add_freejoint()
    g = b.add_geom(); g.name = "boxgeom"; g.type = mujoco.mjtGeom.mjGEOM_BOX; g.size = BOX_HALF.tolist(); g.mass = BOX_MASS; g.friction = [1.2, 0.01, 0.001]; g.rgba = [0.75, 0.6, 0.35, 1]
    if hook is not None: hook(spec, tz)
    m = spec.compile()
    for i in range(m.nu):
        gname = _group(m.actuator(i).name); m.actuator_gainprm[i, 0] = KP[gname]; m.actuator_biasprm[i, 1] = -KP[gname]; m.actuator_biasprm[i, 2] = -KD[gname]
    if not free: m.actuator_gainprm[:12, 0] *= 3; m.actuator_biasprm[:12, 1] *= 3        # stiff legs: they only stand
    return m


class G1Lift:
    act_dim = 16

    def __init__(self, seed=0, randomize=True, free=False, walker=None, tz=TABLE_Z, hook=None, upright=0.0, **kw):
        self.upright = float(upright); self.free = free; self.tz = tz; self.walker = walker; self.m = make_model(free, tz, hook); self.d = mujoco.MjData(self.m); self.rng = np.random.default_rng(seed); self.rand = randomize; m = self.m
        self.jq = [m.jnt_qposadr[m.actuator_trnid[i, 0]] for i in range(m.nu)]; self.jv = [m.jnt_dofadr[m.actuator_trnid[i, 0]] for i in range(m.nu)]
        self.q0 = np.array([m.key("stand").qpos[a] if False else 0.0 for a in self.jq])
        mujoco.mj_resetDataKeyframe(m, self.d, 0) if m.nkey else None
        self.lo = np.array([m.jnt_range[m.actuator_trnid[i, 0]][0] for i in range(m.nu)]); self.hi = np.array([m.jnt_range[m.actuator_trnid[i, 0]][1] for i in range(m.nu)])
        stand = {"hip_pitch": -0.1, "knee": 0.3, "ankle_pitch": -0.2}
        for i in range(12): self.q0[i] = stand.get(_group(m.actuator(i).name), 0.0)
        self.arm0 = np.array([0.2, 0.2, 0.0, 1.28, 0.0, 0.0, 0.0, 0.2, -0.2, 0.0, 1.28, 0.0, 0.0, 0.0])          # keyframe-like rest pose
        self.q0[ARM] = self.arm0; self.box = m.body("box").id; self.bg = m.geom("boxgeom").id; self.pel = m.body("pelvis").id
        self.hand_bodies = {"L": [m.body(n).id for n in ("left_wrist_yaw_link", "left_hand_middle_1_link", "left_hand_index_1_link", "left_hand_thumb_2_link")],
                            "R": [m.body(n).id for n in ("right_wrist_yaw_link", "right_hand_middle_1_link", "right_hand_index_1_link", "right_hand_thumb_2_link")]}
        self.hand_geoms = {s: set(g for g in range(m.ngeom) if m.geom_bodyid[g] in self.hand_bodies[s] and m.geom_contype[g]) for s in "LR"}
        if self.free:
            from robocare.learn.walk_env import G1Walk
            from robocare.learn.ppo import AC
            self._w = G1Walk(0, randomize=False); self._w.d = self.d; self._ac = AC(G1Walk.obs_dim, G1Walk.act_dim); self._ac.load_state_dict(torch.load(self.walker)["model"]); self._ac.eval()
            self.wlast = np.zeros(12); self.cmd = np.zeros(3); self.wphase = 0.0
        self.closed = np.zeros(m.nu); self.opened = np.zeros(m.nu)
        for idx in (FING_L, FING_R):
            for i in idx:
                lo, hi = self.lo[i], self.hi[i]; self.opened[i] = 0.0 if lo <= 0 <= hi else lo; self.closed[i] = hi if abs(hi) > abs(lo) else lo
        self.reset()

    def _legs(self):
        if not self.free: return self.q0[:12]
        w = self._w; w.cmd = self.cmd; w.phase = self.wphase; self.wphase = (self.wphase + 0.02 / 0.8) % 1.0; w.last_a = self.wlast
        with torch.no_grad(): a = self._ac.pi(torch.as_tensor(w._obs())).numpy()
        self.wlast = np.clip(a, -3, 3); return self.q0[:12] + 0.25 * self.wlast

    def _rel(self, p):                                   # world -> pelvis frame (pelvis fixed at world pose)
        return self.d.xpos[self.pel] * 0 + (p - self.d.xpos[self.pel]) @ self.d.xmat[self.pel].reshape(3, 3)

    def box_upright(self, c=0.9): return (not self.upright) or float(self.d.xmat[self.box][8]) > c

    def _rel_g(self): return (self.d.xmat[self.pel].reshape(3, 3).T @ np.array([0, 0, -1.0]))[2]

    def _hand_pos(self, s): return np.mean([self.d.xpos[b] for b in self.hand_bodies[s]], axis=0)

    def _contacts(self):
        c = {"L": 0, "R": 0}; table = 0
        for k in range(self.d.ncon):
            a, b = self.d.contact[k].geom1, self.d.contact[k].geom2
            for s in "LR":
                if (a == self.bg and b in self.hand_geoms[s]) or (b == self.bg and a in self.hand_geoms[s]): c[s] += 1
        return c

    def _obs(self):
        d = self.d; q = np.array([d.qpos[self.jq[i]] for i in ARM]); dq = np.array([d.qvel[self.jv[i]] for i in ARM])
        R = d.xmat[self.pel].reshape(3, 3); bp = self._rel(d.xpos[self.box]); bq = (R.T @ d.xmat[self.box].reshape(3, 3)).flatten()[:6]
        bv = R.T @ d.cvel[self.box][3:6]; hl = self._rel(self._hand_pos("L")); hr = self._rel(self._hand_pos("R"))
        return np.concatenate([q - self.arm0, dq * 0.1, bp, bq, bv, hl, hr, self.goal - bp, self.last_a, [self.fing_l, self.fing_r]]).astype(np.float32)
    obs_dim = 14 + 14 + 3 + 6 + 3 + 3 + 3 + 3 + 16 + 2

    def reset(self):
        d, m, r = self.d, self.m, self.rng; mujoco.mj_resetData(m, d)
        if self.free: d.qpos[0:7] = [0, 0, 0.80, 1, 0, 0, 0]; self.wlast = np.zeros(12); self.cmd = np.zeros(3); self.wphase = 0.0
        for i, a in enumerate(self.jq): d.qpos[a] = self.q0[i]
        d.ctrl[:] = self.q0
        by = r.uniform(-0.06, 0.06) if self.rand else 0.0; bx = r.uniform(0.38, 0.46) if self.rand else 0.42; yaw = r.uniform(-0.25, 0.25) if self.rand else 0.0
        fb = m.jnt_qposadr[m.body_jntadr[self.box]]; d.qpos[fb:fb + 3] = [bx, by, self.tz + BOX_HALF[2] + 0.002]; d.qpos[fb + 3:fb + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        mujoco.mj_forward(m, d)
        self.goal = CARRY_GOAL + (r.uniform(-0.04, 0.04, 3) if self.rand else 0); self.t = 0; self.last_a = np.zeros(16); self.fing_l = self.fing_r = 0.0; self.hold = 0; self.arm_t = self.arm0.copy()
        if self.free:
            for _ in range(75):
                d.ctrl[:] = self.q0; d.ctrl[:12] = self._legs()
                for _ in range(DECIM): mujoco.mj_step(m, d)
        else:
            for _ in range(40): d.ctrl[:] = self.q0; mujoco.mj_step(m, d)
        return self._obs()

    def step(self, a):
        a = np.clip(a, -1, 1); m, d = self.m, self.d
        self.arm_t = np.clip(self.arm_t + 0.06 * a[:14], self.lo[ARM] + 0.02, self.hi[ARM] - 0.02)         # incremental joint targets
        self.fing_l = float(np.clip(self.fing_l + 0.15 * a[14], 0, 1)); self.fing_r = float(np.clip(self.fing_r + 0.15 * a[15], 0, 1))
        tgt = self.q0.copy(); tgt[:12] = self._legs(); tgt[ARM] = self.arm_t
        for idx, f in ((FING_L, self.fing_l), (FING_R, self.fing_r)): tgt[idx] = self.opened[idx] + f * (self.closed[idx] - self.opened[idx])
        for _ in range(DECIM): d.ctrl[:] = tgt; mujoco.mj_step(m, d)
        self.t += 1; c = self._contacts(); both = c["L"] > 0 and c["R"] > 0
        bp = self._rel(d.xpos[self.box]); R = d.xmat[self.box].reshape(3, 3); gd = np.linalg.norm(bp - self.goal)
        hl, hr = self._rel(self._hand_pos("L")), self._rel(self._hand_pos("R"))
        side = R[:, 1] @ self.d.xmat[self.pel].reshape(3, 3) if False else (self.d.xmat[self.pel].reshape(3, 3).T @ R)[:, 1]
        tl, tr = bp + 0.11 * side, bp - 0.11 * side
        if np.linalg.norm(hl - tl) + np.linalg.norm(hr - tr) > np.linalg.norm(hl - tr) + np.linalg.norm(hr - tl): tl, tr = tr, tl
        d_reach = np.linalg.norm(hl - tl) + np.linalg.norm(hr - tr)
        lifted = max(0.0, d.xpos[self.box][2] - (self.tz + BOX_HALF[2]))
        rew = (1.5 * max(0.0, 1.0 - d_reach / 1.0) + 1.0 * np.exp(-d_reach / 0.15) + (1.0 if both else 0.0) * 0.5 + (2.0 * np.exp(-gd / 0.2) if both else 0.0) + 4.0 * min(lifted, 0.25) * (1.0 if both else 0.2)
               - 0.02 * np.sum((a - self.last_a) ** 2) - 0.0005 * np.sum(d.qvel[[self.jv[i] for i in ARM]] ** 2))
        self.last_a = a.copy()
        cosT = float(R[2, 2]); up = float(np.clip((cosT - 0.5) / 0.5, 0.0, 1.0))                      # box z-axis vs world z (1 = upright)
        if self.upright: rew += self.upright * (2.0 * up * (1.0 if both else 0.3) - 3.0 * (1.0 if (cosT < 0.7 and lifted > 0.02) else 0.0))
        ok = both and gd < 0.08 and (cosT > 0.9 if self.upright else True); self.hold = self.hold + 1 if ok else 0; success = self.hold >= 50
        fail = d.xpos[self.box][2] < (0.3 if self.free else 0.5) or np.linalg.norm(bp[:2]) > 1.2 or (self.free and ((d.qpos[2] - getattr(self, "fz", 0.0)) < 0.45 or self._rel_g() > -0.5))
        if success: rew += 20.0
        if fail: rew -= 5.0
        done = success or fail or self.t >= 300
        info = dict(fell=fail, timeout=(self.t >= 300 and not success and not fail) or success, vx=float(success), cmd=np.zeros(3))
        return self._obs(), float(rew), done, info
