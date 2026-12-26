"""Learned bimanual PLACE skill: starts from a REAL end state of the learned lift policy (box held in both hands by friction), then the policy
must lower the box onto a target spot on the table, open its hands and withdraw them.  Same obs/action space as G1Lift so it can warm-start from it.
Legs: frozen learned walker (free base).  No weld anywhere."""
from __future__ import annotations
import numpy as np, mujoco, torch
from robocare.learn.lift_env import G1Lift, ARM, FING_L, FING_R, BOX_HALF
from robocare.learn.walk_env import DECIM


class G1Place(G1Lift):
    def __init__(self, seed=0, randomize=True, lift_ckpt="checkpoints/liftfree/ckpt.pt", post_carry=None, snaps=None, **kw):
        super().__init__(seed, randomize, **kw)
        from robocare.learn.ppo import AC
        self._ac0 = self._ac; self._pc = None; self._snaps = dict(np.load(snaps)) if snaps else None
        if post_carry:                                                      # (carry-arm ckpt, carry-gait legs ckpt): place/retract start from POST-CARRY states
            a = AC(G1Lift.obs_dim, G1Lift.act_dim); a.load_state_dict(torch.load(post_carry[0])["model"]); a.eval(); l = AC(64, 12); l.load_state_dict(torch.load(post_carry[1])["model"]); l.eval(); self._pc = (a, l)
        self._lift = AC(G1Lift.obs_dim, G1Lift.act_dim); self._lift.load_state_dict(torch.load(lift_ckpt)["model"]); self._lift.eval()
        self.rest = self.tz + BOX_HALF[2] + 0.002; self.table = self.m.geom("table").id; self.free_steps = 0
        self.tw = np.zeros(3); self.noc = 0; self.hold_ok = False

    def reset(self):
        if not hasattr(self, "_lift"): return super().reset()                 # called from G1Lift.__init__ before the lift policy is loaded
        if self._snaps is not None:                                             # fast reset: load a stored POST-CARRY state
            S = self._snaps; k = int(self.rng.integers(len(S["qpos"]))); d = self.d; mujoco.mj_resetData(self.m, d)
            d.qpos[:] = S["qpos"][k]; d.qvel[:] = S["qvel"][k]; self.arm_t = S["arm_t"][k].copy(); self.fing_l, self.fing_r = float(S["fing"][k][0]), float(S["fing"][k][1])
            self.last_a = S["last_a"][k].copy(); self.wlast = S["wlast"][k].copy(); self.wphase = float(S["wphase"][k]); self.cmd = np.zeros(3); self._ac = self._pc[1]; self.hold_ok = True; d.ctrl[:] = self.q0
            mujoco.mj_forward(self.m, d); o = G1Lift._obs(self); self._set_target(); return self._obs()
        for attempt in range(4):
            self._ac = self._ac0; o = super().reset(); self.hold_ok = False
            for _ in range(160):                                           # let the learned lift policy pick the box up
                with torch.no_grad(): a = self._lift.pi(torch.as_tensor(o)).numpy()
                o, r, d, info = G1Lift.step(self, a)
                if self.hold >= 15: self.hold_ok = True; break
                if d: break
            if self.hold_ok and self._pc is not None:
                self._ac = self._pc[1]; r_ = self.rng; ok = True
                for k in range(int(r_.integers(100, 500))):
                    if k % 120 == 0: self.cmd = np.array([r_.uniform(0.15, 0.55), 0.0, r_.uniform(-0.5, 0.5)])
                    with torch.no_grad(): a = np.clip(self._pc[0].pi(torch.as_tensor(G1Lift._obs(self))).numpy(), -1, 1)
                    self._apply(a); self.last_a = a
                    if self.d.xpos[self.box][2] < self.rest - 0.1 or (self.d.qpos[2] - getattr(self, "fz", 0.0)) < 0.45 or self._rel_g() > -0.5: ok = False; break
                self.cmd = np.zeros(3)
                if ok:
                    for _ in range(60):
                        with torch.no_grad(): a = np.clip(self._pc[0].pi(torch.as_tensor(G1Lift._obs(self))).numpy(), -1, 1)
                        self._apply(a); self.last_a = a
                    ok = self.d.xpos[self.box][2] > self.rest - 0.1 and (self.d.qpos[2] - getattr(self, "fz", 0.0)) > 0.45
                self.hold_ok = ok; o = G1Lift._obs(self)
            if self.hold_ok: break
        return self._set_target()

    def _set_target(self):
        r = self.rng
        # target: a spot on the table in front of the robot, expressed in the pelvis frame then fixed in the world
        tgt_rel = np.array([r.uniform(0.44, 0.54), r.uniform(-0.08, 0.08), 0.0]) if self.rand else np.array([0.46, 0.0, 0.0])
        p = self.d.xpos[self.pel]; R = self.d.xmat[self.pel].reshape(3, 3)
        self.tw = p + R @ np.array([tgt_rel[0], tgt_rel[1], 0.0]); self.tw[2] = self.rest
        self.t = 0; self.noc = 0; self.hold = 0; self.goal = self._rel(self.tw); self.prev_dev = float(np.mean(np.abs(self.arm_t - self.arm0)))
        return self._obs()

    def _apply(self, a):
        m, d = self.m, self.d
        self.arm_t = np.clip(self.arm_t + 0.06 * a[:14], self.lo[ARM] + 0.02, self.hi[ARM] - 0.02)
        self.fing_l = float(np.clip(self.fing_l + 0.15 * a[14], 0, 1)); self.fing_r = float(np.clip(self.fing_r + 0.15 * a[15], 0, 1))
        tgt = self.q0.copy(); tgt[:12] = self._legs(); tgt[ARM] = self.arm_t
        for idx, f in ((FING_L, self.fing_l), (FING_R, self.fing_r)): tgt[idx] = self.opened[idx] + f * (self.closed[idx] - self.opened[idx])
        pre = getattr(self, '_pre', None)
        for _ in range(DECIM):
            d.ctrl[:] = tgt
            if pre is not None: pre()
            mujoco.mj_step(m, d)

    def step(self, a):
        a = np.clip(a, -1, 1); d = self.d; self._apply(a); self.t += 1
        c = self._contacts(); touching = (c["L"] + c["R"]) > 0
        bpw = d.xpos[self.box]; dxy = np.linalg.norm(bpw[:2] - self.tw[:2]); hz = max(0.0, bpw[2] - self.rest)
        vel = np.linalg.norm(d.cvel[self.box][3:6]); supported = hz < 0.012 and vel < 0.15
        near = dxy < 0.10
        self.noc = self.noc + 1 if (supported and near and not touching) else 0
        opened = (1.0 - self.fing_l) * (1.0 - self.fing_r)                  # BOTH hands must open
        hl, hr = self._hand_pos("L"), self._hand_pos("R"); away = float(np.clip((min(np.linalg.norm(hl - bpw), np.linalg.norm(hr - bpw)) - 0.10) / 0.25, 0, 1))
        dev = float(np.mean(np.abs(self.arm_t - self.arm0))); retreat = max(0.0, 1.0 - dev / 1.3); prog = float(np.clip(getattr(self, 'prev_dev', dev) - dev, -0.05, 0.05)); self.prev_dev = dev        # arms return to the rest pose = hands clear of the box
        rew = (1.0 * np.exp(-dxy / 0.15) + 1.5 * np.exp(-dxy / 0.12) * np.exp(-hz / 0.08)
               + (2.0 * opened + 3.0 * (not touching) + 3.0 * away + 6.0 * retreat * opened + 40.0 * prog * (1.0 if opened > 0.5 else 0.0)) * (1.0 if (supported and dxy < 0.12) else 0.0)
               - 0.02 * np.sum((a - self.last_a) ** 2) - 0.0005 * np.sum(d.qvel[[self.jv[i] for i in ARM]] ** 2))
        self.last_a = a.copy(); success = self.noc >= 25
        lost = bpw[2] < self.rest - 0.04 or np.linalg.norm(self._rel(bpw)[:2]) > 1.2
        fell = (d.qpos[2] - getattr(self, "fz", 0.0)) < 0.45 or self._rel_g() > -0.5
        fail = lost or fell or not self.hold_ok
        if success: rew += 20.0
        if fail: rew -= 5.0
        self.hold = self.noc; self.goal = self._rel(self.tw)
        done = success or fail or self.t >= 250
        info = dict(fell=fail, timeout=(self.t >= 250 and not success and not fail) or success, vx=float(success), cmd=np.zeros(3))
        return self._obs(), float(rew), done, info


class G1Carry(G1Place):
    """Hold the box at the carry pose with both hands (friction only) WHILE the frozen walker walks with random velocity commands."""
    T = 800

    def reset(self):
        o = super().reset()
        if not hasattr(self, "hold_ok"): return o
        self.goal = np.array([0.30, 0.0, 0.30]); self.hold_ok_c = self.hold_ok; self._newcmd(); return self._obs()

    def _newcmd(self):
        r = self.rng; self.cmd = np.zeros(3) if r.random() < 0.1 else np.array([r.uniform(0.15, 0.55), 0.0, r.uniform(-0.5, 0.5)])

    def step(self, a):
        a = np.clip(a, -1, 1); d = self.d; self._apply(a); self.t += 1
        if self.t % 120 == 0: self._newcmd()
        c = self._contacts(); both = c["L"] > 0 and c["R"] > 0; bp = self._rel(d.xpos[self.box]); gd = np.linalg.norm(bp - self.goal)
        rew = (0.5 * (1.0 if both else 0.0) + 2.0 * np.exp(-gd / 0.15) * (1.0 if both else 0.2) + 0.3
               - 0.02 * np.sum((a - self.last_a) ** 2) - 0.0005 * np.sum(d.qvel[[self.jv[i] for i in ARM]] ** 2))
        cosT = float(d.xmat[self.box][8])
        if self.upright: rew += self.upright * 1.5 * float(np.clip((cosT - 0.5) / 0.5, 0.0, 1.0)) * (1.0 if both else 0.3)
        self.last_a = a.copy()
        lost = d.xpos[self.box][2] < self.rest - 0.1 or np.linalg.norm(bp[:2]) > 1.2 or (self.upright and cosT < 0.5)
        fell = (d.qpos[2] - getattr(self, "fz", 0.0)) < 0.45 or self._rel_g() > -0.5
        fail = lost or fell or not self.hold_ok
        if fail: rew -= 5.0
        done = fail or self.t >= self.T; ok = (self.t >= self.T) and not fail
        info = dict(fell=fail, timeout=ok, vx=float(ok), cmd=self.cmd.copy())
        return self._obs(), float(rew), done, info


class G1CarryLegs(G1Carry):
    """Trains the LEGS (12-d walker action) while the FROZEN learned carry-arm policy keeps the box held (closed loop).  Reward = walker-style velocity tracking + box kept."""
    act_dim = 12; obs_dim = 64; T = 600
    _pend = None; wphase = 0.0

    def __init__(self, seed=0, randomize=True, carry_ckpt="checkpoints/carry3/ckpt.pt", **kw):
        super().__init__(seed, randomize, **kw)
        from robocare.learn.ppo import AC
        self._arm = AC(G1Lift.obs_dim, G1Lift.act_dim); self._arm.load_state_dict(torch.load(carry_ckpt)["model"]); self._arm.eval()
        m = self.m; self._pend = None; ank = [m.body("left_ankle_roll_link").id, m.body("right_ankle_roll_link").id]
        self.fg = [set(g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_contype[g]) for b in ank]; self.flr = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor"); self.ank = ank
        self.limlo, self.limhi = self.lo[:12], self.hi[:12]; self.prev_a = np.zeros(12); self.wphase = 0.0

    def _legs(self):
        if self._pend is None: return super()._legs()
        return self.q0[:12] + 0.25 * np.clip(self._pend, -3, 3)

    def reset(self):
        o = super().reset()
        if not hasattr(self, "_arm"): return o
        self.prev_a = np.zeros(12); self.wlast = np.zeros(12); return self._wobs()

    def _wobs(self):
        w = self._w; w.cmd = self.cmd; w.phase = self.wphase; w.last_a = self.wlast; return w._obs()

    def step(self, a):
        a = np.clip(a, -3, 3); d = self.d
        with torch.no_grad(): arm_a = np.clip(self._arm.pi(torch.as_tensor(G1Lift._obs(self))).numpy(), -1, 1)
        self._pend = a; self.wphase_now = self.wphase
        self._apply(arm_a); self._pend = None; self.last_a = arm_a; self.wlast = a.copy(); self.wphase = (self.wphase + 0.02 / 0.8) % 1.0; self.t += 1
        if self.t % 120 == 0: self._newcmd()
        R = d.xmat[self.pel].reshape(3, 3); vb = R.T @ d.qvel[0:3]; wb = d.qvel[3:6]; g = R.T @ np.array([0, 0, -1.0]); h = d.qpos[2] - getattr(self, "fz", 0.0)
        con = [any((c.geom1 in self.fg[i] and c.geom2 == self.flr) or (c.geom2 in self.fg[i] and c.geom1 == self.flr) for c in (d.contact[k] for k in range(d.ncon))) for i in range(2)]
        moving = np.linalg.norm(self.cmd) > 0.1; stance = (self.wphase < 0.55, (self.wphase + 0.5) % 1.0 < 0.55)
        r_gait = (sum(1.0 if con[i] == stance[i] else -1.0 for i in range(2)) / 2) if moving else (1.0 if all(con) else -1.0)
        q = np.array([d.qpos[x] for x in self.jq[:12]]); pos_lim = np.sum(np.clip(self.limlo + 0.05 - q, 0, None) + np.clip(q - (self.limhi - 0.05), 0, None))
        c = self._contacts(); both = c["L"] > 0 and c["R"] > 0
        rew = (1.5 * np.exp(-np.sum((vb[:2] - self.cmd[:2]) ** 2) / 0.25) + 0.8 * np.exp(-((wb[2] - self.cmd[2]) ** 2) / 0.25) + 0.5 * r_gait + 0.15 + 0.3 * both
               - 2.0 * vb[2] ** 2 - 0.05 * np.sum(wb[:2] ** 2) - 2.0 * np.sum(g[:2] ** 2) - 10.0 * (h - 0.74) ** 2 - 0.05 * np.sum((a - self.prev_a) ** 2) - 5.0 * pos_lim)
        self.prev_a = a.copy()
        fell = h < 0.45 or g[2] > -0.5; lost = d.xpos[self.box][2] < 0.3 or np.linalg.norm(self._rel(d.xpos[self.box])[:2]) > 1.0 or (self.upright and float(d.xmat[self.box][8]) < 0.5)
        if fell or lost or not self.hold_ok: rew -= 5.0
        done = fell or lost or not self.hold_ok or self.t >= self.T
        fail = fell or lost or not self.hold_ok
        info = dict(fell=fail, timeout=(self.t >= self.T and not fail), vx=float(vb[0]), cmd=self.cmd.copy())
        return self._wobs(), float(rew), done, info


def released(env, hold=10):
    """box resting on the table within 12 cm of the target, both hands open, for `hold` consecutive steps (checked by caller)."""
    bpw = env.d.xpos[env.box]; dxy = np.linalg.norm(bpw[:2] - env.tw[:2]); vel = np.linalg.norm(env.d.cvel[env.box][3:6])
    return (bpw[2] - env.rest) < 0.012 and vel < 0.15 and dxy < 0.12 and env.fing_l < 0.15 and env.fing_r < 0.15


class G1Retract(G1Place):
    """Starts from the END of the learned place policy (box released on the table, hands open, hands still beside the box) and must learn to withdraw
    the hands without disturbing the box.  Same reward/success as G1Place (no contact for 25 steps with the box resting at the target)."""
    def __init__(self, seed=0, randomize=True, place_ckpt="checkpoints/place5/ckpt.pt", **kw):
        super().__init__(seed, randomize, **kw)
        from robocare.learn.ppo import AC
        self._place = AC(G1Lift.obs_dim, G1Lift.act_dim); self._place.load_state_dict(torch.load(place_ckpt)["model"]); self._place.eval()

    def reset(self):
        o = super().reset()
        if not hasattr(self, "_place"): return o
        for attempt in range(8):
            if attempt: o = super().reset()
            if not self.hold_ok: continue
            n = 0
            for _ in range(200):
                with torch.no_grad(): a = np.clip(self._place.pi(torch.as_tensor(o)).numpy(), -1, 1)
                o, r, d, info = G1Place.step(self, a)
                n = n + 1 if released(self) else 0
                if n >= 10: self.t = 0; self.noc = 0; self.prev_dev = float(np.mean(np.abs(self.arm_t - self.arm0))); return self._obs()
                if d and not info["timeout"]: break
        self.hold_ok = False; return self._obs()


class G1CarryLong(G1Carry):
    """Same as G1Carry but 48 s episodes (the multi-floor delivery carries the box for 40-90 s).  The lift at reset uses the standing walker (`walker`);
    after it the legs are swapped to the carry-gait policy `carry_legs` (so the ARMS are trained against the legs they are deployed with)."""
    T = 2400
    _cl = None

    def __init__(self, seed=0, randomize=True, carry_legs=None, **kw):
        super().__init__(seed, randomize, **kw)
        from robocare.learn.ppo import AC
        self._lift_ac = self._ac
        if carry_legs: self._cl = AC(64, 12); self._cl.load_state_dict(torch.load(carry_legs)["model"]); self._cl.eval()

    def reset(self):
        if self._cl is not None: self._ac = self._lift_ac
        o = super().reset()
        if self._cl is not None: self._ac = self._cl; self.wlast = np.zeros(12)
        return o


class G1CarryLegsLong(G1CarryLegs):
    T = 2400
