"""Free-floating Unitree G1 (29 DoF + Dex3 hands) velocity-tracking locomotion env on MuJoCo CPU.
NO harness / weld / anchor: the policy must balance and step.  Policy acts on the 12 leg joints (PD targets);
waist/arms/fingers are held by PD at a (randomised) upper-body pose so the same policy survives arm motion and payload.
Reward follows the standard legged-gym humanoid recipe (velocity tracking + gait-phase contact + regularisers)."""
from __future__ import annotations
import numpy as np, mujoco
from robocare import G1_SCENE

LEG = 12; DT = 0.005; DECIM = 4; CTRL_DT = DT * DECIM
PHASE_T = 0.8
KP = dict(hip_pitch=100, hip_roll=100, hip_yaw=100, knee=150, ankle_pitch=40, ankle_roll=40, waist=200, shoulder=50, elbow=50, wrist=20, hand=5)
KD = dict(hip_pitch=2, hip_roll=2, hip_yaw=2, knee=4, ankle_pitch=2, ankle_roll=2, waist=5, shoulder=2, elbow=2, wrist=1, hand=0.2)


def _group(name):
    for k in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll", "waist", "shoulder", "elbow", "wrist", "hand"):
        if k in name: return k
    raise KeyError(name)


def make_model(payload_kg=0.0):
    m = mujoco.MjModel.from_xml_path(str(G1_SCENE)); m.opt.timestep = DT
    for i in range(m.nu):
        g = _group(m.actuator(i).name); m.actuator_gainprm[i, 0] = KP[g]; m.actuator_biasprm[i, 1] = -KP[g]; m.actuator_biasprm[i, 2] = -KD[g]
    for g in range(m.ngeom):                       # fingers do not matter for walking: drop their collisions (cheaper physics)
        if "hand_" in m.body(m.geom_bodyid[g]).name: m.geom_contype[g] = 0; m.geom_conaffinity[g] = 0
    return m


class G1Walk:
    obs_dim = 3 + 3 + 3 + LEG * 3 + 2 + 17
    act_dim = LEG

    def __init__(self, seed=0, randomize=True, cmd_range=((-0.4, 0.8), (-0.3, 0.3), (-0.8, 0.8)), carry_poses=None, carry_prob=0.6):
        self.carry = None if carry_poses is None else np.load(carry_poses); self.carry_prob = carry_prob; self.level = 0; self.m = self._build_model(); self.d = mujoco.MjData(self.m); self.rng = np.random.default_rng(seed); self.randomize = randomize; self.cmd_range = cmd_range
        m = self.m; self.jq = [m.jnt_qposadr[m.actuator_trnid[i, 0]] for i in range(m.nu)]; self.jv = [m.jnt_dofadr[m.actuator_trnid[i, 0]] for i in range(m.nu)]
        self.default = m.key("stand").qpos.copy(); q0 = np.array([self.default[a] for a in self.jq])
        # leg default pose with slightly bent knees (standard G1 walking default)
        for i in range(LEG):
            n = m.actuator(i).name
            q0[i] = {"hip_pitch": -0.1, "knee": 0.3, "ankle_pitch": -0.2}.get(_group(n), 0.0)
        self.q0 = q0; self.lo = np.array([m.jnt_range[m.actuator_trnid[i, 0]][0] for i in range(m.nu)]); self.hi = np.array([m.jnt_range[m.actuator_trnid[i, 0]][1] for i in range(m.nu)])
        self.feet = [m.body("left_ankle_roll_link").id, m.body("right_ankle_roll_link").id]
        self.floor = m.geom("floor").id if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor") >= 0 else 0
        self.pelvis = m.body("pelvis").id; self.torso = m.body("torso_link").id
        self.foot_geoms = [set(g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_contype[g]) for b in self.feet]
        self.limit_lo = self.lo[:LEG]; self.limit_hi = self.hi[:LEG]
        self.wr = [m.body(n).id for n in ("left_wrist_yaw_link", "right_wrist_yaw_link")]; self.wr_mass = m.body_mass[self.wr].copy()
        self.base_mass = m.body_mass[self.torso]; self.up_target = q0[LEG:].copy(); self.t = 0; self.reset()

    def _build_model(self): return make_model()

    # -------------------------------------------------- helpers
    def _gravity_body(self):
        R = self.d.xmat[self.pelvis].reshape(3, 3); return R.T @ np.array([0, 0, -1.0])
    def _contacts(self):
        c = [False, False]
        for k in range(self.d.ncon):
            a, b = self.d.contact[k].geom1, self.d.contact[k].geom2
            for f in (0, 1):
                if (a in self.foot_geoms[f] and b == self.floor) or (b in self.foot_geoms[f] and a == self.floor): c[f] = True
        return c
    def _obs(self):
        d = self.d; R = d.xmat[self.pelvis].reshape(3, 3); w = R.T @ d.cvel[self.pelvis][:3] if False else d.qvel[3:6]
        q = np.array([d.qpos[a] for a in self.jq]); dq = np.array([d.qvel[a] for a in self.jv])
        moving = np.linalg.norm(self.cmd) > 0.1; ph = self.phase * 2 * np.pi
        phase = np.array([np.sin(ph), np.cos(ph)]) if moving else np.zeros(2)
        up = (q[LEG:LEG + 3 + 14] - self.q0[LEG:LEG + 3 + 14]) if False else np.concatenate([q[12:15], q[15:19], q[29:33]]) - np.concatenate([self.q0[12:15], self.q0[15:19], self.q0[29:33]])
        up = np.concatenate([up, (q[19:22] - self.q0[19:22]), (q[33:36] - self.q0[33:36])])[:17]
        return np.concatenate([w * 0.25, self._gravity_body(), self.cmd * [2.0, 2.0, 0.25], (q[:LEG] - self.q0[:LEG]), dq[:LEG] * 0.05, self.last_a, phase, up]).astype(np.float32)

    def reset(self):
        d, m, r = self.d, self.m, self.rng
        mujoco.mj_resetDataKeyframe(m, d, 0)
        for i, a in enumerate(self.jq): d.qpos[a] = self.q0[i]
        d.qpos[2] = 0.80; d.ctrl[:] = self.q0
        if self.randomize:
            d.qpos[0:2] += r.uniform(-0.1, 0.1, 2); yaw = r.uniform(-np.pi, np.pi); d.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
            d.qpos[[a for a in self.jq[:LEG]]] += r.uniform(-0.05, 0.05, LEG); d.qvel[:6] = r.uniform(-0.1, 0.1, 6)
            m.geom_friction[self.floor, 0] = r.uniform(0.5, 1.5)
            m.body_mass[self.torso] = self.base_mass + r.uniform(0, 3.0)          # payload up to 3 kg in the arms/torso
            self.up_target = self.q0[LEG:].copy()
            arm = np.array([15, 16, 17, 18, 19, 20, 21, 29, 30, 31, 32, 33, 34, 35]) - LEG
            self.up_target[arm] += r.uniform(-0.3, 0.3, len(arm)) * r.choice([0, 1])
            self.up_target = np.clip(self.up_target, self.lo[LEG:] + 0.02, self.hi[LEG:] - 0.02)
            m.body_mass[self.wr] = self.wr_mass
            if self.carry is not None and r.random() < self.carry_prob:        # arms in the real learned carry pose, box mass at the wrists
                self.up_target = np.clip(self.carry[r.integers(len(self.carry))] + r.uniform(-0.05, 0.05, len(self.up_target)), self.lo[LEG:] + 0.01, self.hi[LEG:] - 0.01)
                m.body_mass[self.wr] = self.wr_mass + r.uniform(0.15, 0.4)
        mujoco.mj_forward(m, d)
        self.cmd = self._sample_cmd(); self.phase = 0.0; self.t = 0; self.last_a = np.zeros(LEG); self.last_dq = np.zeros(self.m.nu); self.air = np.zeros(2); self.push_t = r.integers(150, 300)
        return self._obs()

    def _sample_cmd(self):
        r = self.rng; (a, b), (c, e), (f, g) = self.cmd_range
        if getattr(self, "level", 1) == 0: (a, b), (c, e), (f, g) = (0.0, 0.6), (0.0, 0.0), (-0.3, 0.3)      # curriculum level 0: forward walking only
        if r.random() < 0.1: return np.zeros(3)
        return np.array([r.uniform(a, b), r.uniform(c, e), r.uniform(f, g)])

    # -------------------------------------------------- step
    def step(self, a):
        a = np.clip(a, -3, 3); m, d = self.m, self.d
        target = np.concatenate([self.q0[:LEG] + 0.25 * a, self.up_target])
        for _ in range(DECIM):
            d.ctrl[:] = target; mujoco.mj_step(m, d)
        self.t += 1; self.phase = (self.phase + CTRL_DT / PHASE_T) % 1.0
        if self.randomize and self.t == self.push_t:
            d.qvel[0:2] += self.rng.uniform(-0.5, 0.5, 2); self.push_t += self.rng.integers(200, 400)
        if self.t % 250 == 0: self.cmd = self._sample_cmd()
        q = np.array([d.qpos[x] for x in self.jq]); dq = np.array([d.qvel[x] for x in self.jv])
        R = d.xmat[self.pelvis].reshape(3, 3); vb = R.T @ d.qvel[0:3]; wz = (R.T @ d.qvel[3:6])[2] if False else d.qvel[5]
        wb = d.qvel[3:6]
        g = self._gravity_body(); h = d.qpos[2] - getattr(self, "fz", 0.0); con = self._contacts(); moving = np.linalg.norm(self.cmd) > 0.1
        # ---- rewards
        r_lin = np.exp(-np.sum((vb[:2] - self.cmd[:2]) ** 2) / 0.25); r_ang = np.exp(-((wb[2] - self.cmd[2]) ** 2) / 0.25)
        stance = (self.phase < 0.55, (self.phase + 0.5) % 1.0 < 0.55)
        r_gait = (sum(1.0 if con[i] == stance[i] else -1.0 for i in range(2)) / 2) if moving else (1.0 if all(con) else -1.0)
        for i in range(2): self.air[i] = 0 if con[i] else self.air[i] + CTRL_DT
        fv = [np.linalg.norm(d.cvel[b][3:5]) for b in self.feet]; slip = sum(fv[i] for i in range(2) if con[i])
        pos_lim = np.sum(np.clip(self.limit_lo + 0.05 - q[:LEG], 0, None) + np.clip(q[:LEG] - (self.limit_hi - 0.05), 0, None))
        hipdev = abs(q[1]) + abs(q[2]) + abs(q[7]) + abs(q[8])
        torque = np.sum(np.abs(d.actuator_force[:LEG]))
        acc = np.sum(((dq - self.last_dq) / CTRL_DT) ** 2); self.last_dq = dq
        rew = (1.5 * r_lin + 0.8 * r_ang + 0.5 * r_gait + 0.15 - 2.0 * vb[2] ** 2 - 0.05 * np.sum(wb[:2] ** 2) - 2.0 * np.sum(g[:2] ** 2)
               - 10.0 * (h - 0.74) ** 2 - 2.5e-7 * acc - 0.05 * np.sum((a - self.last_a) ** 2) - 1e-4 * torque - 5.0 * pos_lim - 0.1 * slip - 0.5 * hipdev)
        self.last_a = a.copy()
        fell = (h < 0.45) or (g[2] > -0.5)
        done = fell or self.t >= 750
        info = dict(fell=fell, timeout=(self.t >= 750 and not fell), vx=vb[0], cmd=self.cmd.copy(), h=h)
        if fell: rew -= 5.0
        obs = self._obs()
        return obs, float(rew), done, info


class G1WalkBox(G1Walk):
    """Walking while REALLY holding a 0.6 kg box between both hands (friction only): starts from real end states of the learned lift policy.
    Arms/fingers are PD-held at the lift's final targets.  Falling or losing the box ends the episode."""
    def __init__(self, seed=0, randomize=True, states="checkpoints/hold_states.npz", **kw):
        self.S = np.load(states); super().__init__(seed, randomize, **kw)

    def _build_model(self):
        spec = mujoco.MjSpec.from_file(str(G1_SCENE)); spec.option.timestep = DT
        b = spec.worldbody.add_body(); b.name = "box"; b.pos = [0, 0, 5]; b.add_freejoint()
        g = b.add_geom(); g.name = "boxgeom"; g.type = mujoco.mjtGeom.mjGEOM_BOX; g.size = [0.14, 0.11, 0.09]; g.mass = 0.6; g.friction = [1.2, 0.01, 0.001]; g.rgba = [0.75, 0.6, 0.35, 1]
        m = spec.compile()
        for i in range(m.nu):
            gname = _group(m.actuator(i).name); m.actuator_gainprm[i, 0] = KP[gname]; m.actuator_biasprm[i, 1] = -KP[gname]; m.actuator_biasprm[i, 2] = -KD[gname]
        return m

    def reset(self):
        self.box = self.m.body("box").id; super().reset(); d, m = self.d, self.m; k = int(self.rng.integers(len(self.S["qpos"])))
        d.qpos[:] = self.S["qpos"][k]; d.qvel[:] = self.S["qvel"][k]; self.up_target = self.S["tgt"][k].copy(); d.ctrl[:LEG] = self.q0[:LEG]; d.ctrl[LEG:] = self.up_target
        m.body_mass[self.torso] = self.base_mass; mujoco.mj_forward(m, d); self.last_dq = np.zeros(m.nu); return self._obs()

    def step(self, a):
        o, r, done, info = super().step(a)
        bp = self.d.xpos[self.box]; lost = bp[2] < 0.35 or np.linalg.norm(bp[:2] - self.d.xpos[self.pelvis][:2]) > 0.9
        if lost and not info["fell"]: info["fell"] = True; info["timeout"] = False; done = True; r -= 5.0
        return o, r, done, info
