"""Place / retract training in the MISSION world, from REAL arrival states.

Why: `G1Place` was trained from 700 stored post-carry snapshots whose pelvis x/y spread over +-3 m, while the only table in that env stands at one fixed
spot.  Most snapshots therefore had the place target in mid-air or over bare floor, and the policy never saw the situation it meets in a delivery
(robot standing at the destination table after the learned carry + A* approach, mocap table under the target).  Here every episode starts from a state
captured in a real delivery (`scripts/collect_arrival.py`): same table pose, same carry-gait legs, same target definition (pelvis + 0.46 m forward,
table height).  Rewards, observations and success tests are inherited unchanged from `G1Place`.
"""
from __future__ import annotations
import numpy as np, mujoco, torch
from robocare.learn.mission_env import Mission
from robocare.learn.place_env import G1Place, released
from robocare.learn.lift_env import G1Lift
from robocare.learn.ppo import AC


class MissionPlace(Mission):
    def __init__(self, seed=0, randomize=True, arrivals=None, carry_legs="checkpoints/walk5/ckpt.pt", phase="place", tw_noise=0.02, **kw):
        self._arr = None
        super().__init__(seed, **kw)
        z = np.load(arrivals); self._arr = {k.split("_", 1)[1]: z[k] for k in z.files if k.startswith(phase + "_")}; self._phase = phase; self.tw_noise = tw_noise; self.rand = randomize
        self._cl = AC(64, 12); self._cl.load_state_dict(torch.load(carry_legs)["model"]); self._cl.eval(); self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        if self._arr is None: return G1Place.reset(self)                              # called from G1Lift.__init__ before the arrivals are loaded
        S = self._arr; k = int(self.rng.integers(len(S["qpos"]))); m, d = self.m, self.d; mujoco.mj_resetData(m, d)
        s2 = S["s2"][k]; self._put_table(1, s2); self.d.mocap_pos[self.mb[0]] = [40.0, 40.0, 0.0]                 # table 1 (pick-up) parked far away
        d.qpos[:] = S["qpos"][k]; d.qvel[:] = S["qvel"][k]; self.arm_t = S["arm_t"][k].copy(); self.fing_l, self.fing_r = float(S["fing"][k][0]), float(S["fing"][k][1])
        self.last_a = S["last_a"][k].copy(); self.wlast = S["wlast"][k].copy(); self.wphase = float(S["wphase"][k]); self.cmd = np.zeros(3); self._ac = self._cl; self.hold_ok = True; d.ctrl[:] = self.q0
        mujoco.mj_forward(m, d); self.s2 = s2; tw = S["tw"][k].copy()
        if self.rand and self.tw_noise > 0: tw[:2] += self.rng.uniform(-self.tw_noise, self.tw_noise, 2)
        self.tw = tw; self.t = 0; self.noc = 0; self.hold = 0; self.goal = self._rel(self.tw); self.prev_dev = float(np.mean(np.abs(self.arm_t - self.arm0)))
        return self._obs()


def make_retract_arrivals(place_ckpt, arrivals, out, per=3, seed=0):
    """Run the (improved) place policy from real arrival states until the box is released; store those states as retract starts."""
    ac = AC(G1Lift.obs_dim, G1Lift.act_dim); ac.load_state_dict(torch.load(place_ckpt)["model"]); ac.eval()
    env = MissionPlace(seed, arrivals=arrivals, phase="place", walker="checkpoints/walk3/walker_v3.pt", lift_ckpt="checkpoints/liftfree3/lift_v3.pt")
    KEYS = ("qpos", "qvel", "arm_t", "fing", "last_a", "wlast", "wphase", "s2", "tw"); R = {k: [] for k in KEYS}; n = len(env._arr["qpos"])
    for _ in range(n * per):
        o = env.reset(); nrel = 0
        for _ in range(250):
            with torch.no_grad(): a = np.clip(ac.pi(torch.as_tensor(o)).numpy(), -1, 1)
            o, r, dn, info = G1Place.step(env, a); nrel = nrel + 1 if released(env) else 0
            if nrel >= 10:
                R["qpos"].append(env.d.qpos.copy()); R["qvel"].append(env.d.qvel.copy()); R["arm_t"].append(env.arm_t.copy()); R["fing"].append([env.fing_l, env.fing_r]); R["last_a"].append(env.last_a.copy())
                R["wlast"].append(env.wlast.copy()); R["wphase"].append(env.wphase); R["s2"].append(np.array(env.s2, float)); R["tw"].append(env.tw.copy()); break
            if dn and not info["timeout"]: break
    np.savez_compressed(out, **{f"retract_{k}": np.array(v) for k, v in R.items()}); return len(R["qpos"])
