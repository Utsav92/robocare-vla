"""Task H evaluation: push the supply trolley to a dock with pedestrians and random start poses (simulation)."""
import sys, json, time; sys.path.insert(0, '.')
import numpy as np
from robocare.robot import RoboCareAgent
n = int(sys.argv[1]); seed = int(sys.argv[2]); out = sys.argv[3]
a = RoboCareAgent(seed=seed, n_people=3); a.survey(); rng = np.random.default_rng(seed); eps = []
for e in range(n):
    people = bool(rng.random() < 0.7)
    a.reset_episode((float(rng.uniform(-17, -11)), float(rng.uniform(-3.4, -2.2)), float(rng.uniform(-3, 3))), people)
    dest = ["reception", "corridor"][int(rng.integers(2))]
    r = a.run_instruction(f"Push the supply trolley to the {dest}.")
    rec = dict(ep=e, dest=dest, people=people, status=r["status"], reason=r["reason"], park_err_m=r.get("park_err_m"), park_yaw_err_deg=r.get("park_yaw_err_deg"), col_log=[c[1] for c in a.sim.collision_log], **r["metrics"])
    eps.append(rec); print(e, dest, people, r["status"], rec["park_err_m"], rec["collisions"], r["reason"][:60], flush=True)
    json.dump(eps, open(out, "w"), indent=1, default=float)
