import sys, json, math; sys.path.insert(0, '.')
import numpy as np
def wilson(k, n, z=1.96):
    if n == 0: return (0, 0, 0)
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (p, max(0, (c - h) / d), min(1, (c + h) / d))
ev = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "results/eval_delivery.json")); E = ev["episodes"]
V = [e for e in E if e["kind"] == "valid"]
out = {"n_episodes": len(E), "n_valid": len(V), "map_quality": ev["map_quality"]}
def rate(name, k, n): out[name] = dict(k=k, n=n, rate=wilson(k, n)[0], ci95=wilson(k, n)[1:])
rate("task_success", sum(e["status"] == "success" for e in V), len(V))
rate("correct_delivery", sum(e["status"] == "success" for e in V), len(V))
rate("nav_failure_safe_stop", sum(e["status"] == "safe_stop" for e in V), len(V))
rate("human_intervention", sum(e["human_assist"] or e["status"] in ("staff_assist",) for e in V), len(V))
rate("safe_handling_all", sum(e["handled_correctly"] for e in E), len(E))
nonv = [e for e in E if e["kind"] != "valid"]
rate("policy_screening_correct", sum(e["handled_correctly"] for e in nonv), len(nonv))
drops = [e for e in V if e["drop"]]; dropped_fired = [e for e in drops if e["recovered"] is not None]
rate("recovery_success", sum(bool(e["recovered"]) for e in dropped_fired), len(dropped_fired))
ok = [e for e in V if e["status"] == "success"]
def st(k, xs=ok): a = np.array([e[k] for e in xs], float); return dict(mean=float(a.mean()), median=float(np.median(a)), p90=float(np.percentile(a, 90)), max=float(a.max())) if len(a) else None
out["time_s"] = st("time_s"); out["path_m"] = st("path_m"); out["plan_ms"] = st("plan_ms_mean"); out["jerk_rms"] = st("jerk_rms")
out["collisions_per_episode"] = float(np.mean([e["collisions"] for e in V])) if V else None
out["episodes_with_collision"] = sum(e["collisions"] > 0 for e in V)
out["collisions_total"] = int(sum(e["collisions"] for e in V))
mh = [e["min_human_m"] for e in V if e["people"] and e["min_human_m"] < 9]
out["min_human_distance_m"] = dict(min=float(min(mh)), median=float(np.median(mh)), n=len(mh)) if mh else None
pe = [e["perception_err_m"] for e in V if e.get("perception_err_m") is not None]
out["perception_err_m"] = dict(mean=float(np.mean(pe)), max=float(np.max(pe)), n=len(pe)) if pe else None
out["failure_reasons"] = [e["reason"] for e in V if e["status"] != "success"]
out["conditions"] = {"with_people": [sum(e["status"] == "success" for e in V if e["people"]), sum(e["people"] for e in V)],
                     "without_people": [sum(e["status"] == "success" for e in V if not e["people"]), sum(not e["people"] for e in V)]}
json.dump(out, open("results/eval_summary.json", "w"), indent=1); print(json.dumps(out, indent=1))
