"""Builds dashboard/index.html (single file): replay of a recorded policy/mission run + measured evaluation tables."""
import sys, json, math; sys.path.insert(0, '.')
demo = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "results/demo_run_dashboard.json"))
ev = json.load(open(sys.argv[2] if len(sys.argv) > 2 else "results/eval_delivery.json"))
summary = json.load(open("results/eval_summary.json"))
html = open("scripts/dashboard_template.html").read()
html = html.replace("/*DEMO*/null", json.dumps(demo)).replace("/*SUMMARY*/null", json.dumps(summary)).replace("/*EPISODES*/null", json.dumps(ev["episodes"]))
open("dashboard/index.html", "w").write(html); print("wrote dashboard/index.html", len(html) // 1024, "KB")
