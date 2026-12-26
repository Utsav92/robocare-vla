# RoboCare VLA (work in progress)

Autonomous hospital-logistics humanoid (Unitree G1) in MuJoCo on Apple Silicon. Two-floor synthetic hospital, LiDAR mapping,
human-aware navigation with an elevator, rule-based safety/policy layer, a camera-verified supply-delivery workflow with
drop recovery, a UE-ready trajectory recorder, and a command-center replay dashboard.

**Read `docs/STATUS.md` first**: it lists what is real, the simplifications behind every number, and everything that is not built
(learned policies, Lightwheel hospital demos, Unreal hospital/4K renders, most of the tasks in the spec).

## Run it (uses the RoboDex virtualenv; Menagerie G1 is linked from RoboDex/third_party)

```bash
cd ~/RoboCare
PYTHONPATH=. .venv/bin/python -m pytest tests -q                       # policy/safety/layout tests
PYTHONPATH=. .venv/bin/python scripts/render_overview.py               # top-down floor images -> results/
PYTHONPATH=. .venv/bin/python scripts/record_demo.py 7                 # one delivery, records frames + events
PYTHONPATH=. .venv/bin/python scripts/eval_delivery.py --n 60 --seed 200 --out results/eval_delivery_heldout.json
PYTHONPATH=. .venv/bin/python scripts/summarize_eval.py results/eval_delivery_heldout.json
PYTHONPATH=. .venv/bin/python scripts/build_dashboard.py               # -> dashboard/index.html
```

## Layout

- `robocare/hospital.py` layout + MJCF generator (rooms, walls, furniture, packages, trolleys, elevator, people)
- `robocare/sim.py` G1 + hospital simulation (harness-driven base, LiDAR, people, collisions, kinematic attach)
- `robocare/nav.py` occupancy mapping, A*, person detection, dynamic-window planner
- `robocare/safety.py`, `robocare/planner.py` policy screen, authorisation, speed caps; instruction parser
- `robocare/robot.py` agent: mapping, goto, elevator, perception, grasp/place, delivery workflow, recovery
- `robocare/bridge.py` MuJoCo -> Unreal trajectory recorder (UE project not built)

## Demo video
`media/RoboCare_VLA_research_demo_unreal.mp4` (about 1.5 min): four Unreal Engine delivery episodes plus a results card. Measured in simulation. The hospital, people and props in the Unreal renders come from NVIDIA assets, which are not included in this repo. The scene exports and large data are git-ignored, so the Unreal part cannot be rebuilt from this repo alone.
