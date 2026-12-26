import sys, json, time; sys.path.insert(0, '.')
import numpy as np
from robocare.robot import RoboCareAgent
from robocare.bridge import Recorder
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 7
text = sys.argv[2] if len(sys.argv) > 2 else "Bring the sealed gloves from the supply cabinet to room 204."
drop = float(sys.argv[3]) if len(sys.argv) > 3 else None
out = sys.argv[4] if len(sys.argv) > 4 else "results/demo_run"
a = RoboCareAgent(seed=seed, n_people=3, log_path=out + "_events.jsonl")
mq = a.survey(); a.reset_episode((-14, -2.8, 0.0), True)
rec = Recorder(a, every=5); a.frame_cb = rec
res = a.run_instruction(text, drop_at=drop)
rec.save(out + "_frames.json.gz", meta={"text": text, "result": res["status"]})
omap = {f"floor{f}": [[int(x), int(y)] for x, y in zip(*np.nonzero(a.omap.occupied(f)))] for f in (0, 1)}
json.dump({"result": res, "map_quality": mq, "events": a.safety.events, "occ": omap, "rooms": [dict(name=r.name, kind=r.kind, floor=r.floor, rect=r.rect, restricted=r.restricted) for r in a.L.rooms],
           "frames": [{k: v for k, v in f.items() if k in ("t", "floor", "pose", "carrying", "collisions", "people", "pkgs", "v", "elev_z")} for f in rec.frames]},
          open(out + "_dashboard.json", "w"), default=float)
print(res["status"], res["metrics"], len(rec.frames), 'frames')
