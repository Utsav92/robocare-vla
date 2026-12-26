"""Place trained from REAL arrival states (mission world: table under the target).  usage: train_place8.py HOURS arrivals.npz [resume.pt] [out_dir]"""
import sys; sys.path.insert(0, ".")
from robocare.learn.mission_place import MissionPlace
from robocare.learn.ppo import train
if __name__ == "__main__":
    hours = float(sys.argv[1]); arr = sys.argv[2]; resume = sys.argv[3] if len(sys.argv) > 3 else "checkpoints/place7/ckpt.pt"; out = sys.argv[4] if len(sys.argv) > 4 else "checkpoints/place8"
    train(MissionPlace, out, hours=hours, resume=resume, log_every=5, lr=4e-4, lr_max=6e-4, lr_min=1e-4, n_workers=6, ent=0.0, init_std=0.25,
          arrivals=arr, phase="place", walker="checkpoints/walk3/walker_v3.pt", lift_ckpt="checkpoints/liftfree3/lift_v3.pt")
