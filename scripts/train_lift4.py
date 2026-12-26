"""Lift with an UPRIGHT-box requirement (box z-axis within 25 deg of vertical for the 50-step hold; reward for staying upright).  Fine-tunes lift_v3 (which tips the box ~65 deg)."""
import sys; sys.path.insert(0, ".")
from robocare.learn.lift_env import G1Lift
from robocare.learn.ppo import train
if __name__ == "__main__":
    hours = float(sys.argv[1]) if len(sys.argv) > 1 else 0.05
    train(G1Lift, "checkpoints/lift4", hours=hours, resume="checkpoints/liftfree3/ckpt.pt", log_every=5, lr=4e-4, lr_max=6e-4, lr_min=1e-4, n_workers=10, ent=0.0, init_std=0.4,
          free=True, walker="checkpoints/walk3/walker_v3.pt", tz=0.69, upright=1.0)
