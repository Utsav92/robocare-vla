import sys; sys.path.insert(0, ".")
from robocare.learn.place_env import G1CarryLong
from robocare.learn.ppo import train
if __name__ == "__main__":
    hours = float(sys.argv[1]) if len(sys.argv) > 1 else 0.05
    train(G1CarryLong, "checkpoints/carry4", hours=hours, resume="checkpoints/carry3/ckpt.pt", log_every=5, lr=3e-4, lr_max=5e-4, lr_min=1e-4, n_workers=5, ent=0.0, init_std=0.25,
          free=True, walker="checkpoints/walk3/walker_v3.pt", carry_legs="checkpoints/walk5/ckpt.pt", tz=0.69, lift_ckpt="checkpoints/liftfree3/lift_v3.pt")
