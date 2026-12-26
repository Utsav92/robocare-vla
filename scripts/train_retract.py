import sys; sys.path.insert(0, ".")
from robocare.learn.place_env import G1Retract
from robocare.learn.ppo import train
if __name__ == "__main__":
    hours = float(sys.argv[1]) if len(sys.argv) > 1 else 0.05
    train(G1Retract, "checkpoints/retract", hours=hours, resume="checkpoints/place5/ckpt.pt", log_every=5, lr=4e-4, lr_max=6e-4, lr_min=1e-4, n_workers=3, ent=0.0, init_std=0.3,
          free=True, walker="checkpoints/walk3/walker_v3.pt", tz=0.69, lift_ckpt="checkpoints/liftfree3/lift_v3.pt", place_ckpt="checkpoints/place5/ckpt.pt")
