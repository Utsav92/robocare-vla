import sys; sys.path.insert(0, ".")
from robocare.learn.place_env import G1CarryLegsLong
from robocare.learn.ppo import train
if __name__ == "__main__":
    hours = float(sys.argv[1]) if len(sys.argv) > 1 else 0.05
    train(G1CarryLegsLong, "checkpoints/walk6", hours=hours, resume="checkpoints/walk5/ckpt.pt", log_every=5, lr=2e-4, lr_max=4e-4, lr_min=5e-5, ent=0.0, init_std=0.25, n_workers=5,
          free=True, walker="checkpoints/walk3/walker_v3.pt", tz=0.69, lift_ckpt="checkpoints/liftfree3/lift_v3.pt", carry_ckpt=sys.argv[2] if len(sys.argv) > 2 else "checkpoints/carry4/ckpt.pt")
