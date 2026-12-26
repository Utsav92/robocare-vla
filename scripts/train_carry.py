import sys; sys.path.insert(0, ".")
from robocare.learn.place_env import G1Carry
from robocare.learn.ppo import train
if __name__ == "__main__":
    hours = float(sys.argv[1]) if len(sys.argv) > 1 else 0.05
    train(G1Carry, "checkpoints/carry", hours=hours, resume="checkpoints/carry/carry_v2_long.pt", ent=0.0, init_std=0.3, log_every=5, lr=4e-4, lr_max=6e-4, lr_min=1e-4, n_workers=3,
          free=True, walker="checkpoints/walk/walker_v1.pt", tz=0.69, lift_ckpt="checkpoints/liftfree/liftfree_v1.pt")
