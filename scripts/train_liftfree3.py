import sys; sys.path.insert(0, ".")
from robocare.learn.lift_env import G1Lift
from robocare.learn.ppo import train
if __name__ == "__main__":
    hours = float(sys.argv[1]) if len(sys.argv) > 1 else 0.05
    train(G1Lift, "checkpoints/liftfree3", hours=hours, resume="checkpoints/liftfree/liftfree_v1.pt", log_every=5, lr=4e-4, lr_max=6e-4, lr_min=1e-4, ent=0.0, init_std=0.4,
          free=True, walker="checkpoints/walk3/walker_v3.pt", tz=0.69)
