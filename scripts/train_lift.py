import sys; sys.path.insert(0, ".")
from robocare.learn.lift_env import G1Lift
from robocare.learn.ppo import train
if __name__ == "__main__":
    hours = float(sys.argv[1]) if len(sys.argv) > 1 else 0.05
    train(G1Lift, "checkpoints/lift", hours=hours, log_every=5, lr=1e-3, lr_max=1e-3, lr_min=1e-4)
