import sys; sys.path.insert(0, ".")
from robocare.learn.walk_env import G1Walk
from robocare.learn.ppo import train
if __name__ == "__main__":
    hours = float(sys.argv[1]) if len(sys.argv) > 1 else 0.05
    train(G1Walk, "checkpoints/walk", hours=hours, resume="checkpoints/walk/ckpt.pt", log_every=5, lr=1.5e-4, lr_max=3e-4, lr_min=5e-5, resume_level=True)
