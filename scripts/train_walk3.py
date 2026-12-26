import sys; sys.path.insert(0, ".")
from robocare.learn.walk_env import G1Walk
from robocare.learn.ppo import train
if __name__ == "__main__":
    hours = float(sys.argv[1]) if len(sys.argv) > 1 else 0.05
    train(G1Walk, "checkpoints/walk3", hours=hours, resume="checkpoints/walk2/walker_v2.pt", log_every=5, lr=2e-4, lr_max=4e-4, lr_min=5e-5, resume_level=True, ent=0.0, init_std=0.25,
          carry_poses="checkpoints/manip_poses.npy", carry_prob=0.75)
