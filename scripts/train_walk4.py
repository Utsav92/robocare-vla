import sys; sys.path.insert(0, ".")
from robocare.learn.walk_env import G1WalkBox
from robocare.learn.ppo import train
if __name__ == "__main__":
    hours = float(sys.argv[1]) if len(sys.argv) > 1 else 0.05
    train(G1WalkBox, "checkpoints/walk4", hours=hours, resume="checkpoints/walk3/walker_v3.pt", log_every=5, lr=3e-4, lr_max=5e-4, lr_min=5e-5, resume_level=True, ent=0.0, init_std=0.3, n_workers=3, states="checkpoints/hold_states.npz")
