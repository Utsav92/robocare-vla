import sys; sys.path.insert(0, ".")
from robocare.learn.place_env import G1Retract
from robocare.learn.ppo import train
if __name__ == "__main__":
    hours = float(sys.argv[1]) if len(sys.argv) > 1 else 0.05
    train(G1Retract, "checkpoints/retract2", hours=hours, resume="checkpoints/retract/ckpt.pt", log_every=5, lr=4e-4, lr_max=6e-4, lr_min=1e-4, n_workers=5, ent=0.0, init_std=0.3,
          free=True, walker="checkpoints/walk3/walker_v3.pt", tz=0.69, lift_ckpt="checkpoints/liftfree3/lift_v3.pt", place_ckpt="checkpoints/place7/place_v7.pt",
          post_carry=("checkpoints/carry3/ckpt.pt", "checkpoints/walk5/ckpt.pt"), snaps="checkpoints/postcarry_states.npz")
