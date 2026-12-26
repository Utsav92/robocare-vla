"""Small Vision-Language-Action model trained FROM SCRATCH (no pretrained VLM) by behaviour cloning on successful rollouts of the RL experts.
Inputs: 64x64 head-camera RGB, an instruction (bag of words), arm proprioception (joint pos/vel, last action, finger closure) -- NO privileged box/goal state.
Outputs: 16-d arm+finger action, 3-way task-phase logits (lift/carry/place).  Walking commands still come from the A* planner."""
from __future__ import annotations
import numpy as np, torch, torch.nn as nn

INSTRUCTIONS = ["pick up the box and place it on the other table", "carry the supply box to the delivery table and put it down",
                "deliver this box to the next table", "take the box from this table and set it on the far table",
                "bring the box across the hospital and leave it on the table"]
VOCAB = sorted({w for s in INSTRUCTIONS for w in s.split()}); W2I = {w: i + 1 for i, w in enumerate(VOCAB)}
PROP_IDX = np.r_[0:28, 49:67]                       # joints, last action, fingers: proprioception only
PHASES = ["lift", "carry", "place", "retract"]


def tok(s, L=12):
    t = [W2I.get(w, 0) for w in s.split()][:L]; return t + [0] * (L - len(t))


class VLA(nn.Module):
    def __init__(self, use_image=True, use_text=True, prop_dim=len(PROP_IDX), state_dim=0):
        super().__init__(); self.use_image, self.use_text, self.state_dim = use_image, use_text, state_dim
        self.cnn = nn.Sequential(nn.Conv2d(3, 32, 5, 2, 2), nn.ReLU(), nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(), nn.Conv2d(64, 64, 3, 2, 1), nn.ReLU(), nn.Conv2d(64, 64, 3, 2, 1), nn.ReLU(), nn.Flatten(), nn.Linear(64 * 16, 128), nn.ReLU())
        self.emb = nn.EmbeddingBag(len(VOCAB) + 1, 48, mode="mean", padding_idx=0); self.txt = nn.Sequential(nn.Linear(48, 64), nn.ReLU())
        self.prop = nn.Sequential(nn.Linear(prop_dim + state_dim, 128), nn.ReLU())
        d = 128 + (128 if use_image else 0) + (64 if use_text else 0)
        self.head = nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 16 + 4))

    def forward(self, img, toks, prop):
        z = [self.prop(prop)]
        if self.use_image: z.append(self.cnn(img))
        if self.use_text: z.append(self.txt(self.emb(toks)))
        o = self.head(torch.cat(z, -1)); return torch.tanh(o[:, :16]), o[:, 16:]
