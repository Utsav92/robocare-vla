"""usage: train_vla.py data.npz mode out.pt [epochs]   mode: vla | vla_noimg | vla_notext | bc (state-only MLP, privileged box/goal state)"""
import sys, json; sys.path.insert(0, ".")
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from robocare.vla.model import VLA, PROP_IDX, tok, INSTRUCTIONS
data, mode, out = sys.argv[1:4]; epochs = int(sys.argv[4]) if len(sys.argv) > 4 else 30
D = np.load(data); img = torch.as_tensor(D["img"]).permute(0, 3, 1, 2).contiguous(); obs = torch.as_tensor(D["obs"]); act = torch.as_tensor(D["act"]); ph = torch.as_tensor(D["phase"]).long()
toks = torch.as_tensor(np.array([tok(INSTRUCTIONS[i]) for i in D["instr"]])).long(); ep = D["ep"]; n = len(act)
bc = mode == "bc"; prop = obs if bc else obs[:, PROP_IDX]
model = VLA(use_image=mode in ("vla", "vla_notext"), use_text=mode in ("vla", "vla_noimg"), prop_dim=prop.shape[1]) if True else None
dev = "mps" if torch.backends.mps.is_available() else "cpu"; model.to(dev)
val = torch.as_tensor(ep % 10 == 0); tr = ~val; ti = torch.where(tr)[0]; vi = torch.where(val)[0]; print(mode, "samples", n, "train", len(ti), "val", len(vi), "device", dev)
opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1e-4); steps = epochs * (len(ti) // 256 + 1); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
def batch(ix, aug):
    im = img[ix].float().div(255).to(dev)
    if aug:
        dx, dy = np.random.randint(-4, 5, 2); im = torch.roll(im, (int(dy), int(dx)), (2, 3)); im = im * (0.85 + 0.3 * torch.rand(len(ix), 1, 1, 1, device=dev))
    return im, toks[ix].to(dev), prop[ix].to(dev), act[ix].to(dev), ph[ix].to(dev)
for e in range(epochs):
    model.train(); w = 1.0 / np.sqrt(np.bincount(ph[ti].numpy(), minlength=4)[ph[ti].numpy()].astype(np.float64)); perm = ti[torch.multinomial(torch.as_tensor(w), len(ti), replacement=True)]; tl = 0
    for k in range(0, len(perm), 256):
        im, tk, pr, a, p = batch(perm[k:k + 256], True); pa, pp = model(im, tk, pr); loss = F.mse_loss(pa, a) + 0.1 * F.cross_entropy(pp, p)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tl += loss.item() * len(a)
    model.eval()
    with torch.no_grad():
        im, tk, pr, a, p = batch(vi, False); pa, pp = model(im, tk, pr); vm = F.mse_loss(pa, a).item(); acc = (pp.argmax(-1) == p).float().mean().item()
    if e % 5 == 4 or e == epochs - 1: print(f"epoch {e+1}: train loss {tl/len(ti):.4f}  val action MSE {vm:.4f}  val phase acc {acc:.3f}", flush=True)
torch.save(dict(model=model.state_dict(), mode=mode, prop_dim=prop.shape[1], val_mse=vm, val_phase_acc=acc, samples=n), out); print("saved", out)
