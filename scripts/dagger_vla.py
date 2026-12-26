"""DAgger for the VLA (all skills): roll out a mixture of VLA and expert, label every visited state with the EXPERT action, aggregate, retrain.
usage: dagger_vla.py base_data.npz init_vla.pt out_prefix rounds eps_per_round"""
import sys, os; sys.path.insert(0, ".")
import numpy as np, torch, torch.nn.functional as F, subprocess
from robocare.learn.mission_env import Mission
from robocare.learn.lift_env import G1Lift
from robocare.learn.navnv import NVMap
from robocare.learn.pipeline import run_mission
from robocare.learn.ppo import AC
from robocare.vla.data import Ego
from robocare.vla.model import VLA, PROP_IDX, INSTRUCTIONS, tok, PHASES
base, init, outp, rounds, eps = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
def load(p): a = AC(G1Lift.obs_dim, G1Lift.act_dim); a.load_state_dict(torch.load(p)["model"]); a.eval(); return a
EX = dict(lift=load("checkpoints/liftfree3/lift_v3.pt"), carry=load("checkpoints/carry3/ckpt.pt"), place=load("checkpoints/place7/place_v7.pt"), retract=load("checkpoints/retract2/ckpt.pt"))
LEGS = AC(64, 12); LEGS.load_state_dict(torch.load("checkpoints/walk5/ckpt.pt")["model"]); LEGS.eval()
M = NVMap(); env = Mission(0, walker="checkpoints/walk3/walker_v3.pt", lift_ckpt="checkpoints/liftfree3/lift_v3.pt"); ego = Ego(env); rng = np.random.default_rng(5)
D = dict(np.load(base)); D = {k: D[k] for k in ("img", "obs", "act", "phase", "ep", "instr")}; ep0 = int(D["ep"].max()) + 1
def build(ck):
    C = torch.load(ck); m = VLA(True, True, prop_dim=C["prop_dim"]); m.load_state_dict(C["model"]); m.eval(); return m
ck = init
for rd in range(rounds):
    model = build(ck); beta = [0.7, 0.4, 0.2, 0.0][min(rd, 3)]; new = {k: [] for k in D}; stats = []
    for e_i in range(eps):
        s1, s2 = M.sample_stations(1, rng, 8.0, 20.0)[0]; instr = int(rng.integers(len(INSTRUCTIONS))); tk = torch.as_tensor([tok(INSTRUCTIONS[instr])]).long(); buf = []; cnt = [0]
        def policy(phase, o, e):
            a_exp = EX[phase].pi(torch.as_tensor(o)).detach().numpy(); cnt[0] += 1
            if cnt[0] % 3 == 0 or phase != "carry" and cnt[0] % 2 == 0: buf.append((ego(), o.copy(), np.clip(a_exp, -1, 1).astype(np.float32), PHASES.index(phase)))   # expert label for the visited state
            if rng.random() < beta: return a_exp
            im = torch.as_tensor(buf[-1][0] if buf and buf[-1][1] is not None and cnt[0] % 3 == 0 else ego()).permute(2, 0, 1)[None].float().div(255)
            with torch.no_grad(): return model(im, tk, torch.as_tensor(o[PROP_IDX])[None])[0][0].numpy()
        R = run_mission(env, M, s1, s2, policy, carry_legs=LEGS); stats.append(R["ok"])
        for im, o, a, ph in buf: new["img"].append(im); new["obs"].append(o); new["act"].append(a); new["phase"].append(ph); new["ep"].append(ep0); new["instr"].append(instr)
        ep0 += 1
    for k in D: D[k] = np.concatenate([D[k], np.array(new[k])])
    np.savez_compressed(f"{outp}_data.npz", **D); print(f"round {rd}: beta {beta}, rollout full successes {sum(stats)}/{eps}, dataset now {len(D['act'])} samples", flush=True)
    ck = f"{outp}_r{rd}.pt"; subprocess.run(["env", "OMP_NUM_THREADS=2", "PYTHONPATH=.", sys.executable, "scripts/train_vla.py", f"{outp}_data.npz", "vla", ck, "15"], check=True, capture_output=True)
print("final", ck)
