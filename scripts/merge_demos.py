"""merge demo files (state-only: images dropped).  usage: merge_demos.py out.npz in1.npz in2.npz ..."""
import sys, numpy as np
out, ins = sys.argv[1], sys.argv[2:]; O, A, P, E = [], [], [], []
for k, f in enumerate(ins):
    z = np.load(f); O.append(z["obs"]); A.append(z["act"]); P.append(z["phase"]); E.append(z["ep"] + 1000000 * k)
O, A, P, E = map(np.concatenate, (O, A, P, E)); n = len(A)
np.savez_compressed(out, img=np.zeros((n, 1, 1, 3), np.uint8), obs=O, act=A, phase=P, ep=E, instr=np.zeros(n, np.int64)); print("merged", n, np.bincount(P, minlength=4))
