"""Minimal multi-process PPO (torch, CPU).  Workers each own several MuJoCo envs; main process batches policy inference."""
from __future__ import annotations
import multiprocessing as mp, time, os, json
import numpy as np, torch, torch.nn as nn


def _worker(conn, env_cls, n_env, seed, kw):
    torch.set_num_threads(1)
    envs = [env_cls(seed * 1000 + i, **kw) for i in range(n_env)]; obs = np.stack([e.reset() for e in envs]); conn.send(obs)
    while True:
        cmd, data = conn.recv()
        if cmd == "step":
            O, R, D, TO, ST = [], [], [], [], []
            for e, a in zip(envs, data):
                o, r, d, info = e.step(a); to = o if (d and info["timeout"]) else None
                ST.append((info["fell"], info["timeout"], info["vx"], *info["cmd"][:1]))
                if d: o = e.reset()
                O.append(o); R.append(r); D.append(d); TO.append(to if to is not None else np.zeros_like(o))
            conn.send((np.stack(O), np.array(R, np.float32), np.array(D), np.stack(TO), np.array([x[1] for x in ST]), np.array(ST, np.float32)))
        elif cmd == "close": break
        elif cmd == "set":
            for e in envs: setattr(e, data[0], data[1])


class VecEnv:
    def __init__(self, env_cls, n_workers, n_per, seed=0, **kw):
        ctx = mp.get_context("fork"); self.conns = []; self.ps = []
        for w in range(n_workers):
            a, b = ctx.Pipe(); p = ctx.Process(target=_worker, args=(b, env_cls, n_per, seed * 100 + w, kw), daemon=True); p.start(); self.conns.append(a); self.ps.append(p)
        self.n = n_workers * n_per; self.per = n_per
        self.obs = np.concatenate([c.recv() for c in self.conns])
    def step(self, act):
        for i, c in enumerate(self.conns): c.send(("step", act[i * self.per:(i + 1) * self.per]))
        res = [c.recv() for c in self.conns]
        return tuple(np.concatenate([r[k] for r in res]) for k in range(6))
    def close(self):
        for c in self.conns: c.send(("close", None))


def mlp(i, h, o, last_gain=1.0):
    layers = []; d = i
    for x in h: layers += [nn.Linear(d, x), nn.ELU()]; d = x
    layers.append(nn.Linear(d, o)); net = nn.Sequential(*layers)
    for l in net:
        if isinstance(l, nn.Linear): nn.init.orthogonal_(l.weight, 2 ** 0.5); nn.init.zeros_(l.bias)
    nn.init.orthogonal_(net[-1].weight, last_gain); return net


class AC(nn.Module):
    def __init__(self, od, ad, init_std=0.8):
        super().__init__(); self.pi = mlp(od, [256, 256, 128], ad, 0.01); self.v = mlp(od, [256, 256, 128], 1, 1.0); self.logstd = nn.Parameter(torch.full((ad,), float(np.log(init_std))))
    def dist(self, o): return torch.distributions.Normal(self.pi(o), self.logstd.exp())


def rr_ok(recent):
    rr = recent[-150:]; return len(rr) >= 150 and np.mean([x[1] for x in rr]) > 600


def train(env_cls, out_dir, lr_max=2e-3, lr_min=3e-4, n_workers=5, n_per=24, horizon=48, iters=100000, hours=1.0, gamma=0.99, lam=0.95, lr=1e-3, resume=None, log_every=10, resume_level=False, ent=0.003, init_std=None, **kw):
    os.makedirs(out_dir, exist_ok=True); torch.set_num_threads(3)
    ve = VecEnv(env_cls, n_workers, n_per, **kw); N = ve.n; od = ve.obs.shape[1]; ad = env_cls.act_dim
    ac = AC(od, ad); opt = torch.optim.Adam(ac.parameters(), lr=lr); start_it = 0; steps = 0
    if resume and os.path.exists(resume):
        ck = torch.load(resume); ac.load_state_dict(ck["model"]); (opt.load_state_dict(ck["opt"]) if "opt" in ck else None); start_it = ck["it"]; steps = ck["steps"]; print("resumed", start_it, steps)
        if init_std: ac.logstd.data.fill_(float(np.log(init_std)))
    if resume_level: [c.send(("set", ("level", 1))) for c in ve.conns]
    obs = torch.as_tensor(ve.obs); t0 = time.time(); logf = open(f"{out_dir}/log.jsonl", "a"); ep_ret = np.zeros(N); ep_len = np.zeros(N); recent = []; falls = 0; eps = 0; level = [0]; best = [9.0]
    for it in range(start_it, iters):
        O = torch.zeros(horizon, N, od); A = torch.zeros(horizon, N, ad); LP = torch.zeros(horizon, N); V = torch.zeros(horizon + 1, N); R = torch.zeros(horizon, N); Dn = torch.zeros(horizon, N); stats = []
        for t in range(horizon):
            with torch.no_grad():
                dist = ac.dist(obs); a = dist.sample(); lp = dist.log_prob(a).sum(-1); v = ac.v(obs).squeeze(-1)
            o2, r, d, to_obs, to_flag, st = ve.step(a.numpy()); r = torch.as_tensor(r)
            if to_flag.any():                                              # bootstrap through time-outs
                with torch.no_grad(): vt = ac.v(torch.as_tensor(to_obs)).squeeze(-1)
                r = r + gamma * vt * torch.as_tensor(to_flag.astype(np.float32))
            O[t], A[t], LP[t], V[t], R[t], Dn[t] = obs, a, lp, v, r, torch.as_tensor(d.astype(np.float32)); obs = torch.as_tensor(o2); stats.append(st)
            ep_ret += r.numpy(); ep_len += 1
            for i in np.where(d)[0]: recent.append((ep_ret[i], ep_len[i], st[i][0])); ep_ret[i] = 0; ep_len[i] = 0
        with torch.no_grad(): V[horizon] = ac.v(obs).squeeze(-1)
        adv = torch.zeros(horizon, N); last = 0
        for t in reversed(range(horizon)):
            nd = 1.0 - Dn[t]; delta = R[t] + gamma * V[t + 1] * nd - V[t]; last = delta + gamma * lam * nd * last; adv[t] = last
        ret = adv + V[:horizon]; bo, ba, blp, badv, bret = O.reshape(-1, od), A.reshape(-1, ad), LP.reshape(-1), adv.reshape(-1), ret.reshape(-1)
        badv = (badv - badv.mean()) / (badv.std() + 1e-8); B = bo.shape[0]; kl_m = 0
        for ep in range(5):
            perm = torch.randperm(B)
            for mb in perm.chunk(4):
                dist = ac.dist(bo[mb]); lp = dist.log_prob(ba[mb]).sum(-1); ratio = (lp - blp[mb]).exp()
                l_pi = -torch.min(ratio * badv[mb], ratio.clamp(0.8, 1.2) * badv[mb]).mean(); l_v = 0.5 * (ac.v(bo[mb]).squeeze(-1) - bret[mb]).pow(2).mean()
                loss = l_pi + l_v - ent * dist.entropy().sum(-1).mean(); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(ac.parameters(), 1.0); opt.step()
                with torch.no_grad(): kl_m = ((lp - blp[mb]).mean().item() * -1 + 0 * kl_m)
            with torch.no_grad():
                d2 = ac.dist(bo); kl = (blp - d2.log_prob(ba).sum(-1)).mean().item()
            if kl > 0.03: break
        if kl > 0.015: lr = max(lr / 1.3, lr_min)
        elif kl < 0.008: lr = min(lr * 1.3, lr_max)
        for g in opt.param_groups: g["lr"] = lr
        steps += horizon * N
        if it % log_every == 0:
            S = np.concatenate(stats); rr = recent[-200:]
            row = dict(it=it, steps=steps, hours=(time.time() - t0) / 3600, rew_step=float(R.mean()), ep_ret=float(np.mean([x[0] for x in rr])) if rr else 0, ep_len=float(np.mean([x[1] for x in rr])) if rr else 0,
                       fall_frac=float(np.mean([x[2] for x in rr])) if rr else 1, std=float(ac.logstd.exp().mean()), lr=lr, kl=kl)
            logf.write(json.dumps(row) + "\n"); logf.flush(); print({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}, flush=True)
            torch.save(dict(model=ac.state_dict(), opt=opt.state_dict(), it=it + 1, steps=steps), f"{out_dir}/ckpt.pt")
            if len(recent) >= 300:
                sc_ = np.mean([x[2] for x in recent[-300:]]) - 0.0005 * np.mean([x[1] for x in recent[-300:]])
                if sc_ < best[0]: best[0] = sc_; torch.save(dict(model=ac.state_dict(), it=it + 1, steps=steps, fall=float(np.mean([x[2] for x in recent[-300:]]))), f"{out_dir}/ckpt_best.pt")
        if it % 5 == 0 and rr_ok(recent) and level[0] == 0 and not resume_level: level[0] = 1; [c.send(("set", ("level", 1))) for c in ve.conns]; print("CURRICULUM -> full command range", flush=True)
        if (time.time() - t0) / 3600 > hours: break
    torch.save(dict(model=ac.state_dict(), opt=opt.state_dict(), it=it + 1, steps=steps), f"{out_dir}/ckpt.pt"); ve.close()
