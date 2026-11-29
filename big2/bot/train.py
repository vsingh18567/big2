"""PPO self-play trainer. Rust actors generate data; this process updates the network.

Example:
    .venv/bin/python -m big2.bot.train --run ppo_a --iters 300
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from big2.bot.model import BOT_BIN, ROOT, export_weights, load_npy_dir, make_net, segment_log_softmax  # noqa: F401

RUNS = ROOT / "experiments" / "runs"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--iters", type=int, default=200)
    p.add_argument("--games", type=int, default=8000, help="self-play games per iteration")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--minibatch", type=int, default=8192)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lr-final", type=float, default=None)
    p.add_argument("--ent", type=float, default=0.01)
    p.add_argument("--ent-final", type=float, default=None)
    p.add_argument("--vf", type=float, default=0.5)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--max-grad", type=float, default=1.0)
    p.add_argument("--temp", type=float, default=1.0)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--loss-card-weight", type=float, default=0.5)
    p.add_argument("--pool", default="self:0.8,smart:0.05,greedy:0.05,past:0.1")
    p.add_argument("--learner-seats", type=int, default=1)
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--depth", type=int, default=3)
    p.add_argument("--joint", type=int, default=256)
    p.add_argument("--head", default="128")
    p.add_argument("--snapshot-every", type=int, default=10)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--eval-deals", type=int, default=500)
    p.add_argument("--eval-opps", default="smart,greedy,random", help="comma list of opponent specs for periodic eval")
    p.add_argument("--threads", type=int, default=14)
    p.add_argument("--device", default="mps")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--init", default=None, help="torch checkpoint to initialise from")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--priv-critic", action="store_true", help="separate critic that also sees hidden hands")
    p.add_argument("--opp-style", action="store_true", help="policy input includes the opponents' style features")
    p.add_argument("--critic-lr", type=float, default=3e-4)
    return p.parse_args()


def build_pool(spec: str, snapshots: list[Path], rng: random.Random) -> str:
    items = []
    for part in spec.split(","):
        name, w = part.rsplit(":", 1)
        w = float(w)
        if name == "past":
            if not snapshots:
                continue
            chosen = rng.sample(snapshots, min(4, len(snapshots)))
            # Bias toward recent snapshots: always include the latest.
            if snapshots[-1] not in chosen:
                chosen[-1] = snapshots[-1]
            for s in chosen:
                items.append(f"net:{s}:1.0:{w / len(chosen):.5f}")
        else:
            items.append(f"{name}:{w}")
    return ",".join(items)


def run_eval(weights: Path, deals: int, threads: int, seed: int, opps: str = "smart,greedy,random") -> dict:
    out = subprocess.run(
        [str(BOT_BIN / "eval"), "--bot", f"net:{weights}", "--opp", opps,
         "--deals", str(deals), "--seed", str(seed), "--threads", str(threads)],
        check=True, capture_output=True, text=True).stdout
    res = {}
    for line in out.strip().splitlines():
        d = json.loads(line)
        op = d["opponent"]
        name = op if not op.startswith("net:") else "net:" + "/".join(Path(op[4:].split(":")[0]).with_suffix("").parts[-3::2])
        res[name] = {"wr": d["win_rate"], "reward": d["avg_reward"]}
    return res


class Critic(torch.nn.Module):
    """Training-only value function with access to the other players' hands."""

    def __init__(self, state_scale: torch.Tensor, hidden: int = 512):
        super().__init__()
        self.register_buffer("state_scale", state_scale.clone())
        d = state_scale.numel() + 156
        self.net = torch.nn.Sequential(
            torch.nn.Linear(d, hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, hidden), torch.nn.ReLU(),
            torch.nn.Linear(hidden, hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, 1))

    def forward(self, states_u8, others_u8):
        x = torch.cat([states_u8.float() * self.state_scale, others_u8.float()], dim=1)
        return self.net(x).squeeze(-1)


def gae_from_values(values: np.ndarray, next_idx: np.ndarray, reward: np.ndarray, gamma: float, lam: float):
    n = len(values)
    adv = np.zeros(n, dtype=np.float32)
    nxt = next_idx.astype(np.int64)
    last = nxt == 0xFFFFFFFF
    vnext = np.where(last, 0.0, values[np.where(last, 0, nxt)])
    delta = np.where(last, reward, gamma * vnext) - values
    for i in range(n - 1, -1, -1):
        j = nxt[i]
        adv[i] = delta[i] + (0.0 if last[i] else gamma * lam * adv[j])
    return adv, adv + values


class Batch:
    """One iteration of self-play data resident on the training device."""

    def __init__(self, d: dict[str, np.ndarray], device: str):
        t = lambda a, dt: torch.from_numpy(np.ascontiguousarray(a)).to(device=device, dtype=dt)  # noqa: E731
        self.n = len(d["chosen"])
        self.states = t(d["states"], torch.uint8)
        self.cands = t(d["cands"], torch.uint8)
        self.cand_start = t(d["cand_start"].astype(np.int64), torch.long)
        self.cand_count = t(d["cand_count"].astype(np.int64), torch.long)
        self.chosen = t(d["chosen"].astype(np.int64), torch.long)
        self.logp = t(d["logp"], torch.float32)
        self.ret = t(d["ret"], torch.float32)
        adv = d["adv"]
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        self.adv = t(adv, torch.float32)
        self.value = t(d["value"], torch.float32)
        self.others = t(d["others"], torch.uint8) if "others" in d else None
        self.device = device

    def set_advantages(self, adv: np.ndarray, ret: np.ndarray):
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        self.adv = torch.from_numpy(adv.astype(np.float32)).to(self.device)
        self.ret = torch.from_numpy(ret.astype(np.float32)).to(self.device)

    def gather(self, idx: torch.Tensor):
        b = idx.numel()
        cnt = self.cand_count[idx]
        offs = torch.cumsum(cnt, 0) - cnt
        owner = torch.repeat_interleave(torch.arange(b, device=self.device), cnt)
        pos = torch.arange(owner.numel(), device=self.device) - offs[owner]
        cidx = self.cand_start[idx][owner] + pos
        return self.states[idx], self.cands[cidx], owner, offs + self.chosen[idx]


def main():
    a = parse_args()
    run_dir = RUNS / a.run
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "snapshots").mkdir(exist_ok=True)
    data_dir = run_dir / "data"
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    head = tuple(int(x) for x in a.head.split(",") if x)
    net = make_net(opp=a.opp_style, hidden=a.hidden, depth=a.depth, joint=a.joint, head=head).to(a.device)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr, eps=1e-5)
    start_iter = 0
    snapshots: list[Path] = []
    ckpt_path = run_dir / "latest.pt"
    if a.resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=a.device)
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start_iter = ck["iter"] + 1
        snapshots = [Path(s) for s in ck["snapshots"]]
    elif a.init:
        from big2.bot.model import load_state_padded
        ck = torch.load(a.init, map_location="cpu")
        load_state_padded(net, ck["model"])
        net.to(a.device)
    (run_dir / "config.json").write_text(json.dumps(vars(a), indent=2))
    weights = run_dir / "current.bin"
    export_weights(net, weights)
    log = open(run_dir / "metrics.jsonl", "a")
    critic = critic_opt = None
    if a.priv_critic:
        critic = Critic(net.state_scale).to(a.device)
        critic_opt = torch.optim.Adam(critic.parameters(), lr=a.critic_lr, eps=1e-5)
        if a.resume and (run_dir / "critic.pt").exists():
            cc = torch.load(run_dir / "critic.pt", map_location=a.device)
            critic.load_state_dict(cc["model"])
            critic_opt.load_state_dict(cc["opt"])

    for it in range(start_iter, a.iters):
        frac = it / max(1, a.iters - 1)
        lr = a.lr if a.lr_final is None else a.lr + (a.lr_final - a.lr) * frac
        ent_coef = a.ent if a.ent_final is None else a.ent + (a.ent_final - a.ent) * frac
        for g in opt.param_groups:
            g["lr"] = lr
        t0 = time.time()
        pool = build_pool(a.pool, snapshots, rng)
        sp = subprocess.run(
            [str(BOT_BIN / "selfplay"), "--weights", str(weights), "--out", str(data_dir), "--games", str(a.games),
             "--threads", str(a.threads), "--seed", str(a.seed * 100003 + it), "--temp", str(a.temp),
             "--lam", str(a.lam), "--loss-card-weight", str(a.loss_card_weight), "--pool", pool,
             "--learner-seats", str(a.learner_seats)],
            check=True, capture_output=True, text=True)
        sp_stats = json.loads(sp.stdout.strip().splitlines()[-1])
        t1 = time.time()
        raw = load_npy_dir(data_dir)
        batch = Batch(raw, a.device)
        critic_ev = None
        if critic is not None:
            with torch.no_grad():
                cv = torch.cat([critic(batch.states[s:s + 65536], batch.others[s:s + 65536])
                                for s in range(0, batch.n, 65536)]).cpu().numpy()
            adv_np, ret_np = gae_from_values(cv, raw["next_idx"], raw["reward"], 1.0, a.lam)
            batch.set_advantages(adv_np, ret_np)
            critic_ev = float(1 - np.var(ret_np - cv) / max(1e-8, np.var(ret_np)))
        stats = {"pg": 0.0, "vf": 0.0, "ent": 0.0, "kl": 0.0, "clipfrac": 0.0}
        nmb = 0
        for _ in range(a.epochs):
            perm = torch.randperm(batch.n, device=a.device)
            for s in range(0, batch.n, a.minibatch):
                idx = perm[s:s + a.minibatch]
                st, cd, owner, chosen_flat = batch.gather(idx)
                v, logits = net(st, cd, owner)
                lp_all = segment_log_softmax(logits, owner, idx.numel())
                lp = lp_all[chosen_flat]
                ratio = (lp - batch.logp[idx]).exp()
                adv = batch.adv[idx]
                pg = -torch.min(ratio * adv, ratio.clamp(1 - a.clip, 1 + a.clip) * adv).mean()
                vf = F.mse_loss(v, batch.ret[idx])
                p_all = lp_all.exp()
                ent = -torch.zeros(idx.numel(), device=a.device).index_add_(0, owner, p_all * lp_all).mean()
                loss = pg + a.vf * vf - ent_coef * ent
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), a.max_grad)
                opt.step()
                if critic is not None:
                    cl = F.mse_loss(critic(st, batch.others[idx]), batch.ret[idx])
                    critic_opt.zero_grad(set_to_none=True)
                    cl.backward()
                    torch.nn.utils.clip_grad_norm_(critic.parameters(), a.max_grad)
                    critic_opt.step()
                with torch.no_grad():
                    stats["pg"] += pg.item()
                    stats["vf"] += vf.item()
                    stats["ent"] += ent.item()
                    stats["kl"] += (batch.logp[idx] - lp).mean().item()
                    stats["clipfrac"] += ((ratio - 1).abs() > a.clip).float().mean().item()
                nmb += 1
        stats = {k: v / max(1, nmb) for k, v in stats.items()}
        with torch.no_grad():
            var_ret = batch.ret.var().item()
            ev = 1 - (batch.ret - batch.value).var().item() / max(1e-8, var_ret)
        export_weights(net, weights)
        t2 = time.time()
        if critic is not None:
            torch.save({"model": critic.state_dict(), "opt": critic_opt.state_dict()}, run_dir / "critic.pt")
        row = {"iter": it, "lr": lr, "ent_coef": ent_coef, **stats, "value_ev": ev, "critic_ev": critic_ev,
               "selfplay": sp_stats,
               "t_selfplay": t1 - t0, "t_train": t2 - t1}
        if (it + 1) % a.snapshot_every == 0:
            snap = run_dir / "snapshots" / f"it{it + 1:05d}.bin"
            export_weights(net, snap)
            snapshots.append(snap)
            torch.save({"model": net.state_dict(), "config": net.config}, run_dir / "snapshots" / f"it{it + 1:05d}.pt")
        if (it + 1) % a.eval_every == 0:
            row["eval"] = run_eval(weights, a.eval_deals, a.threads, seed=999, opps=a.eval_opps)
        torch.save({"model": net.state_dict(), "opt": opt.state_dict(), "iter": it, "config": net.config,
                    "snapshots": [str(s) for s in snapshots]}, ckpt_path)
        log.write(json.dumps(row) + "\n")
        log.flush()
        ev_s = ""
        if "eval" in row:
            ev_s = " | " + " ".join(f"{k}={v['wr']:.3f}" for k, v in row["eval"].items())
        print(f"it {it} dec={sp_stats['decisions']} wr={sp_stats['learner_win_rate']:.3f} len={sp_stats['avg_game_len']:.1f} "
              f"pg={stats['pg']:.4f} vf={stats['vf']:.4f} ent={stats['ent']:.3f} kl={stats['kl']:.4f} "
              f"cf={stats['clipfrac']:.3f} ev={ev:.3f} cev={critic_ev if critic_ev is None else round(critic_ev, 3)} t={t1 - t0:.1f}+{t2 - t1:.1f}s{ev_s}", flush=True)


if __name__ == "__main__":
    main()
