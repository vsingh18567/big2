"""Behaviour cloning of a population of players (learned opponent model) from `gen_opp` data."""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from big2.bot.model import ROOT, export_weights, load_npy_dir, make_net, segment_log_softmax


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--data", nargs="+", required=True)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--joint", type=int, default=128)
    p.add_argument("--head", default="64")
    p.add_argument("--no-ext", action="store_true", help="train without style features (ablation)")
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--minibatch", type=int, default=8192)
    p.add_argument("--device", default="mps")
    a = p.parse_args()
    run_dir = ROOT / "experiments" / "runs" / a.run
    run_dir.mkdir(parents=True, exist_ok=True)
    parts = [load_npy_dir(d) for d in a.data]
    off = np.cumsum([0] + [len(x["cands"]) for x in parts[:-1]])
    d = {k: np.concatenate([x[k] for x in parts]) for k in ("states", "cands", "cand_count", "chosen", "agent")}
    d["cand_start"] = np.concatenate([x["cand_start"].astype(np.int64) + o for x, o in zip(parts, off)])
    ext = not a.no_ext
    states = d["states"] if ext else d["states"][:, :-11]
    net = make_net(ext=ext, hidden=a.hidden, depth=a.depth, joint=a.joint,
                   head=tuple(int(x) for x in a.head.split(",") if x)).to(a.device)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    dev = a.device
    T = lambda x, dt: torch.from_numpy(np.ascontiguousarray(x)).to(dev, dt)  # noqa: E731
    S, C = T(states, torch.uint8), T(d["cands"], torch.uint8)
    cs, cc = T(d["cand_start"], torch.long), T(d["cand_count"].astype(np.int64), torch.long)
    ch, ag = T(d["chosen"].astype(np.int64), torch.long), d["agent"]
    n = len(d["chosen"])
    rng = np.random.default_rng(0)
    perm0 = rng.permutation(n)
    va, tr = perm0[: n // 20], perm0[n // 20:]

    def run(idx_np, train):
        idx = T(idx_np, torch.long)
        cnt = cc[idx]
        offs = torch.cumsum(cnt, 0) - cnt
        owner = torch.repeat_interleave(torch.arange(idx.numel(), device=dev), cnt)
        cidx = cs[idx][owner] + torch.arange(owner.numel(), device=dev) - offs[owner]
        _, logits = net(S[idx], C[cidx], owner)
        lp = segment_log_softmax(logits, owner, idx.numel())
        nll = -lp[offs + ch[idx]]
        if train:
            opt.zero_grad(set_to_none=True)
            nll.mean().backward()
            opt.step()
        with torch.no_grad():
            big = torch.full((idx.numel(),), -1e30, device=dev).scatter_reduce(0, owner, logits, reduce="amax")
            acc = (logits[offs + ch[idx]] >= big).float()
        return nll.detach(), acc

    log = open(run_dir / "metrics.jsonl", "a")
    for ep in range(a.epochs):
        for g in opt.param_groups:
            g["lr"] = a.lr * (1 - 0.9 * ep / max(1, a.epochs - 1))
        perm = rng.permutation(tr)
        for s in range(0, len(perm), a.minibatch):
            run(perm[s:s + a.minibatch], True)
        net.eval()
        with torch.no_grad():
            res = [run(va[s:s + 16384], False) for s in range(0, len(va), 16384)]
        net.train()
        nll = torch.cat([r[0] for r in res]).cpu().numpy()
        acc = torch.cat([r[1] for r in res]).cpu().numpy()
        per = {int(k): {"nll": float(nll[ag[va] == k].mean()), "acc": float(acc[ag[va] == k].mean())}
               for k in np.unique(ag[va])}
        row = {"epoch": ep, "nll": float(nll.mean()), "acc": float(acc.mean()), "per_agent": per}
        log.write(json.dumps(row) + "\n")
        log.flush()
        print(row, flush=True)
    export_weights(net, run_dir / "opp.bin")
    torch.save({"model": net.state_dict(), "config": net.config}, run_dir / "opp.pt")


if __name__ == "__main__":
    main()
