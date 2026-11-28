"""Expert iteration: distil search results (from `gen_exit`) into the policy/value network.

Policy target per decision: softmax(Q / tau) over the searched candidates (unsearched get
`eps`-weighted prior mass). Value target: mix of final outcome z and the search value.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from big2.bot.model import BOT_BIN, ROOT, export_weights, load_npy_dir, make_net, segment_log_softmax


def load_dirs(dirs: list[str]) -> dict[str, np.ndarray]:
    parts = [load_npy_dir(d) for d in dirs]
    out = {}
    cand_off = 0
    game_off = 0
    starts, games = [], []
    for p in parts:
        starts.append(p["cand_start"].astype(np.int64) + cand_off)
        games.append(p["game"].astype(np.int64) + game_off)
        cand_off += len(p["q"])
        game_off += int(p["game"].max()) + 1 if len(p["game"]) else 0
    for k in parts[0]:
        if k in ("cand_start", "game"):
            continue
        out[k] = np.concatenate([p[k] for p in parts])
    out["cand_start"] = np.concatenate(starts)
    out["game"] = np.concatenate(games)
    return out


def build_targets(d: dict[str, np.ndarray], tau: float, eps: float) -> np.ndarray:
    q = d["q"].astype(np.float64)
    prior = d["prior"].astype(np.float64)
    target = np.zeros_like(q)
    for s, c in zip(d["cand_start"], d["cand_count"]):
        qs = q[s:s + c]
        m = np.isfinite(qs)
        t = np.zeros(c)
        z = qs[m] / tau
        z = np.exp(z - z.max())
        t[m] = z / z.sum()
        if eps > 0:
            t = (1 - eps) * t + eps * prior[s:s + c]
        target[s:s + c] = t
    return target.astype(np.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--init", required=True, help="torch .pt checkpoint (model state)")
    p.add_argument("--data", nargs="+", required=True)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--minibatch", type=int, default=4096)
    p.add_argument("--tau", type=float, default=0.05)
    p.add_argument("--eps", type=float, default=0.0)
    p.add_argument("--vf", type=float, default=0.5)
    p.add_argument("--value-mix", type=float, default=0.5, help="weight of search value vs outcome in value target")
    p.add_argument("--device", default="mps")
    p.add_argument("--eval-deals", type=int, default=500)
    a = p.parse_args()
    run_dir = ROOT / "experiments" / "runs" / a.run
    run_dir.mkdir(parents=True, exist_ok=True)
    ck = torch.load(a.init, map_location="cpu")
    cfg = ck.get("config", {})
    net = make_net(hidden=cfg.get("hidden", 512), depth=cfg.get("depth", 3), joint=cfg.get("joint", 256),
                   head=tuple(cfg.get("head", [128])))
    net.load_state_dict(ck["model"])
    net.to(a.device)
    d = load_dirs(a.data)
    target = build_targets(d, a.tau, a.eps)
    qbest = np.nan_to_num(d["qbest"], nan=0.0)
    vt = (1 - a.value_mix) * d["z"] + a.value_mix * qbest
    n = len(d["chosen"])
    games = d["game"]
    rng = np.random.default_rng(0)
    ug = np.unique(games)
    val_games = set(rng.choice(ug, size=max(1, len(ug) // 20), replace=False).tolist())
    is_val = np.array([g in val_games for g in games])
    tr_idx, va_idx = np.flatnonzero(~is_val), np.flatnonzero(is_val)
    dev = a.device
    T = lambda x, dt: torch.from_numpy(np.ascontiguousarray(x)).to(dev, dt)  # noqa: E731
    states, cands = T(d["states"], torch.uint8), T(d["cands"], torch.uint8)
    cstart, ccount = T(d["cand_start"], torch.long), T(d["cand_count"].astype(np.int64), torch.long)
    tgt, vtt = T(target, torch.float32), T(vt, torch.float32)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr, eps=1e-5)

    def gather(idx):
        cnt = ccount[idx]
        offs = torch.cumsum(cnt, 0) - cnt
        owner = torch.repeat_interleave(torch.arange(idx.numel(), device=dev), cnt)
        cidx = cstart[idx][owner] + torch.arange(owner.numel(), device=dev) - offs[owner]
        return owner, cidx, offs

    def run(idx, train: bool):
        owner, cidx, offs = gather(idx)
        v, logits = net(states[idx], cands[cidx], owner)
        lp = segment_log_softmax(logits, owner, idx.numel())
        t = tgt[cidx]
        ce = -torch.zeros(idx.numel(), device=dev).index_add_(0, owner, t * lp).mean()
        vl = F.mse_loss(v, vtt[idx])
        # agreement of argmax policy with argmax target
        with torch.no_grad():
            big = torch.full((idx.numel(),), -1e30, device=dev)
            am_p = big.scatter_reduce(0, owner, logits, reduce="amax")
            am_t = torch.full((idx.numel(),), -1.0, device=dev).scatter_reduce(0, owner, t, reduce="amax")
            hit_p = (logits >= am_p[owner]) & (t >= am_t[owner])
            agree = torch.zeros(idx.numel(), device=dev).index_add_(0, owner, hit_p.float()).clamp(max=1).mean()
        if train:
            loss = ce + a.vf * vl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        return ce.item(), vl.item(), agree.item()

    def validate():
        net.eval()
        with torch.no_grad():
            res = np.array([run(T(va_idx[s:s + 8192], torch.long), False) for s in range(0, len(va_idx), 8192)])
        net.train()
        return res.mean(0)

    log = open(run_dir / "metrics.jsonl", "a")
    print(f"decisions {n} train {len(tr_idx)} val {len(va_idx)} | init val ce/vl/agree {validate()}", flush=True)
    for ep in range(a.epochs):
        t0 = time.time()
        perm = rng.permutation(tr_idx)
        tr = np.array([run(T(perm[s:s + a.minibatch], torch.long), True) for s in range(0, len(perm), a.minibatch)])
        va = validate()
        row = {"epoch": ep, "train": tr.mean(0).tolist(), "val": va.tolist(), "t": time.time() - t0}
        log.write(json.dumps(row) + "\n")
        log.flush()
        print(row, flush=True)
    export_weights(net, run_dir / "net.bin")
    torch.save({"model": net.state_dict(), "config": net.config}, run_dir / "net.pt")
    if a.eval_deals:
        out = subprocess.run([str(BOT_BIN / "eval"), "--bot", f"net:{run_dir / 'net.bin'}", "--opp", "smart,greedy,random",
                              "--deals", str(a.eval_deals), "--seed", "999"], capture_output=True, text=True).stdout
        print(out)


if __name__ == "__main__":
    main()
