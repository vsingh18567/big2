"""Distil a teacher network into a (smaller) student on fresh self-play data.

The student matches the teacher's candidate distribution (KL) and value (MSE); used to
build fast rollout policies for search.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import torch
import torch.nn.functional as F

from big2.bot.model import BOT_BIN, ROOT, export_weights, load_npy_dir, make_net, segment_log_softmax
from big2.bot.train import Batch


def load_net(path: str, device: str):
    ck = torch.load(path, map_location="cpu")
    c = ck.get("config", {})
    net = make_net(hidden=c.get("hidden", 512), depth=c.get("depth", 3), joint=c.get("joint", 256),
                   head=tuple(c.get("head", [128])))
    net.load_state_dict(ck["model"])
    return net.to(device)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--teacher", required=True, help=".pt checkpoint")
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--joint", type=int, default=128)
    p.add_argument("--head", default="64")
    p.add_argument("--iters", type=int, default=60)
    p.add_argument("--games", type=int, default=8000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--device", default="mps")
    a = p.parse_args()
    run_dir = ROOT / "experiments" / "runs" / a.run
    run_dir.mkdir(parents=True, exist_ok=True)
    teacher = load_net(a.teacher, a.device).eval()
    tbin = run_dir / "teacher.bin"
    export_weights(teacher, tbin)
    student = make_net(hidden=a.hidden, depth=a.depth, joint=a.joint,
                       head=tuple(int(x) for x in a.head.split(",") if x)).to(a.device)
    opt = torch.optim.Adam(student.parameters(), lr=a.lr)
    log = open(run_dir / "metrics.jsonl", "a")
    for it in range(a.iters):
        lr = a.lr * (1 - 0.9 * it / max(1, a.iters - 1))
        for g in opt.param_groups:
            g["lr"] = lr
        subprocess.run([str(BOT_BIN / "selfplay"), "--weights", str(tbin), "--out", str(run_dir / "data"),
                        "--games", str(a.games), "--seed", str(7000 + it), "--pool", "self:1"],
                       check=True, capture_output=True)
        b = Batch(load_npy_dir(run_dir / "data"), a.device)
        perm = torch.randperm(b.n, device=a.device)
        tot = 0.0
        nmb = 0
        for s in range(0, b.n, 8192):
            idx = perm[s:s + 8192]
            st, cd, owner, _ = b.gather(idx)
            with torch.no_grad():
                tv, tl = teacher(st, cd, owner)
                tlp = segment_log_softmax(tl, owner, idx.numel())
            v, lg = student(st, cd, owner)
            lp = segment_log_softmax(lg, owner, idx.numel())
            kl = torch.zeros(idx.numel(), device=a.device).index_add_(0, owner, tlp.exp() * (tlp - lp)).mean()
            loss = kl + 0.5 * F.mse_loss(v, tv)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += kl.item()
            nmb += 1
        row = {"iter": it, "kl": tot / nmb, "lr": lr}
        log.write(json.dumps(row) + "\n")
        log.flush()
        print(row, flush=True)
        export_weights(student, run_dir / "student.bin")
    torch.save({"model": student.state_dict(), "config": student.config}, run_dir / "student.pt")
    out = subprocess.run([str(BOT_BIN / "eval"), "--bot", f"net:{run_dir / 'student.bin'}", "--opp", "smart",
                          "--deals", "500", "--seed", "999"], capture_output=True, text=True).stdout
    print(out)


if __name__ == "__main__":
    main()
