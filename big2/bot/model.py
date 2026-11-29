"""Policy/value network mirrored by `big2-bot/src/nn.rs` for CPU inference."""

from __future__ import annotations

import json
import struct
import subprocess
from functools import cache
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
BOT_BIN = ROOT / "big2-bot" / "target" / "release"


@cache
def feature_spec() -> dict:
    out = subprocess.run([str(BOT_BIN / "spec")], check=True, capture_output=True, text=True).stdout
    return json.loads(out)


class Net(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, hidden: int = 512, depth: int = 3, joint: int = 256,
                 head: tuple[int, ...] = (128,), ext: bool = False, opp: bool = False):
        super().__init__()
        self.config = dict(hidden=hidden, depth=depth, joint=joint, head=list(head), ext=ext, opp=opp)
        self.tower = nn.ModuleList([nn.Linear(state_dim if i == 0 else hidden, hidden) for i in range(depth)])
        self.value = nn.Linear(hidden, 1)
        self.ph = nn.Linear(hidden, joint)
        self.pa = nn.Linear(action_dim, joint, bias=False)
        dims = [joint, *head, 1]
        self.head = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)])
        spec = feature_spec()
        key = "ext" if ext else ("opp" if opp else None)
        assert spec[f"{key}_state_dim" if key else "state_dim"] == state_dim and spec["action_dim"] == action_dim
        scale = spec[f"{key}_scale" if key else "state_scale"]
        self.register_buffer("state_scale", torch.tensor(scale, dtype=torch.float32))
        self.register_buffer("action_scale", torch.tensor(spec["action_scale"], dtype=torch.float32))

    def trunk(self, states_u8: torch.Tensor) -> torch.Tensor:
        h = states_u8.float() * self.state_scale
        for layer in self.tower:
            h = F.relu(layer(h))
        return h

    def forward(self, states_u8: torch.Tensor, cands_u8: torch.Tensor, owner: torch.Tensor):
        """Return (value[B], logits[M]); owner[M] maps each candidate to its state row."""
        h = self.trunk(states_u8)
        v = self.value(h).squeeze(-1)
        z = F.relu(self.ph(h)[owner] + self.pa(cands_u8.float() * self.action_scale))
        for layer in self.head[:-1]:
            z = F.relu(layer(z))
        return v, self.head[-1](z).squeeze(-1)


def make_net(ext: bool = False, opp: bool = False, **kw) -> Net:
    spec = feature_spec()
    sd = spec["ext_state_dim"] if ext else (spec["opp_state_dim"] if opp else spec["state_dim"])
    return Net(sd, spec["action_dim"], ext=ext, opp=opp, **kw)


def load_state_padded(net: Net, state: dict) -> None:
    """Load weights; if the first layer has fewer inputs (older feature layout), pad new inputs with zeros."""
    w = state.get("tower.0.weight")
    tgt = net.tower[0].weight
    if w is not None and w.shape[1] < tgt.shape[1]:
        pad = torch.zeros(w.shape[0], tgt.shape[1] - w.shape[1], dtype=w.dtype)
        state = dict(state)
        state["tower.0.weight"] = torch.cat([w, pad], dim=1)
    state = {k: v for k, v in state.items() if not k.endswith("_scale")}
    missing, unexpected = net.load_state_dict(state, strict=False)
    assert not unexpected and all(k.endswith("_scale") for k in missing), (missing, unexpected)


def export_weights(net: Net, path: str | Path) -> None:
    """Write the B2NN format read by `Model::load` (atomic rename)."""
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    tensors = [(k, v.detach().float().cpu().contiguous().numpy()) for k, v in net.state_dict().items()
               if not k.endswith("_scale")]
    with open(tmp, "wb") as f:
        f.write(b"B2NN")
        f.write(struct.pack("<II", 1, len(tensors)))
        for name, arr in tensors:
            nb = name.encode()
            f.write(struct.pack("<I", len(nb)))
            f.write(nb)
            f.write(struct.pack("<I", arr.ndim))
            f.write(struct.pack(f"<{arr.ndim}I", *arr.shape))
            f.write(arr.astype("<f4").tobytes())
    tmp.replace(path)


def segment_log_softmax(logits: torch.Tensor, owner: torch.Tensor, n: int) -> torch.Tensor:
    mx = torch.full((n,), -1e30, device=logits.device, dtype=logits.dtype)
    mx = mx.scatter_reduce(0, owner, logits.detach(), reduce="amax", include_self=True)
    shifted = logits - mx[owner]
    den = torch.zeros(n, device=logits.device, dtype=logits.dtype).index_add_(0, owner, shifted.exp())
    return shifted - den.log()[owner]


def load_npy_dir(d: str | Path) -> dict[str, np.ndarray]:
    d = Path(d)
    return {p.stem: np.load(p) for p in d.glob("*.npy")}
