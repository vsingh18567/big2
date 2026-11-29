"""Function-preserving Net2Net widening/deepening of a policy checkpoint. Usage:
    python experiments/widen.py IN.pt OUT.pt --hidden 1024 --depth 4 --joint 512 --head 256 [--noise 0.01]
Widened units copy a random existing unit (incoming weights duplicated, outgoing weights split among copies);
extra tower layers are identity maps (exact after ReLU since inputs are non-negative)."""
import argparse, torch
from big2.bot.model import make_net, export_weights

p = argparse.ArgumentParser()
p.add_argument("inp"); p.add_argument("out")
p.add_argument("--hidden", type=int, default=1024); p.add_argument("--depth", type=int, default=4)
p.add_argument("--joint", type=int, default=512); p.add_argument("--head", type=int, default=256)
p.add_argument("--noise", type=float, default=0.01); p.add_argument("--seed", type=int, default=0)
a = p.parse_args()
g = torch.Generator().manual_seed(a.seed)
ck = torch.load(a.inp, map_location="cpu"); c = dict(ck["config"])
src = make_net(ext=c["ext"], opp=c["opp"], hidden=c["hidden"], depth=c["depth"], joint=c["joint"], head=tuple(c["head"]))
src.load_state_dict(ck["model"])
assert len(c["head"]) == 1
dst = make_net(ext=c["ext"], opp=c["opp"], hidden=a.hidden, depth=a.depth, joint=a.joint, head=(a.head,))

def mapping(n_old, n_new):
    m = torch.cat([torch.arange(n_old), torch.randint(0, n_old, (n_new - n_old,), generator=g)])
    cnt = torch.bincount(m, minlength=n_old).float()
    return m, cnt

def noisy(t):
    return t + a.noise * t.abs().mean() * torch.randn(t.shape, generator=g)

with torch.no_grad():
    h_old, h_new = c["hidden"], a.hidden
    mh, ch = mapping(h_old, h_new)
    prev_m, prev_c = None, None
    for i in range(a.depth):
        L = dst.tower[i]
        if i < c["depth"]:
            S = src.tower[i]
            W = S.weight[mh]                       # rows: new units
            if prev_m is not None:
                W = W[:, prev_m] / prev_c[prev_m]  # split incoming from duplicated inputs
            L.weight.copy_(noisy(W)); L.bias.copy_(S.bias[mh])
        else:                                      # identity layer over the widened hidden
            L.weight.copy_(torch.eye(h_new)); L.bias.zero_()
            if prev_m is None:
                raise SystemExit("unexpected")
        prev_m, prev_c = (mh, ch) if i < c["depth"] else (torch.arange(h_new), torch.ones(h_new))
    # inputs to heads are the widened hidden: map through (mh, ch) unless identity layers already did
    inm, inc = mh, ch
    dst.value.weight.copy_(src.value.weight[:, inm] / inc[inm]); dst.value.bias.copy_(src.value.bias)
    mj, cj = mapping(c["joint"], a.joint)
    dst.ph.weight.copy_(noisy(src.ph.weight[mj][:, inm] / inc[inm])); dst.ph.bias.copy_(src.ph.bias[mj])
    dst.pa.weight.copy_(src.pa.weight[mj])
    mk, ck2 = mapping(c["head"][0], a.head)
    dst.head[0].weight.copy_(noisy(src.head[0].weight[mk][:, mj] / cj[mj])); dst.head[0].bias.copy_(src.head[0].bias[mk])
    dst.head[1].weight.copy_(src.head[1].weight[:, mk] / ck2[mk]); dst.head[1].bias.copy_(src.head[1].bias)

# check function preservation on random-ish inputs
x = torch.randint(0, 3, (64, src.state_scale.numel()), dtype=torch.uint8)
cd = torch.randint(0, 2, (256, src.action_scale.numel()), dtype=torch.uint8)
own = torch.randint(0, 64, (256,))
v0, l0 = src(x, cd, own); v1, l1 = dst(x, cd, own)
print("max |dv|", (v0 - v1).abs().max().item(), "max |dlogit|", (l0 - l1).abs().max().item(),
      "logit scale", l0.abs().mean().item())
torch.save({"model": dst.state_dict(), "config": dst.config}, a.out)
export_weights(dst, a.out.replace(".pt", ".bin"))
