"""Average the weights of several snapshots of one run (stochastic weight averaging). Usage:
    python experiments/swa.py OUT.bin SNAP.pt ..."""
import sys, torch
from big2.bot.model import make_net, export_weights

out, paths = sys.argv[1], sys.argv[2:]
cks = [torch.load(p, map_location="cpu") for p in paths]
c = dict(cks[0]["config"]); c["head"] = tuple(c["head"]); net = make_net(**c)
avg = {k: sum(c["model"][k].float() for c in cks) / len(cks) if cks[0]["model"][k].is_floating_point()
       else cks[0]["model"][k] for k in cks[0]["model"]}
net.load_state_dict(avg)
export_weights(net, out)
torch.save({"model": net.state_dict(), "config": net.config}, out.replace(".bin", ".pt"))
print("wrote", out, "from", len(paths))
