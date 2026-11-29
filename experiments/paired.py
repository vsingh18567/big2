"""Paired comparison of two eval dumps (same deals/seeds): python3 experiments/paired.py A.csv B.csv"""
import sys, math
def load(p):
    d = {}
    for line in open(p):
        i, s, w, r = line.strip().split(",")
        d[(int(i), int(s))] = (int(w), float(r))
    return d
a, b = load(sys.argv[1]), load(sys.argv[2])
keys = sorted(set(a) & set(b))
dw = [a[k][0] - b[k][0] for k in keys]
n = len(dw); m = sum(dw) / n
sd = math.sqrt(sum((x - m) ** 2 for x in dw) / (n - 1))
wa = sum(a[k][0] for k in keys) / n; wb = sum(b[k][0] for k in keys) / n
print(f"n={n}  A={wa:.4f}  B={wb:.4f}  A-B={m:+.4f} ± {1.96 * sd / math.sqrt(n):.4f} (95%)")
