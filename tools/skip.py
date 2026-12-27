"""How many inputs can be left out before the answers change? Teacher forced on the original's own answers,
with the exported weights. skip.py LIMIT... : inputs whose rounded size is at most LIMIT (of 63) are left out."""
import sys, json, re, os
s = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fast.py"), encoding="utf8").read()
exec(compile(s, "fast.py", "exec"))
R = json.load(open(ROOT + "/build/ref/reference.json")); full_ids = json.load(open(ROOT + "/build/model/ids.json"))
seqs = []
for r in R:
    q = [where.get(i, -1) for i in r["ids"]]
    if -1 not in q: seqs.append((q, len(r["prompt"])))
say(len(seqs), "answers", sum(len(a) - b for a, b in seqs), "pieces")
KIND = lambda n: n.split(".", 2)[2] if n.startswith("layers") else "head"
seen = {}; size = {}; LIM = {}
def rounded(x):
    v = x.reshape(*x.shape[:-1], x.shape[-1] // 32, 32); k = v.abs().amax(-1, keepdim=True).clamp_min(1e-9) / 63; return (v / k).round(), k
def cut(n, x):
    q, k = rounded(x); t = LIM.get(KIND(n), LIM.get("*", 0)); keep = q.abs() > t
    a = seen.setdefault(KIND(n), [0, 0]); a[0] += keep.sum().item(); a[1] += keep.numel(); size[n] = W[n].shape if n != "embed_tokens.weight" else E.shape
    return ((q * keep) * k).reshape(x.shape)
net.mm = lambda n, x: (cut(n, x).half() @ W[n].T).float(); net.head = lambda x: (cut("embed_tokens.weight", x).half() @ E.T).float()
def run():
    out = [[] for _ in seqs]; T = max(len(q) for q, _ in seqs); net.start(len(seqs))
    for i in range(T - 1):
        want = [j for j, (q, p) in enumerate(seqs) if p - 1 <= i < len(q) - 1]
        l = net.step(torch.tensor([q[min(i, len(q) - 1)] for q, _ in seqs]), len(want) > 0)
        for j in want: out[j].append(l[j].log_softmax(-1).half().cpu())
    return sum(out, [])
def cost(): # share of the work that is left
    a = b = 0
    for n, sh in size.items():
        w = sh[0] * sh[1]; k = seen[KIND(n)]; a += w * k[0] / k[1]; b += w
    return a / b
base = None
for a in sys.argv[1:]:
    LIM.clear(); LIM.update({k: float(v) for k, v in (p.split("=") for p in a.split(","))} if "=" in a else {"*": float(a)})
    seen.clear(); o = run()
    if base is None: base = o
    same = kl = 0
    for x, y in zip(o, base):
        x, y = x.float().cuda(), y.float().cuda(); same += int(x.argmax() == y.argmax()); kl += (y.exp() * (y - x)).sum().item()
    say(f"{a:40} work left {cost()*100:5.1f}%  same first choice {same/len(o)*100:5.1f}%  KL {kl/len(o):.4f}", {k: round(v[0] / v[1], 2) for k, v in seen.items()})
