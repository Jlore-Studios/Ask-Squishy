"""Two savings, measured before they are used: (1) choosing the next word-piece from a rough look at all and an exact
look at the best few, (2) leaving out the empty thinking block before an answer."""
import sys, json, re, os
s = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "skip.py"), encoding="utf8").read(); exec(compile(s[:s.index("base = None")], "skip.py", "exec"))
exact = lambda x: (rounded(x)[0] * rounded(x)[1]).reshape(x.shape)
H = []
def head(x): H.append(x.clone()); return (exact(x).half() @ E.T).float()
net.mm = lambda n, x: (exact(x).half() @ W[n].T).float(); net.head = head
o = run(); say("read"); X = torch.cat(H)
# the same positions run() kept
T = max(len(q) for q, _ in seqs); rows = []; at = 0
for i in range(T - 1):
    want = [j for j, (q, p) in enumerate(seqs) if p - 1 <= i < len(q) - 1]
    if want: rows += [(at + j) for j in want]; at += len(seqs)
X = X[rows]; full = (exact(X).half() @ E.T).float(); p = full.log_softmax(-1)
for limit in (10, 14, 18, 24):
    q, k = rounded(X); keep = q.abs() > limit; rough = ((q * keep * k).reshape(X.shape).half() @ E.T).float()
    for n in (32, 64, 128):
        c = rough.topk(n, -1).indices; mass = p.exp().gather(1, c).sum(-1); first = (c == full.argmax(-1, keepdim=True)).any(-1)
        print(f"  inputs above {limit}: {keep.float().mean()*100:3.0f}% of the work, best {n:3}: holds the true first choice {first.float().mean()*100:6.2f}%, {mass.mean()*100:6.2f}% of all chances, worst {mass.min()*100:5.1f}%", flush=True)
think = {man["special"]["think"], man["special"]["think_end"]}; nn = where[[i for i in range(len(full_ids)) if False][0]] if False else None
old = seqs; new = []
for q, b in old:
    a = max(i for i in range(b) if q[i] in think) - 2; assert q[a] == man["special"]["think"], q[a:a + 5]
    new.append((q[:a] + q[a + 4:], b - 4))
seqs = new; H.clear(); o2 = run()
def order(ss): # run() gives answers one after the other, so the two line up
    return [None] * sum(len(q) - b for q, b in ss)
same = sum(int(a.argmax() == b.argmax()) for a, b in zip(o, o2)); kl = sum((a.float().exp() * (a.float() - b.float())).sum().item() for a, b in zip(o, o2))
say(f"without the thinking block: same first choice {same/len(o)*100:.1f}%, KL {kl/len(o):.4f} over {len(o)} pieces")
