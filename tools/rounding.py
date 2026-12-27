"""Does the rounding of the fast loop (Columns.luau, 0.35 to 0.45% of each result, tests/kernel.luau) make the answers
worse? Teacher forced on the original model's own answers: how often is its next piece the first choice, with the exact
sums and with random errors of that size? rounding.py ERROR..."""
import os, sys
s = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "skip.py"), encoding="utf8").read(); exec(compile(s[:s.index("base = None")], "skip.py", "exec"))
exact, head, SIZE = (lambda n, x: (qact(x, 63, 32).half() @ W[n].T).float()), (lambda x: (qact(x, 63, 32).half() @ E.T).float()), 0
def off(y): return y + torch.randn_like(y) * y.pow(2).mean(-1, keepdim=True).sqrt() * SIZE if SIZE else y
net.mm = lambda n, x: off(exact(n, x)); net.head = lambda x: off(head(x))
want = [t for q, p in seqs for t in q[p:]] # in the order run() gives its scores
base = None
for a in sys.argv[1:]:
    SIZE = float(a); torch.manual_seed(int(float(a) * 1e7)); o = [int(x.float().argmax()) for x in run()]; base = base or o
    say(f"error {SIZE*100:.2f}%: the original's piece is first {sum(x == y for x, y in zip(o, want))/len(o)*100:.1f}% of {len(o)}, same as without error {sum(x == y for x, y in zip(o, base))/len(o)*100:.1f}%")
