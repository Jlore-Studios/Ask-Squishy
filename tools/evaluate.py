"""Scores shrunk versions against the original's own answers. Usage: evaluate.py score | answers"""
import torch, json, time, sys
from common import *; from step import *; from quant import *; from quant_keep import *
t0 = time.time(); mode = sys.argv[1]
def say(*a): print(f"[{time.time()-t0:5.1f}s]", *a, flush=True)
W = {k: v.to("cuda") for k, v in load_weights(torch.float16).items()}; W = {k: (v.float() if v.numel() < 3e5 else v) for k, v in W.items()}
torch.set_default_device("cuda"); torch.set_grad_enabled(False); E = W.pop("embed_tokens.weight")
ids, raw = keep_ids(); ids = ids + list(SPECIAL.values()); KEEP = torch.tensor(ids); where = torch.zeros(248320, dtype=torch.long); where[KEEP] = torch.arange(len(ids))
R = json.load(open("build/ref/reference.json")); seqs = [r["ids"] for r in R]; plen = [len(r["prompt"]) for r in R]
have = set(ids); lost = [t for s in seqs for t in s if t not in have]
say("kept", len(ids), "| pieces in the answers not kept:", len(lost), sorted({raw[t].decode("utf8", "replace") for t in lost}))
class Seq(Net):
    """All word-pieces of an answer at once; only the memory runs in order."""
    def __init__(s, mm, head, emb): super().__init__(W, mm, head); s.emb = emb; s.inv = s.inv.cuda()
    def forward(s, M):
        B, T = M.shape; x = s.emb(M)
        for i in range(24):
            h = s.rms(x, W[f"layers.{i}.input_layernorm.weight"])
            x = x + (s.lin(i, h) if i % 4 != 3 else s.att(i, h))
            h = s.rms(x, W[f"layers.{i}.post_attention_layernorm.weight"]); p = f"layers.{i}.mlp."
            x = x + s.mm(p + "down_proj.weight", F.silu(s.mm(p + "gate_proj.weight", h)) * s.mm(p + "up_proj.weight", h))
        return s.rms(x, W["norm.weight"])
    def lin(s, i, x):
        p, (B, T, _) = f"layers.{i}.linear_attn.", x.shape; w = W[p + "conv1d.weight"][:, 0]
        m = F.pad(s.mm(p + "in_proj_qkv.weight", x), (0, 0, 3, 0)); m = F.silu(sum(m[:, j:T + j] * w[:, j] for j in range(4)))
        z = s.mm(p + "in_proj_z.weight", x).view(B, T, 16, 128); b = torch.sigmoid(x @ W[p + "in_proj_b.weight"].T); a = x @ W[p + "in_proj_a.weight"].T
        q, k, v = [t.view(B, T, 16, 128) for t in m.split(2048, -1)]
        q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6) / 128 ** .5; k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
        g = torch.exp(-W[p + "A_log"].exp() * F.softplus(a + W[p + "dt_bias"]))[..., None, None]; S = torch.zeros(B * 16, 128, 128); out = []
        q, k, v = q.reshape(B, T, 16, 128), k, v
        for t in range(T):
            kt = k[:, t].reshape(-1, 1, 128); S = S * g[:, t].reshape(-1, 1, 1)
            d = (v[:, t].reshape(-1, 1, 128) - torch.bmm(kt, S)) * b[:, t].reshape(-1, 1, 1)
            S = torch.baddbmm(S, kt.transpose(1, 2), d); out.append(torch.bmm(q[:, t].reshape(-1, 1, 128), S))
        o = torch.stack(out, 1).view(B, 16, T, 128).transpose(1, 2) if False else torch.stack([o_.view(B, 16, 128) for o_ in out], 1)
        o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + 1e-6) * W[p + "norm.weight"] * F.silu(z)
        return s.mm(p + "out_proj.weight", o.reshape(B, T, 2048))
    def rot(s, x):
        f = torch.arange(x.shape[1])[:, None, None] * s.inv; c, n = f.cos(), f.sin(); a, b = x[..., :32], x[..., 32:64]
        return torch.cat([a * c - b * n, b * c + a * n, x[..., 64:]], -1)
    def att(s, i, x):
        p, (B, T, _) = f"layers.{i}.self_attn.", x.shape; qg = s.mm(p + "q_proj.weight", x).view(B, T, 8, 512)
        q = s.rot(s.rms(qg[..., :256], W[p + "q_norm.weight"])).transpose(1, 2)
        k = s.rot(s.rms(s.mm(p + "k_proj.weight", x).view(B, T, 2, 256), W[p + "k_norm.weight"])).transpose(1, 2).repeat_interleave(4, 1)
        v = s.mm(p + "v_proj.weight", x).view(B, T, 2, 256).transpose(1, 2).repeat_interleave(4, 1)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2) * torch.sigmoid(qg[..., 256:])
        return s.mm(p + "o_proj.weight", o.reshape(B, T, 2048))
def mm(name, x): return (x.half() @ W[name].T).float()
T = max(map(len, seqs)); M = torch.tensor([s + [248046] * (T - len(s)) for s in seqs]); mask = torch.zeros(len(seqs), T, dtype=torch.bool)
for i, s in enumerate(seqs): mask[i, plen[i] - 1:len(s) - 1] = True
want = M.roll(-1, 1)[mask]
TABLES = [k for k in W if k.endswith("_proj.weight") or "in_proj_qkv" in k or "in_proj_z" in k]
EK = E[KEEP]; inp = E[M].float(); logits = lambda h, t: torch.cat([(c.half() @ t.T).float() for c in h.split(64)])
def shrink():
    """Replaces every big table in place, so only one copy is on the card."""
    for k in TABLES: q, s, _ = quant(W[k].float()); W[k] = (q * s).view(W[k].shape).half()
    torch.cuda.empty_cache()
def table(bits): q, s, _ = quant(EK.float(), bits); return (q * s).view(EK.shape).half()
def qmm(name, x): return mm(name, qact(x))
def small(t): return lambda m: torch.where((KEEP[where[m]] == m)[..., None], t[where[m]].float(), inp)
if mode == "score":
    h = Seq(mm, None, lambda m: inp).forward(M)[mask]
    good = torch.cat([(c.half() @ E.T).argmax(-1) for c in h.split(32)]) == want
    say("my version picks the same next piece as the saved answers:", f"{good.float().mean()*100:.1f}% of {len(want)}")
    ref = logits(h, EK).log_softmax(-1); del E; torch.cuda.empty_cache()
    def show(name, f, emb, head):
        l = head(Seq(f, None, emb).forward(M)[mask]).log_softmax(-1); top = ref.exp().amax(-1) > 0.5; same = l.argmax(-1) == ref.argmax(-1)
        say(f"{name:36} same first choice {same.float().mean()*100:5.1f}%, when the original is sure {same[top].float().mean()*100:5.1f}%, KL {(ref.exp() * (ref - l)).sum(-1).mean():.4f}  ({torch.cuda.memory_reserved()/1e9:.2f} GB)")
    show("original, 8-bit inputs only", qmm, lambda m: inp, lambda x: logits(x, EK))
    shrink(); say("shrunk", len(TABLES), "tables")
    show("4-bit layers, original vocabulary", qmm, lambda m: inp, lambda x: logits(x, EK))
    t8 = table(8); show("4-bit layers, 8-bit vocabulary", qmm, small(t8), lambda x: logits(qact(x), t8))
    t4 = table(4); show("all 4-bit", qmm, small(t4), lambda x: logits(qact(x), t4))

if mode == "bits":
    h = Seq(mm, None, lambda m: inp).forward(M)[mask]; ref = logits(h, EK).log_softmax(-1); del E, h; torch.cuda.empty_cache()
    keep = {k: W[k].cpu() for k in TABLES}; sure = ref.exp().amax(-1) > 0.5
    for wt, at, g in [tuple(map(int, a.split(","))) for a in sys.argv[2:]]:
        assert wt * at * g < 65536, "lane would overflow"
        for k in TABLES: q, s, _ = quant(keep[k].cuda().float(), g=g, steps=14, top=wt); W[k] = (q * s).view(q.shape[0], -1).half()
        q, s, _ = quant(EK.float(), g=g, steps=14, top=wt); t = (q * s).view(EK.shape).half(); del q, s
        l = logits(qact(Seq(lambda n, x: mm(n, qact(x, at, g)), None, small(t)).forward(M)[mask], at, g), t).log_softmax(-1); same = l.argmax(-1) == ref.argmax(-1)
        say(f"weights +-{wt:2} inputs +-{at:3} groups of {g}: same first choice {same.float().mean()*100:5.1f}%, when sure {same[sure].float().mean()*100:5.1f}%, KL {(ref.exp() * (ref - l)).sum(-1).mean():.4f}")
