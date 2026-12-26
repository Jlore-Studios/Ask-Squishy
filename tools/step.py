"""Compact Qwen3.5 text model, one token at a time for a batch. Same algorithm the Luau port uses."""
import torch, json, os
from safetensors import safe_open
from common import MODEL
F = torch.nn.functional
def load_weights(dtype=torch.float32):
    W, pre = {}, "model.language_model."
    with safe_open(os.path.join(MODEL, "model.safetensors-00001-of-00001.safetensors"), "pt") as f:
        for k in f.keys():
            if k.startswith(pre): W[k[len(pre):]] = f.get_tensor(k).to(dtype)
    return W
class Net:
    def __init__(s, W, matmul=None, head=None):
        s.W, s.L = W, 24
        s.mm = matmul or (lambda name, x: x @ W[name].T)
        s.head = head or (lambda x: x @ W["embed_tokens.weight"].T)
        s.inv = 1.0 / (1e7 ** (torch.arange(0, 64, 2).float() / 64))
    def start(s, B):
        s.pos = 0
        s.S = {i: torch.zeros(B, 16, 128, 128) for i in range(s.L) if i % 4 != 3}
        s.C = {i: torch.zeros(B, 6144, 3) for i in s.S}
        s.K = {i: [] for i in range(s.L) if i % 4 == 3}; s.V = {i: [] for i in s.K}
    def rms(s, x, w): return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * (1 + w)
    def linear(s, i, x):
        W, p, B = s.W, f"layers.{i}.linear_attn.", x.shape[0]
        m = s.mm(p + "in_proj_qkv.weight", x); z = s.mm(p + "in_proj_z.weight", x).view(B, 16, 128)
        b = torch.sigmoid(x @ W[p + "in_proj_b.weight"].T); a = x @ W[p + "in_proj_a.weight"].T
        h = torch.cat([s.C[i], m[..., None]], -1); s.C[i] = h[..., 1:]
        m = F.silu((h * W[p + "conv1d.weight"][:, 0]).sum(-1))
        q, k, v = [t.view(B, 16, 128) for t in m.split(2048, -1)]
        q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6) / 128 ** .5
        k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
        g = torch.exp(-W[p + "A_log"].exp() * F.softplus(a + W[p + "dt_bias"]))
        S = s.S[i] * g[..., None, None]
        d = (v - torch.einsum("bhk,bhkv->bhv", k, S)) * b[..., None]
        S = S + k[..., None] * d[..., None, :]; s.S[i] = S
        o = torch.einsum("bhk,bhkv->bhv", q, S)
        o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + 1e-6) * W[p + "norm.weight"] * F.silu(z)
        return s.mm(p + "out_proj.weight", o.reshape(B, 2048))
    def rope(s, x):
        f = s.pos * s.inv; c, n = f.cos(), f.sin(); a, b = x[..., :32], x[..., 32:64]
        return torch.cat([a * c - b * n, b * c + a * n, x[..., 64:]], -1)
    def full(s, i, x):
        W, p, B = s.W, f"layers.{i}.self_attn.", x.shape[0]
        qg = s.mm(p + "q_proj.weight", x).view(B, 8, 512); q, gate = qg[..., :256], qg[..., 256:]
        q = s.rope(s.rms(q, W[p + "q_norm.weight"]))
        k = s.rope(s.rms(s.mm(p + "k_proj.weight", x).view(B, 2, 256), W[p + "k_norm.weight"]))
        v = s.mm(p + "v_proj.weight", x).view(B, 2, 256)
        s.K[i].append(k); s.V[i].append(v)
        K = torch.stack(s.K[i], 2).repeat_interleave(4, 1); V = torch.stack(s.V[i], 2).repeat_interleave(4, 1)
        att = torch.softmax(torch.einsum("bhd,bhtd->bht", q, K) / 16, -1)
        o = torch.einsum("bht,bhtd->bhd", att, V) * torch.sigmoid(gate)
        return s.mm(p + "o_proj.weight", o.reshape(B, 2048))
    def step(s, ids, logits=True):
        W = s.W; x = W["embed_tokens.weight"][ids].clone()
        for i in range(s.L):
            h = s.rms(x, W[f"layers.{i}.input_layernorm.weight"])
            x = x + (s.linear(i, h) if i % 4 != 3 else s.full(i, h))
            h = s.rms(x, W[f"layers.{i}.post_attention_layernorm.weight"]); p = f"layers.{i}.mlp."
            x = x + s.mm(p + "down_proj.weight", F.silu(s.mm(p + "gate_proj.weight", h)) * s.mm(p + "up_proj.weight", h))
            if getattr(s, 'trace', None) is not None: s.trace.append(x[0].clone())
        s.pos += 1; s.last = s.rms(x, W["norm.weight"])
        return s.head(s.last) if logits else None
def generate(net, prompts, limits, stop=(248046, 248044), keep=None):
    """Greedy; every sequence starts at position 0, so no padding is needed."""
    seqs = [list(p) for p in prompts]; done = [False] * len(seqs); net.start(len(seqs)); t = 0
    while not all(done):
        ids = torch.tensor([s[t] if t < len(s) else stop[0] for s in seqs])
        lg = net.step(ids)
        if keep is not None: keep.append(lg.clone())
        for i, s in enumerate(seqs):
            if not done[i] and t + 1 >= len(s):
                n = int(lg[i].argmax()); s.append(n)
                if n in stop or len(s) - len(prompts[i]) >= limits[i]: done[i] = True
        t += 1
    return seqs
