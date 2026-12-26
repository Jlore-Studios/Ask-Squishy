"""The exported model on the graphics card: reads a prompt in one pass, then writes many answers side by side."""
import torch, json, time, sys, numpy as np
from common import *; from step import Net, F; from quant import qact
t0 = time.time(); say = lambda *a: print(f"[{time.time()-t0:5.1f}s]", *a, flush=True)
man = json.load(open(ROOT + "/build/model/squishy.json")); raw = np.memmap(ROOT + "/build/model/squishy.bin", np.uint8, "r"); ids = json.load(open(ROOT + "/build/model/ids.json"))
torch.set_grad_enabled(False); dev = "cuda"; W = {}
for k, t in man["floats"].items():
    W[k] = torch.from_numpy(np.frombuffer(raw[t["offset"]:t["offset"] + t["count"] * 4].tobytes(), "<f4").copy()).to(dev)
    if k.endswith("conv1d.weight"): W[k] = W[k].view(6144, 1, 4)
    if "in_proj_a" in k or "in_proj_b" in k: W[k] = W[k].view(16, 1024)
for k, t in man["tensors"].items():
    B, C = t["blocks"], t["cols"]; b = torch.from_numpy(raw[t["offset"]:t["offset"] + B * C * 9].copy()).to(dev).view(B, C, 9).to(torch.int64)
    lo = sum(b[..., i] << (8 * i) for i in range(6)) + ((b[..., 6] & 63) << 48); hi = (b[..., 6] >> 6) + (b[..., 7] << 2) + (b[..., 8] << 10)
    t18 = torch.stack([lo & 262143, (lo >> 18) & 262143, lo >> 36, hi], 1); q = (torch.stack([t18 % 64, t18 // 64 % 64, t18 // 4096], 2).view(B, 12, C) - 32).to(torch.int8)
    s = torch.from_numpy(np.frombuffer(raw[t["scales"]:t["scales"] + B * C // 32 * 24].tobytes(), "<u2").astype("f4")).to(dev).view(B, C // 32, 12).transpose(1, 2) * t["unit"]
    W[k] = (q.view(B, 12, C // 32, 32) * s[..., None]).view(B * 12, C)[:t["rows"]].half(); del b, t18, q, lo, hi
E = W["embed_tokens.weight"]; torch.cuda.empty_cache(); torch.set_default_device(dev)
class Emb:
    def __getitem__(s, i): return E[i].float()
W["embed_tokens.weight"] = Emb()
class Quick(Net):
    """Net with one roomy block for keys and values instead of a list that is stacked every step."""
    def full(s, i, x):
        p, B = f"layers.{i}.self_attn.", x.shape[0]
        if isinstance(s.K[i], list):
            for M in (s.K, s.V): b = torch.zeros(B, 2, 1024, 256); b[:, :, :s.pos] = torch.stack(M[i], 2) if M[i] else 0; M[i] = b
        qg = s.mm(p + "q_proj.weight", x).view(B, 8, 512); q = s.rope(s.rms(qg[..., :256], W[p + "q_norm.weight"]))
        s.K[i][:, :, s.pos] = s.rope(s.rms(s.mm(p + "k_proj.weight", x).view(B, 2, 256), W[p + "k_norm.weight"])); s.V[i][:, :, s.pos] = s.mm(p + "v_proj.weight", x).view(B, 2, 256)
        n = s.pos + 1; q = q.view(B, 2, 4, 256); a = torch.softmax(q @ s.K[i][:, :, :n].transpose(2, 3) / 16, -1)
        return s.mm(p + "o_proj.weight", ((a @ s.V[i][:, :, :n]).view(B, 8, 256) * torch.sigmoid(qg[..., 256:])).reshape(B, 2048))
net = Quick(W, lambda n, x: (qact(x, 63, 32).half() @ W[n].T).float(), lambda x: (qact(x, 63, 32).half() @ E.T).float()); net.inv = net.inv.to(dev)
from tokenizers import Tokenizer
full = Tokenizer.from_file(MODEL + "/tokenizer.json"); where = {t: i for i, t in enumerate(ids)}
dec = lambda l: full.decode([ids[i] for i in l], skip_special_tokens=True)
def enc(t): return [where.get(x, -1) for x in full.encode(t, add_special_tokens=False).ids]
def talk(system, shots=(), q=None):
    t = f"<|im_start|>system\n{system}<|im_end|>\n" + "".join(f"<|im_start|>user\n{u}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n{c}<|im_end|>\n" for u, c in shots)
    if q is not None: t += f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    r = enc(t); assert -1 not in r, ("not in the word list:", [full.id_to_token(x) for x in full.encode(t).ids if x not in where]); return r
def read(prompt):
    """Fills net's memory with one prompt and returns the last scores."""
    s, mm = net, net.mm; x = E[torch.tensor(prompt)].float(); T = len(prompt); s.start(1)
    for i in range(24):
        h = s.rms(x, W[f"layers.{i}.input_layernorm.weight"])
        if i % 4 != 3:
            p = f"layers.{i}.linear_attn."; m = mm(p + "in_proj_qkv.weight", h); z = mm(p + "in_proj_z.weight", h).view(T, 16, 128)
            b = torch.sigmoid(h @ W[p + "in_proj_b.weight"].T); g = torch.exp(-W[p + "A_log"].exp() * F.softplus(h @ W[p + "in_proj_a.weight"].T + W[p + "dt_bias"]))
            pad = F.pad(m, (0, 0, 3, 0)); s.C[i] = pad[T:T + 3].T[None].clone(); w = W[p + "conv1d.weight"][:, 0]
            m = F.silu(sum(pad[j:T + j] * w[:, j] for j in range(4))); q, k, v = [t.view(T, 16, 128) for t in m.split(2048, -1)]
            q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6) / 128 ** .5; k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
            S = torch.zeros(16, 128, 128); out = []; q, k, v, b, g = q[:, :, None], k[:, :, None], v[:, :, None], b[..., None, None], g[..., None, None]
            for t in range(T):
                S = S * g[t]; d = (v[t] - torch.bmm(k[t], S)) * b[t]; S = torch.baddbmm(S, k[t].transpose(1, 2), d); out.append(torch.bmm(q[t], S))
            s.S[i] = S[None]; o = torch.stack(out)[:, :, 0]; o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + 1e-6) * W[p + "norm.weight"] * F.silu(z)
            x = x + mm(p + "out_proj.weight", o.reshape(T, 2048))
        else:
            p = f"layers.{i}.self_attn."; qg = mm(p + "q_proj.weight", h).view(T, 8, 512); f = torch.arange(T)[:, None, None] * s.inv; c, n = f.cos(), f.sin()
            rot = lambda y: torch.cat([y[..., :32] * c - y[..., 32:64] * n, y[..., 32:64] * c + y[..., :32] * n, y[..., 64:]], -1)
            q = rot(s.rms(qg[..., :256], W[p + "q_norm.weight"])); k = rot(s.rms(mm(p + "k_proj.weight", h).view(T, 2, 256), W[p + "k_norm.weight"])); v = mm(p + "v_proj.weight", h).view(T, 2, 256)
            s.K[i], s.V[i] = [y[None] for y in k], [y[None] for y in v]
            o = F.scaled_dot_product_attention(q.transpose(0, 1), k.transpose(0, 1).repeat_interleave(4, 0), v.transpose(0, 1).repeat_interleave(4, 0), is_causal=True).transpose(0, 1) * torch.sigmoid(qg[..., 256:])
            x = x + mm(p + "o_proj.weight", o.reshape(T, 2048))
        h = s.rms(x, W[f"layers.{i}.post_attention_layernorm.weight"]); p = f"layers.{i}.mlp."
        x = x + mm(p + "down_proj.weight", F.silu(mm(p + "gate_proj.weight", h)) * mm(p + "up_proj.weight", h))
    s.pos = T; return s.head(s.rms(x[-1:], W["norm.weight"]))
def spread(B):
    ex = lambda v: v.expand(B, *v.shape[1:]).clone()
    net.S = {k: ex(v) for k, v in net.S.items()}; net.C = {k: ex(v) for k, v in net.C.items()}
    net.K = {k: [ex(x) for x in v] for k, v in net.K.items()}; net.V = {k: [ex(x) for x in v] for k, v in net.V.items()}
def write(shared, ends, limit, pick=None):
    """Reads `shared` once, then finishes every ending in `ends`. Returns [(pieces, ended)]."""
    read(shared); torch.cuda.synchronize(); say("read", len(shared), "pieces"); B = len(ends); spread(B); seq = [list(e) for e in ends]; done = [False] * B; stop = {man["special"]["im_end"], man["special"]["end_of_text"]}; i = 0
    while not all(done):
        l = net.step(torch.tensor([max(q[i], 0) for q in seq])); p = l.argmax(-1).tolist() if pick is None else pick(l, [q[len(e):] for q, e in zip(seq, ends)])
        for b in range(B):
            if i + 1 >= len(seq[b]):
                if done[b]: seq[b].append(-1); continue
                if p[b] in stop: done[b] = True; seq[b].append(-2); continue
                seq[b].append(p[b])
                if len(seq[b]) - len(ends[b]) >= limit: done[b] = True
        i += 1
    return [([t for t in q[len(e):] if t >= 0], -2 in q) for q, e in zip(seq, ends)]
