import torch, json, numpy as np
from common import *; from quant import qact
F = torch.nn.functional; man = json.load(open("build/model/squishy.json")); raw = np.memmap("build/model/squishy.bin", np.uint8, "r"); E = json.load(open("build/ref/expect.json"))
D = torch.float64
def fl(k): t = man["floats"][k]; return torch.from_numpy(np.frombuffer(raw[t["offset"]:t["offset"] + t["count"] * 4].tobytes(), "<f4").copy()).to(D)
def mat(k):
    t = man["tensors"][k]; B, C = t["blocks"], t["cols"]; b = torch.from_numpy(raw[t["offset"]:t["offset"] + B * C * 9].copy()).view(B, C, 9).to(torch.int64)
    lo = sum(b[..., i] << (8 * i) for i in range(6)) + ((b[..., 6] & 63) << 48); hi = (b[..., 6] >> 6) + (b[..., 7] << 2) + (b[..., 8] << 10)
    t18 = torch.stack([lo & 262143, (lo >> 18) & 262143, lo >> 36, hi], 1); q = torch.stack([t18 % 64, t18 // 64 % 64, t18 // 4096], 2).view(B, 12, C) - 32
    s = torch.from_numpy(np.frombuffer(raw[t["scales"]:t["scales"] + B * C // 32 * 24].tobytes(), "<u2").astype("f8")).view(B, C // 32, 12).transpose(1, 2) * t["unit"]
    return (q.view(B, 12, C // 32, 32) * s[..., None]).view(B * 12, C)[:t["rows"]].to(D)
p = "layers.0.linear_attn."; emb, qkv, zz = mat("embed_tokens.weight"), mat(p + "in_proj_qkv.weight"), mat(p + "in_proj_z.weight")
w = fl("layers.0.input_layernorm.weight"); conv = fl(p + "conv1d.weight").view(6144, 4); C = torch.zeros(6144, 3, dtype=D); S = torch.zeros(16, 128, 128, dtype=D); out = []
for t in E["prompt"][:4]:
    x = emb[t]; h = x * torch.rsqrt(x.pow(2).mean() + 1e-6) * (1 + w); m = qkv @ qact(h, 63, 32); z = (zz @ qact(h, 63, 32)).view(16, 128)
    H = torch.cat([C, m[:, None]], 1); C = H[:, 1:]; m = F.silu((H * conv).sum(-1)); q, k, v = m.view(3, 16, 128)
    q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6) / 128 ** .5; k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
    b = torch.sigmoid(fl(p + "in_proj_b.weight").view(16, 1024) @ h); a = fl(p + "in_proj_a.weight").view(16, 1024) @ h
    g = torch.exp(-fl(p + "A_log").exp() * F.softplus(a + fl(p + "dt_bias"))); S = S * g[:, None, None]
    d = (v - torch.einsum("hk,hkv->hv", k, S)) * b[:, None]; S = S + k[..., None] * d[:, None]; o = torch.einsum("hk,hkv->hv", q, S)
    o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + 1e-6) * fl(p + "norm.weight") * F.silu(z); out.append(torch.cat([m, o.reshape(-1)])); print("decay", [f"{v:.3g}" for v in g.tolist()][:16])
torch.stack(out).numpy().astype("<f4").tofile("build/ref/head.bin")
