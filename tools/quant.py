"""4-bit weights with one scale per row and 64 columns; 8-bit activations with one scale per 64 columns."""
import torch, json
G = 64
def quant(w, bits=4, g=G, steps=24, top=None):
    top = top or 2 ** (bits - 1) - 1; R, C = w.shape; v = w.view(R, C // g, g)
    m = v.abs().amax(-1, keepdim=True).clamp_min(1e-9); best = torch.full_like(m, 1e30); scale = m / top
    for i in range(steps):                                  # the scale with the smallest squared error
        s = m * (1.0 - 0.45 * i / steps) / top
        q = (v / s).round().clamp(-top, top); num = (v * q).sum(-1, keepdim=True); den = (q * q).sum(-1, keepdim=True).clamp_min(1)
        s = (num / den).clamp_min(1e-9); q = (v / s).round().clamp(-top, top); e = ((v - q * s) ** 2).sum(-1, keepdim=True)
        b = e < best; best = torch.where(b, e, best); scale = torch.where(b, s, scale)
    u = scale.max() / 65535; scale = (scale / u).round().clamp(1, 65535) * u   # stored as u16
    return (v / scale).round().clamp(-top, top), scale, u
def qact(x, top=127, g=G):
    v = x.reshape(*x.shape[:-1], x.shape[-1] // g, g); s = v.abs().amax(-1, keepdim=True).clamp_min(1e-9) / top
    return ((v / s).round() * s).reshape(x.shape)
def keep_ids(n=49152):
    from common import MODEL; import os
    v = json.load(open(os.path.join(MODEL, "tokenizer.json"), encoding="utf8"))["model"]["vocab"]
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256)); cs = bs[:]; k = 0
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256 + k); k += 1
    dec = {chr(c): b for b, c in zip(bs, cs)}; raw = {i: bytes(dec[c] for c in t) for t, i in v.items()}
    ids = [i for i in sorted(raw) if len(raw[i]) == 1]
    ids += [i for i in sorted(raw) if len(raw[i]) > 1 and all(b < 128 for b in raw[i])]
    return sorted(ids[:n]) + [248044, 248045, 248046, 248068, 248069], raw
