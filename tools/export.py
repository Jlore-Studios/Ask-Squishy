"""Writes build/model/squishy.bin + squishy.json: 6-bit weights (+-31), one u16 scale per row and 32 columns.
Rows are in blocks of 12; per block and column there are 9 bytes = 4 triples of 18 bits = 12 rows."""
import torch, json, os, time, hashlib, numpy as np
from common import *; from step import load_weights; from quant import quant; from quant_keep import *
t0 = time.time(); torch.set_grad_enabled(False); G, TOP = 32, 31
W = load_weights(torch.float32); ids, raw = keep_ids(); all_ids = ids + list(SPECIAL.values())
W["embed_tokens.weight"] = W["embed_tokens.weight"][torch.tensor(all_ids)]
os.makedirs(os.path.join(ROOT, "build/model"), exist_ok=True); f = open(os.path.join(ROOT, "build/model/squishy.bin"), "wb")
man = {"tensors": {}, "floats": {}, "group": G, "top": TOP, "inputTop": 63, "vocab": len(all_ids), "special": {k: len(ids) + i for i, k in enumerate(SPECIAL)}}
def put(a):
    while f.tell() % 8: f.write(b"\0")
    o = f.tell(); f.write(a.tobytes()); return o
data = np.frombuffer(b"", np.uint8); blob = len(ids).to_bytes(4, "little") + b"".join(bytes([len(raw[i])]) + raw[i] for i in ids)
man["words"] = {"offset": put(np.frombuffer(blob, np.uint8)), "bytes": len(blob)}
big = lambda k: k.endswith("_proj.weight") or "in_proj_qkv" in k or "in_proj_z" in k or k == "embed_tokens.weight"
for k in sorted(k for k in W if not big(k)):
    man["floats"][k] = {"offset": put(W[k].numpy().astype("<f4").ravel()), "count": W[k].numel()}
order = sorted((k for k in W if big(k)), key=lambda k: (int(k.split(".")[1]) if k.startswith("layers") else 99, k))
for k in order:
    w = W[k].cuda(); R, C = w.shape; B = -(-R // 12); w = torch.cat([w, w.new_zeros(B * 12 - R, C)])
    q, s, u = quant(w, g=G, steps=24, top=TOP)
    si = (s[..., 0] / u).round().to(torch.int32).view(B, 12, C // G).transpose(1, 2).cpu().numpy().astype("<u2")
    n = (q.view(B, 4, 3, C) + 32).to(torch.int64); t = n[:, :, 0] + n[:, :, 1] * 64 + n[:, :, 2] * 4096          # B, 4, C
    lo = t[:, 0] + (t[:, 1] << 18) + (t[:, 2] << 36); hi = t[:, 3]                                                   # 54 bits + 18 bits
    b = torch.stack([(lo >> (8 * i)) & 255 for i in range(6)] + [((lo >> 48) & 63) + ((hi & 3) << 6), (hi >> 2) & 255, (hi >> 10) & 255], -1)
    man["tensors"][k] = {"offset": put(b.to(torch.uint8).cpu().numpy()), "scales": put(si), "unit": float(u), "rows": R, "cols": C, "blocks": B}
man["bytes"] = f.tell(); f.close()
json.dump(man, open(os.path.join(ROOT, "build/model/squishy.json"), "w")); json.dump(all_ids, open(os.path.join(ROOT, "build/model/ids.json"), "w"))
print(f"{man['bytes']/1e6:.1f} MB, {len(order)} tables, vocabulary {len(all_ids)}, {time.time()-t0:.1f}s")
