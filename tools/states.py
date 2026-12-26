"""Reads each prompt once and stores the model's memory after it at the end of squishy.bin, so servers start ready."""
from fast import *; from prompts import PROMPTS
f = open(ROOT + "/build/model/squishy.bin", "r+b"); f.seek(man["bytes"]); f.truncate(); man["states"] = {}
def put(a):
    while f.tell() % 8: f.write(b"\0")
    o = f.tell(); f.write(a.tobytes()); return o
def small(x):
    """last dimension shares one scale, 16-bit"""
    s = x.abs().amax(-1).clamp_min(1e-20) / 32767; return {"q": put((x / s[..., None]).round().cpu().numpy().astype("<i2")), "s": put(s.cpu().numpy().astype("<f4"))}
for name, (system, shots) in PROMPTS.items():
    p = talk(system, shots); read(p); L = []
    for i in range(24):
        if i % 4 != 3: L.append({"S": small(net.S[i][0]), "conv": put(net.C[i][0].cpu().numpy().astype("<f4"))})
        else: L.append({"K": small(torch.stack(net.K[i], 2)[0]), "V": small(torch.stack(net.V[i], 2)[0])})
    man["states"][name] = {"pos": len(p), "layers": L}; say(name, len(p), "pieces")
man["all"] = f.tell(); f.close(); json.dump(man, open(ROOT + "/build/model/squishy.json", "w")); print(round(man["all"] / 1e6, 1), "MB in all")
