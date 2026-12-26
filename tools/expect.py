import torch, json, time, sys, numpy as np
from common import *; from step import *; from quant import qact
t0 = time.time(); say = lambda *a: print(f"[{time.time()-t0:5.1f}s]", *a, flush=True)
man = json.load(open("build/model/squishy.json")); raw = np.memmap("build/model/squishy.bin", np.uint8, "r"); ids = json.load(open("build/model/ids.json"))
torch.set_grad_enabled(False); dev = "cuda"; W = {}
for k, t in man["floats"].items():
    W[k] = torch.from_numpy(np.frombuffer(raw[t["offset"]:t["offset"] + t["count"] * 4].tobytes(), "<f4").copy()).to(dev)
    if k.endswith("conv1d.weight"): W[k] = W[k].view(6144, 1, 4)
    if "in_proj_a" in k or "in_proj_b" in k: W[k] = W[k].view(16, 1024)
for k, t in man["tensors"].items():                       # read back exactly as Luau does
    B, C = t["blocks"], t["cols"]; b = torch.from_numpy(raw[t["offset"]:t["offset"] + B * C * 9].copy()).to(dev).view(B, C, 9).to(torch.int64)
    lo = sum(b[..., i] << (8 * i) for i in range(6)) + ((b[..., 6] & 63) << 48); hi = (b[..., 6] >> 6) + (b[..., 7] << 2) + (b[..., 8] << 10)
    t18 = torch.stack([lo & 262143, (lo >> 18) & 262143, lo >> 36, hi], 1)
    q = torch.stack([t18 % 64, t18 // 64 % 64, t18 // 4096], 2).view(B, 12, C) - 32
    s = torch.from_numpy(np.frombuffer(raw[t["scales"]:t["scales"] + B * C // 32 * 24].tobytes(), "<u2").astype("f4")).to(dev).view(B, C // 32, 12).transpose(1, 2) * t["unit"]
    W[k] = (q.view(B, 12, C // 32, 32) * s[..., None]).view(B * 12, C)[:t["rows"]].float()
E = W["embed_tokens.weight"]; W["embed_tokens.weight"] = E.float(); torch.set_default_device(dev)
net = Net(W, lambda n, x: (qact(x, 63, 32) @ W[n].T).float(), lambda x: (qact(x, 63, 32) @ E.T).float()); net.inv = net.inv.to(dev); say("exported file loaded")
from tokenizers import Tokenizer
full = Tokenizer.from_file(MODEL + "/tokenizer.json"); where = {t: i for i, t in enumerate(ids)}
R = json.load(open("build/ref/reference.json")); small = lambda l: [where[t] for t in l if t in where]
dec = lambda l: full.decode([ids[i] for i in l], skip_special_tokens=True)
if sys.argv[1] == "logits":
    p = small(R[1]["prompt"])[:30]; net.start(1); out = []; net.trace = []
    for t in p: out.append(net.step(torch.tensor([t]))[0].cpu())
    torch.stack(net.trace).cpu().numpy().astype("<f4").tofile("build/ref/trace.bin"); L = torch.stack(out); L.numpy().astype("<f4").tofile("build/ref/logits.bin")
    texts = [r["q"] for r in R] + [SYSTEM, "  two  spaces\n\n  and\ttabs, it's 2026! don't", "part.Position = Vector3.new(0, 10, 0)\nwhile true do\n\ttask.wait(1)\nend", "caf\u00e9 \u2728 na\u00efve", "a_b(c)[1] == nil -- hi"]
    json.dump({"prompt": p, "texts": [{"s": s, "ids": [where.get(t, -1) for t in full.encode(s).ids]} for s in texts], "whole": [small(r["prompt"]) if all(t in where for t in r["prompt"]) else None for r in R], "top": [l.topk(5).indices.tolist() for l in L]}, open("build/ref/expect.json", "w")); say("logits saved")
else:
    P = [small(r["prompt"]) for r in R]; S = generate(net, P, [40] * 12 + [90] * 2, stop=(man["special"]["im_end"], man["special"]["end_of_text"]))
    json.dump([s[len(p):] for p, s in zip(P, S)], open("build/ref/shrunk.json", "w"))
    for r, p, s in zip(R, P, S): print(f"{r['q']}\n   original: {r['answer']!r}\n   shrunk:   {dec(s[len(p):])!r}")
    say("done")
