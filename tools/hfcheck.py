import torch, json, time; t0 = time.time()
from common import *; from step import *
torch.set_grad_enabled(False); R = json.load(open("build/ref/reference.json"))[1]; ids = R["prompt"][:24]
W = {k: v.cuda() for k, v in load_weights(torch.float16).items()}; W = {k: (v.float() if v.numel() < 3e5 else v) for k, v in W.items()}; E = W["embed_tokens.weight"]
class Emb:
    def __getitem__(s, i): return E[i].float()
W["embed_tokens.weight"] = Emb(); torch.set_default_device("cuda")
net = Net(W, lambda n, x: (x.half() @ W[n].T).float(), lambda x: (x.half() @ E.T).float()); net.inv = net.inv.cuda(); net.start(1)
mine = torch.stack([net.step(torch.tensor([t]))[0].cpu() for t in ids]); print("mine", round(time.time() - t0, 1), flush=True); del net, W, E; torch.cuda.empty_cache(); torch.set_default_device("cpu")
from transformers import Qwen3_5ForCausalLM
m = Qwen3_5ForCausalLM.from_pretrained(MODEL, dtype=torch.float16).cuda().eval(); print("loaded", round(time.time() - t0, 1), flush=True)
hf = m(torch.tensor([ids]).cuda()).logits[0].float().cpu()
print(f"official library vs my Python: average difference {(mine-hf).abs().mean():.4f}, same first choice {(mine.argmax(-1)==hf.argmax(-1)).sum()} of {len(ids)}")
